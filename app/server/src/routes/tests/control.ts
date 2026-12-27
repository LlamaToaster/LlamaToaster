// Stop, pause and resume.
import type { FastifyRequest } from "fastify";
import { resolveAuthUser } from "../../auth-middleware.js";
import { repo } from "../../db/repo.js";
import { ConflictError, NotFoundError } from "../../errors.js";
import { queueEvents } from "../../queue-events.js";
import type { Test } from "../../../../../shared/types.js";

// Stops one run: cancels its never-claimed jobs outright, or signals the
// worker to cancel a claimed one on its next heartbeat. Shared by the
// stop handler below for both the targeted run and, for a probe batch,
// every sibling still in flight underneath it.
function stopOneRun(authedUserId: string | undefined, run: Test): Test {
  // Stopping a finished run changes nothing.
  if (run.status !== "running" && run.status !== "scheduled") return run;
  const jobs = repo.queueRepo.getNonTerminalJobsForTest(run.id);
  repo.queueRepo.cancelPendingJobsForTest(run.id); // never-claimed jobs -- nothing to signal, cancel outright

  // Pause is a machine flag only a running run sets, so stopping the running
  // run ends its pause. Left set, it kept the stall check off the machine and
  // let the 7-day reaper stop the next run queued there. The worker applies
  // the stop before the cleared pause from the same heartbeat.
  if (run.status === "running" && run.worker_id && repo.workerRepo.getPauseRequested(run.worker_id)) {
    repo.workerRepo.setPauseRequested(run.worker_id, false);
  }

  const worker = run.worker_id ? repo.workerRepo.getWorker(run.worker_id) : undefined;
  const anyClaimed = jobs.some((j) => j.status === "claimed");

  if (!anyClaimed || !worker || worker.status === "offline") {
    // Nothing is actually executing (or the machine is unreachable) --
    // reconcile immediately instead of waiting on a lease/heartbeat that
    // may never arrive.
    return repo.reconcileStaleTest(authedUserId, run.id, "stopped by user") ?? run;
  }

  // Delivered on the worker's next heartbeat (≤10s) -- the UI shows
  // "stopping…" until the worker's own terminal item reports land.
  repo.queueRepo.requestCancelForTest(run.id);
  queueEvents.emit(worker.id);
  return run;
}

// Target the RUN, not the machine (a change from the old worker-scoped
// /api/workers/:name/stop|pause|resume) -- the right shape once one
// account owns several machines.
export const stopTestHandler = async (request: FastifyRequest<{ Params: { id: string } }>) => {
  const authed = resolveAuthUser(request);
  const run = repo.getTest(authed?.user.id, request.params.id);
  if (!run) throw new NotFoundError("run not found");

  // Cascade to every sibling under the same root that's still in flight --
  // "stop" on a probe batch means stop the whole batch (the currently-
  // running scenario AND any not-yet-started ones still queued behind it),
  // not just whichever member happens to be displayed. A no-op for an
  // ordinary standalone run or a tuning/refine/sweep chain stage: those
  // never have more than one non-terminal sibling under a root by
  // construction, so this loop covers just `run` itself in practice.
  const siblings = repo.listTestsUnderRoot(authed?.user.id, run.root_run_id ?? run.id);
  for (const sibling of siblings) {
    if (sibling.id === run.id) continue;
    if (sibling.status === "running" || sibling.status === "scheduled") {
      stopOneRun(authed?.user.id, sibling);
    }
  }

  const updated = stopOneRun(authed?.user.id, run);
  return { run: updated };
};

export const pauseTestHandler = async (request: FastifyRequest<{ Params: { id: string } }>) => {
  const authed = resolveAuthUser(request);
  const run = repo.getTest(authed?.user.id, request.params.id);
  if (!run) throw new NotFoundError("run not found");
  if (!run.worker_id) throw new ConflictError("run has no assigned machine");
  // The flag pauses the whole machine, so only the run it's executing may
  // set it -- pausing a scheduled run would pause whatever else is running.
  if (run.status !== "running") throw new ConflictError("only a running test can be paused");
  repo.workerRepo.setPauseRequested(run.worker_id, true);
  return { ok: true };
};

export const resumeTestHandler = async (request: FastifyRequest<{ Params: { id: string } }>) => {
  const authed = resolveAuthUser(request);
  const run = repo.getTest(authed?.user.id, request.params.id);
  if (!run) throw new NotFoundError("run not found");
  if (!run.worker_id) throw new ConflictError("run has no assigned machine");
  repo.workerRepo.setPauseRequested(run.worker_id, false);
  return { ok: true };
};
