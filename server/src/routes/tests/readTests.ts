// The read handlers for tests: the list, one test, its log and its batch.
import { existsSync, readFileSync } from "node:fs";
import type { FastifyReply, FastifyRequest } from "fastify";
import { resolveAuthUser } from "../../auth-middleware.js";
import type { UserScope } from "../../auth-middleware.js";
import { repo } from "../../db/repo.js";
import { runLogPath } from "../../run-logs.js";

// Multi-user Stage 4 (MULTIUSER_PLAN.md §4.3): scoped to the caller's own
// runs once authenticated; every run in single-tenant mode (AUTH_ENABLED
// off), unchanged from before this scoping existed.
export const listTestsHandler = async (request: FastifyRequest) => {
  const authed = resolveAuthUser(request);
  return { runs: repo.listTests(authed?.user.id) };
};

// The handlers below are shared with the supervise console
// (routes/admin.ts mounts them again under /api/admin/tests/... with
// allUsersScope), so what an operator sees on a test is exactly what its
// owner sees -- same payload, computed by the same code. See UserScope's doc
// comment in auth-middleware.ts.

// Polled every ~1-2s by every open Tests/TestDetail tab while any run is
// active -- registered with logLevel: "silent" (see routes/tests.ts); index.ts's
// polling-summary hook counts these instead and reports volume once a minute.
export const getTestByIdHandler =
  (scope: UserScope) => async (request: FastifyRequest<{ Params: { id: string } }>, reply: FastifyReply) => {
    const data = repo.getTestWithResults(scope(request), request.params.id);
    if (!data) return reply.code(404).send({ error: "run not found" });
    // No live worker probe anymore -- liveness/staleness are handled
    // server-side now: a dead worker's claimed job is caught by the lease
    // reaper (index.ts's reapExpiredLeases), not by this route reaching
    // out on every poll. `paused` reflects the same per-worker flag the
    // heartbeat handler delivers control from (MULTIUSER_PLAN.md §1.6/§1.7/§1.14).
    const pausedSince =
      data.run.status === "running" && data.run.worker_id ? repo.workerRepo.getPausedSince(data.run.worker_id) : null;
    const paused =
      data.run.status === "running" && data.run.worker_id
        ? repo.workerRepo.getPauseRequested(data.run.worker_id)
        : undefined;
    return { ...data, paused, paused_since: pausedSince ?? undefined };
  };

// Reads the log the worker pushed on job completion (pushLog.ts) -- no
// outbound call to any worker. 404 both when the run doesn't exist and
// when it exists but never got a log pushed (a run that failed before
// producing one, or predates this feature).
export const getTestLogHandler =
  (scope: UserScope) => async (request: FastifyRequest<{ Params: { id: string } }>, reply: FastifyReply) => {
    const run = repo.getTest(scope(request), request.params.id);
    if (!run) return reply.code(404).send({ error: "run not found" });
    const path = runLogPath(run.id);
    if (!existsSync(path)) return reply.code(404).send({ error: "no log file for this run" });
    const gzipped = readFileSync(path);
    reply.header("content-type", "text/plain; charset=utf-8");
    reply.header("content-encoding", "gzip");
    reply.header("content-disposition", `attachment; filename="run-${run.id}.log"`);
    return reply.send(gzipped);
  };

// N2 batching -- every run sharing this run's root (itself included), so a
// multi-mode probe batch (see TriggerPayload.probe_batch_root_id) can be
// rendered as one Tests-list row / one TestDetail view instead of the caller
// having to separately discover and fetch each sibling. Ownership-scoped
// the same way the log handler above is.
export const getBatchMembersHandler =
  (scope: UserScope) => async (request: FastifyRequest<{ Params: { id: string } }>, reply: FastifyReply) => {
    const userId = scope(request);
    const run = repo.getTest(userId, request.params.id);
    if (!run) return reply.code(404).send({ error: "run not found" });
    return { members: repo.listTestsUnderRoot(userId, run.root_run_id ?? run.id) };
  };
