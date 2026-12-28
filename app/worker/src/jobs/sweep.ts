import { existsSync } from "node:fs";
import { expandSweep } from "../../../../shared/sweep.js";
import type { Backend, TerminalTestItemStatus, BenchmarkJob } from "../../../../shared/types.js";
import { formatRunLogHeader, formatRunLogFooter, formatItemParams } from "../benchOutput.js";
import { JobControl } from "../jobControl.js";
import { getInstalledBuild } from "../llama-builds.js";
import { applyLocalHeader } from "../local-header.js";
import { log, setRunLogFile } from "../log.js";
import { executeFillCurveJob } from "./fillCurve.js";
import { executeRuntimeBenchmarkJob } from "./runtime.js";
import type { WorkerServices, ActiveBuild } from "./services.js";
import { executeSpeedRunJob } from "./speedRun.js";
import { runSweepItem } from "./sweepItem.js";
import { runSweepItemViaServer } from "./sweepItemViaServer.js";
import { executeThreadSweepJob } from "./threadSweep.js";

// Executes a claimed 'benchmark' job -- one job per run, looping every sweep
// combination in-process exactly as before. Always
// resolves once the whole sweep (or a user stop) has been worked through;
// individual item failures are reported per-item via safeItemTerminal and
// never abort the loop. Throws only for a genuine "can't even start"
// condition (missing model file, requested build not installed) -- caught by
// workerMain, which reports the job itself failed and reconciles the run.
export async function executeBenchmarkJob(
  worker: WorkerServices,
  job: JobControl,
  payload: BenchmarkJob
): Promise<void> {
  if (payload.mode === "speed_run") {
    if (!payload.speed_run) throw new Error("speed_run job is missing its speed_run spec");
    return executeSpeedRunJob(worker, job, payload, payload.speed_run);
  }
  if (payload.mode === "thread_sweep") {
    if (!payload.thread_sweep) throw new Error("thread_sweep job is missing its thread_sweep spec");
    return executeThreadSweepJob(worker, job, payload, payload.thread_sweep);
  }
  if (payload.mode === "context_curve" || payload.mode === "knee") {
    return executeRuntimeBenchmarkJob(worker, job, payload, payload.mode);
  }
  if (payload.mode === "fill_curve") {
    if (!payload.fill_curve) throw new Error("fill_curve job is missing its fill_curve spec");
    return executeFillCurveJob(worker, job, payload, payload.fill_curve);
  }
  const modelPath = await worker.resolveModelPath(payload.model);
  if (!existsSync(modelPath)) {
    throw new Error(`model file not found at ${modelPath} (source=${payload.model.source})`);
  }
  // This machine's own read of the file beats the server's shared copy.
  payload.model = await applyLocalHeader(payload.model, modelPath);
  let mtpModelPath: string | undefined;
  if (payload.mtp_model) {
    mtpModelPath = await worker.resolveModelPath(payload.mtp_model);
    if (!existsSync(mtpModelPath)) {
      throw new Error(`mtp model file not found at ${mtpModelPath} (source=${payload.mtp_model.source})`);
    }
    payload.mtp_model = await applyLocalHeader(payload.mtp_model, mtpModelPath);
  }

  // The server always resolves the exact tag this run should execute
  // against (see app/server/src/routes/tests/resolveBuild.ts's resolveBuildForRun) -- look it
  // up directly in this worker's own registry rather than assuming it
  // matches activeBuild, which may be a different installed tag for the
  // same backend.
  const resolvedBuild = getInstalledBuild(worker.buildsDir, payload.llama_cpp_build);
  if (!resolvedBuild) {
    throw new Error(`build ${payload.llama_cpp_build} is not installed on this worker`);
  }
  const effectiveBuild: ActiveBuild = {
    tag: resolvedBuild.tag,
    path: resolvedBuild.bench_path,
    serverPath: resolvedBuild.server_path,
  };
  const effectiveBackend: Backend = payload.llama_cpp_backend;
  // N6 -- parsed once per binary identity (binary-probe.ts memoizes on
  // (path, mtimeMs, size), so an in-place llama.cpp update re-probes). This
  // is the RUNNING build's own compiled-in + runtime-detected dispatch, not
  // the host CPU's marketing sheet.
  const cpuIsa = await worker.readCpuIsa(effectiveBuild.path);

  const items = expandSweep(payload.sweep);
  setRunLogFile(worker.runLogFilePath(payload.run_id));
  log.info(
    formatRunLogHeader(
      worker,
      payload.run_id,
      payload.model,
      payload.mtp_model,
      effectiveBuild,
      effectiveBackend,
      items.length,
      payload.sweep.repeats
    )
  );
  log.info(`run ${payload.run_id}: ${items.length} test(s) to run`);
  const rawDir = worker.rawJsonDir;
  // Tallied across every item regardless of which path handled it, so the
  // run's own finish line can report a success/fail breakdown instead of
  // just "finished all N test(s)" with no indication of how many of those
  // actually succeeded.
  const statusCounts: Partial<Record<TerminalTestItemStatus, number>> = {};
  const tally = (status: TerminalTestItemStatus): void => {
    statusCounts[status] = (statusCounts[status] ?? 0) + 1;
  };
  // Items an earlier attempt at this job already finished (the server lists
  // them when it hands out a requeued job): re-running
  // them would only re-measure, and the server keeps the first results.
  const alreadyFinished = new Set(payload.completed_idx ?? []);
  if (alreadyFinished.size > 0) {
    log.info(
      `run ${payload.run_id}: resuming -- ${alreadyFinished.size} item(s) already finished on an earlier attempt`
    );
  }
  try {
    for (const item of items) {
      if (alreadyFinished.has(item.idx)) continue;
      worker.updateJobReport({
        phase: "benchmarking",
        item_idx: item.idx,
        items_total: items.length,
        detail: formatItemParams(item),
      });
      // Checked before *every* item (not just once) since pausing can hold
      // here for a while -- a stop requested while paused must still take
      // effect immediately rather than waiting out the pause.
      if (job.stopped) {
        log.info(`run ${payload.run_id}: stopped, cancelling item ${item.idx} (not started)`);
        await worker.safeItemTerminal(payload.run_id, item.idx, { status: "cancelled", error: "cancelled by user" });
        tally("cancelled");
        continue;
      }
      await job.waitWhilePaused();
      if (job.stopped) {
        log.info(`run ${payload.run_id}: stopped while paused, cancelling item ${item.idx} (not started)`);
        await worker.safeItemTerminal(payload.run_id, item.idx, { status: "cancelled", error: "cancelled by user" });
        tally("cancelled");
        continue;
      }
      if (item.mtp === "on") {
        if (!effectiveBuild.serverPath) {
          log.error(
            `run ${payload.run_id}: item ${item.idx} needs mtp but the active build has no llama-server binary`
          );
          await worker.safeItemTerminal(payload.run_id, item.idx, {
            status: "failed",
            error: "active llama.cpp build has no llama-server binary -- reinstall the build to pick one up",
          });
          tally("failed");
          continue;
        }
        const serverArgs = {
          runId: payload.run_id,
          item,
          repeats: payload.sweep.repeats,
          cpuIsa,
          modelPath,
          mtpModelPath,
          llamaServerPath: effectiveBuild.serverPath,
          port: worker.serverPort,
          backend: effectiveBackend,
          mainGpu: payload.main_gpu,
          timeoutMs: worker.benchTimeoutMs,
          rawJsonDir: rawDir,
          modelSizeBytes: payload.model.size_bytes,
          tensorBreakdown: payload.model.metadata.tensor_layer_bytes ?? null,
        };
        let outcome = await runSweepItemViaServer(worker, job, { ...serverArgs, attempt: 0 });
        // retry_once_then_fail's single re-run (see SweepItemOutcome) --
        // whatever this second attempt resolves to is what gets tallied and
        // (via finalization) reported; the first attempt posted nothing.
        if (outcome.retryForVramFallback) {
          outcome = await runSweepItemViaServer(worker, job, { ...serverArgs, attempt: 1 });
        }
        tally(outcome.status);
      } else {
        const benchArgs = {
          runId: payload.run_id,
          item,
          repeats: payload.sweep.repeats,
          cpuIsa,
          modelPath,
          llamaBenchPath: effectiveBuild.path,
          backend: effectiveBackend,
          mainGpu: payload.main_gpu,
          timeoutMs: worker.benchTimeoutMs,
          url: worker.url,
          rawJsonDir: rawDir,
          modelSizeBytes: payload.model.size_bytes,
          tensorBreakdown: payload.model.metadata.tensor_layer_bytes ?? null,
        };
        let outcome = await runSweepItem(worker, job, { ...benchArgs, attempt: 0 });
        if (outcome.retryForVramFallback) {
          outcome = await runSweepItem(worker, job, { ...benchArgs, attempt: 1 });
        }
        tally(outcome.status);
      }
    }
    const breakdown =
      (["done", "failed", "failed_oom", "cancelled"] as const)
        .filter((s) => statusCounts[s])
        .map((s) => `${s}=${statusCounts[s]}`)
        .join(" ") || "no items processed";
    // The counts cover only what this attempt ran; a resumed job's earlier
    // items were reported by the attempt that ran them.
    const ranHere = items.length - alreadyFinished.size;
    const resumedNote = alreadyFinished.size > 0 ? ` (resumed; ${alreadyFinished.size} finished earlier)` : "";
    log.info(
      `run ${payload.run_id} finished all ${ranHere} test(s)${resumedNote}${job.stopped ? " (stopped early)" : ""}: ${breakdown}`
    );
    log.info(formatRunLogFooter(payload.run_id, ranHere, payload.sweep.repeats, statusCounts, job.stopped));
  } finally {
    setRunLogFile(null);
    worker.updateJobReport({ phase: "finalizing", detail: "pushing run log" });
    await worker.pushTestLogIfPresent(payload.run_id);
  }
}
