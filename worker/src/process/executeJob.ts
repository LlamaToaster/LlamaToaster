// Runs one job from the queue, whatever its type.

import { existsSync, unlinkSync } from "node:fs";
import type { DaemonLoadJobPayload } from "../../../shared/daemonTypes.js";
import type { ActiveJobReport, QueueJob } from "../../../shared/types.js";
import { DaemonLoadCancelled, type DaemonManager, MAX_LOAD_JOB_AGE_MS } from "../daemon/manager.js";
import { validateHfFile } from "../hf.js";
import type { JobControl } from "../jobControl.js";
import { executeFitCheckJob } from "../jobs/fitCheck.js";
import { executeFitMapJob } from "../jobs/fitMap.js";
import { executeRunProbeJob } from "../jobs/probe.js";
import { executeMeasureQualityJob } from "../jobs/quality.js";
import type { WorkerServices } from "../jobs/services.js";
import { executeBenchmarkJob } from "../jobs/sweep.js";
import type { LocalModelCache } from "../local-cache.js";
import { log } from "../log.js";
import { runStartupReconciliation } from "../model-scanner.js";
import type { createBuildJobs } from "./activeBuild.js";
import type { Activity } from "./activity.js";
import type { WorkerAuth } from "./auth.js";
import type { WorkerConfig } from "./config.js";
import type { LocalModels } from "./localModels.js";

// download_model is deliberately NOT handled here -- the queue
// loop intercepts and dispatches it before a job ever reaches
// this function (see queueLoop.ts), so the type excludes it: a stray call
// with one would be a real bug, not something to silently execute serially.
export type SerialQueueJob = Exclude<QueueJob, { type: "download_model" }>;

// Does this job measure the machine or fill its GPU? A loaded model next to it
// would make a benchmark silently wrong, so these unload it first. A Record over
// the union, so a new job type cannot be added without answering the question.
export const JOB_NEEDS_GPU_TO_ITSELF: Record<SerialQueueJob["type"], boolean> = {
  benchmark: true,
  run_probe: true,
  measure_quality: true,
  fit_map: true,
  // Answers with a clear error while a model is loaded (DAEMON_FIT_REFUSAL) rather
  // than unloading someone's model to answer a question about another.
  fit_check: false,
  install_build: false,
  activate_build: false,
  delete_build: false,
  delete_model_file: false,
  refresh_models: false,
  shutdown_worker: false,
  // Stops whatever is loaded by itself.
  daemon_load: false,
  daemon_unload: false,
};

export function jobInitialPhase(type: QueueJob["type"]): ActiveJobReport["phase"] {
  return type === "download_model"
    ? "downloading"
    : type === "fit_check"
      ? "benchmarking"
      : "loading";
}

export type JobExecutor = ReturnType<typeof createJobExecutor>;

export function createJobExecutor({
  config,
  services,
  daemon,
  buildJobs: { executeInstallBuildJob, executeActivateBuildJob, executeDeleteBuildJob },
  localModelCache,
  resolveDownloadTarget,
  updateJobReport,
  authToken,
}: {
  config: WorkerConfig;
  services: WorkerServices;
  daemon: DaemonManager;
  buildJobs: ReturnType<typeof createBuildJobs>;
  localModelCache: LocalModelCache;
  resolveDownloadTarget: LocalModels["resolveDownloadTarget"];
  updateJobReport: Activity["updateJobReport"];
  authToken: WorkerAuth["authToken"];
}) {

  // Only asks: the queue loop exits once this job's outcome has been reported. A fixed
  // delay here could beat a slow report, and the job would then be handed out
  // again and stop the worker's next run as well (audit 2026-10-18 A10).
  let exitAfterJob = false;
  async function executeShutdownWorkerJob(): Promise<void> {
    log.info("shutdown requested from server -- exiting once that's reported");
    exitAfterJob = true;
  }

  async function executeDeleteModelFileJob(payload: { filename: string }): Promise<void> {
    validateHfFile(payload.filename);
    const target = resolveDownloadTarget(payload.filename);
    if (daemon.isServing(target, null)) {
      throw new Error("this file is being served -- unload it on the Serve page first");
    }
    if (!existsSync(target)) {
      // Already absent -- the desired end state already holds, so this is
      // treated as a harmless success (idempotent) rather than a failure.
      log.warn(`delete_model_file: file already absent, nothing to do: ${payload.filename}`);
      return;
    }
    unlinkSync(target);
    log.info(`deleted model file ${payload.filename}`);
  }

  async function executeRefreshModelsJob(): Promise<void> {
    log.info("Starting model directory refresh via job queue");
    await runStartupReconciliation(
      config.model_dir,
      localModelCache,
      config.url,
      authToken,
      config.raw_json_dir
    );
    log.info("Model directory refresh completed");
  }

  async function executeDaemonLoadJob(job: JobControl, payload: DaemonLoadJobPayload): Promise<void> {
    if (Date.now() - payload.requested_at > MAX_LOAD_JOB_AGE_MS) {
      throw new Error("this load was requested too long ago, so it was skipped");
    }
    await daemon.applyConfig(payload.config, { onlyIfNewer: true });
    updateJobReport({ phase: "loading", detail: `Loading ${payload.spec.model_name}` });
    try {
      await daemon.load(payload.spec, {
        onSpawn: (proc) => job.attach(proc),
        isCancelled: () => job.stopped,
      });
    } catch (err) {
      if (err instanceof DaemonLoadCancelled) throw new Error("load cancelled");
      throw err;
    } finally {
      // The process now belongs to the daemon: a later Stop on some other job must
      // not reach it through this variable.
      job.detach();
    }
  }

  async function executeJob(control: JobControl, job: SerialQueueJob): Promise<void> {
    switch (job.type) {
      case "benchmark":
        return executeBenchmarkJob(services, control, job.payload);
      case "install_build":
        return executeInstallBuildJob(job.payload);
      case "activate_build":
        return executeActivateBuildJob(job.payload);
      case "delete_build":
        return executeDeleteBuildJob(job.payload);
      case "delete_model_file":
        return executeDeleteModelFileJob(job.payload);
      case "run_probe":
        return executeRunProbeJob(services, control, job.payload);
      case "measure_quality":
        return executeMeasureQualityJob(services, control, job.payload);
      case "fit_map":
        return executeFitMapJob(services, control, job.payload);
      case "refresh_models":
        return executeRefreshModelsJob();
      case "shutdown_worker":
        return executeShutdownWorkerJob();
      case "fit_check":
        return executeFitCheckJob(services, control, job.payload);
      case "daemon_load":
        return executeDaemonLoadJob(control, job.payload);
      case "daemon_unload":
        return daemon.unload();
    }
  }

  return { executeJob, exitAfterJob: () => exitAfterJob };
}
