// Model downloads, which run beside the serial job and beside each other.

import type { DownloadModelJobPayload } from "../../../../shared/types.js";
import { type DownloadServices, executeDownloadModelJob } from "../jobs/download.js";
import { KeyedLock } from "../keyedLock.js";
import type { LocalModelCache } from "../local-cache.js";
import { log } from "../log.js";
import { lookupHashes } from "../model-scanner.js";
import { resolveInsideRoot } from "../modelPath.js";
import type { Activity } from "./activity.js";
import type { WorkerAuth } from "./auth.js";
import type { WorkerConfig } from "./config.js";
import type { LocalModels } from "./localModels.js";
import type { ServerReports } from "./serverReports.js";

export type DownloadPool = ReturnType<typeof createDownloadPool>;

export function createDownloadPool({
  config,
  activity,
  localModelCache,
  authToken,
  resolveDownloadTarget,
  reports: { reportJobOutcome, safeReportDownloadResult },
  kickHeartbeatSoon,
}: {
  config: WorkerConfig;
  activity: Activity;
  localModelCache: LocalModelCache;
  authToken: WorkerAuth["authToken"];
  resolveDownloadTarget: LocalModels["resolveDownloadTarget"];
  reports: ServerReports;
  kickHeartbeatSoon: () => void;
}) {
  const { activeDownloadControllers, activeDownloadReports, discardRequestedJobIds, updateDownloadReport } = activity;

  const downloadServices: DownloadServices = {
    workerName: config.worker_name,
    machineId: config.machine_id!,
    resolveTarget: resolveDownloadTarget,
    lookupHashes: (sha256s) => lookupHashes(config.url, authToken(), sha256s),
    cacheModelFile: (entry) => localModelCache.upsert(entry),
    reportResult: safeReportDownloadResult,
  };

  function maxConcurrentDownloads(): number {
    const n = config.max_concurrent_downloads;
    return Number.isInteger(n) && (n as number) > 0 ? (n as number) : 2;
  }

  // One promise per in-flight download, keyed by job_id -- purely a pool-size
  // gate for the queue loop (Promise.race lets it wake up as soon as
  // any one slot frees, rather than polling on a timer). Distinct from
  // activeDownloadReports (progress) and activeDownloadControllers (abort) --
  // this one only tracks "is a slot occupied."
  const activeDownloadJobs = new Map<string, Promise<void>>();

  // One download per target file at a time: a second job
  // for a file shares its .part and set-aside copy, so it waits for the first --
  // a Resume queued while the paused job is still letting go of the file, or a
  // duplicate from an older server that didn't join them. Keyed by the resolved
  // path, case-folded where the file system is.
  const downloadTargets = new KeyedLock();
  function downloadTargetKey(hfFile: string): string {
    const path = resolveInsideRoot(config.model_dir, hfFile) ?? hfFile;
    return process.platform === "win32" || process.platform === "darwin" ? path.toLowerCase() : path;
  }

  // Executes one download_model job to completion and reports the outcome --
  // the download equivalent of the queue loop's serial try/executeJob/
  // reportJobOutcome block, but scoped to this one job's own state
  // (activeDownloadReports/activeDownloadControllers) rather than the shared
  // activity.busy/currentJobReport, since several of these run concurrently.
  async function runDownloadJob(job: { job_id: string; payload: DownloadModelJobPayload }): Promise<void> {
    const controller = new AbortController();
    activeDownloadControllers.set(job.job_id, controller);
    activeDownloadReports.set(job.job_id, { job_id: job.job_id, phase: "downloading" });
    kickHeartbeatSoon();
    log.info(`claimed job ${job.job_id} (download_model)`);
    try {
      let outcome: { ok: true } | { ok: false; error: string };
      try {
        await downloadTargets.run(
          downloadTargetKey(job.payload.hf_file),
          () =>
            executeDownloadModelJob(
              downloadServices,
              {
                signal: controller.signal,
                discardRequested: () => discardRequestedJobIds.has(job.job_id),
                report: (patch) => updateDownloadReport(job.job_id, patch),
              },
              job.payload
            ),
          {
            signal: controller.signal,
            onWait: () => {
              log.info(
                `job ${job.job_id}: ${job.payload.hf_file} is already downloading in another job -- waiting for it`
              );
              updateDownloadReport(job.job_id, { detail: `waiting for another download of ${job.payload.hf_file}` });
            },
          }
        );
        log.info(`job ${job.job_id} (download_model) completed`);
        outcome = { ok: true };
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        log.error(`job ${job.job_id} (download_model) failed: ${message}`);
        outcome = { ok: false, error: message };
      }
      await reportJobOutcome(job.job_id, outcome);
    } finally {
      activeDownloadReports.delete(job.job_id);
      activeDownloadControllers.delete(job.job_id);
      discardRequestedJobIds.delete(job.job_id);
    }
  }

  return { activeDownloadJobs, maxConcurrentDownloads, runDownloadJob };
}
