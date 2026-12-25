// The main loop: pull one job at a time, execute it to completion, report
// the outcome, repeat forever -- EXCEPT download_model jobs, which are
// dispatched into a bounded concurrent pool (activeDownloadJobs,
// maxConcurrentDownloads) instead of being awaited inline, so the loop can
// go straight back to polling rather than blocking for the whole transfer.
// Every other job type stays exactly as serial as before: the loop still
// only polls for a NEW job once nothing else is being awaited here, so e.g.
// a benchmark job claimed while downloads are already running won't itself
// start until any job ahead of it in this loop finishes -- only downloads
// get to run alongside one another. Only ever polls the queue while able to
// act on what it might get back (MULTIUSER_PLAN.md §1.3) -- heartbeating
// (busy or idle, and carrying every active download's own progress) is
// entirely heartbeat.ts's separate loop.

import type { WorkerStatePush } from "../../../shared/types.js";
import type { DaemonManager } from "../daemon/manager.js";
import { JobControl } from "../jobControl.js";
import { sleep } from "../jobs/services.js";
import { log } from "../log.js";
import { pollQueue } from "../vps-client.js";
import type { Activity } from "./activity.js";
import type { WorkerAuth } from "./auth.js";
import type { WorkerConfig } from "./config.js";
import type { DownloadPool } from "./downloads.js";
import { JOB_NEEDS_GPU_TO_ITSELF, type JobExecutor, jobInitialPhase } from "./executeJob.js";
import type { ServerReports } from "./serverReports.js";

// Comfortably above the server's own ~25s long-poll window (LONG_POLL_MS,
// server/src/routes/queue.ts) so this never aborts a poll that was about to
// return 204 on its own.
const QUEUE_POLL_TIMEOUT_MS = 35_000;

export async function runQueueLoop({
  config,
  activity,
  daemon,
  collectState,
  withAuth,
  downloads: { activeDownloadJobs, maxConcurrentDownloads, runDownloadJob },
  jobs: { executeJob, exitAfterJob },
  reportJobOutcome,
  kickHeartbeatSoon,
  shutdown,
}: {
  config: WorkerConfig;
  activity: Activity;
  daemon: DaemonManager;
  collectState: () => Promise<WorkerStatePush>;
  withAuth: WorkerAuth["withAuth"];
  downloads: DownloadPool;
  jobs: JobExecutor;
  reportJobOutcome: ServerReports["reportJobOutcome"];
  kickHeartbeatSoon: () => void;
  shutdown: (reason: string) => Promise<void>;
}): Promise<void> {
  while (true) {
    try {
      if (activeDownloadJobs.size >= maxConcurrentDownloads()) {
        // Every download slot is full -- wait for one to free rather than
        // claim a job (of any type) we can't act on yet, which would
        // otherwise just sit 'claimed' un-executed until its lease expires.
        void daemon.restoreIfPending();
        await Promise.race(activeDownloadJobs.values());
        continue;
      }

      const state = await collectState();
      const job = await withAuth((token) => pollQueue(config.url, token, state, QUEUE_POLL_TIMEOUT_MS));
      if (!job) {
        // The queue ran dry. Restoring only now means a batch of tests does not
        // reload the served model between each one.
        void daemon.restoreIfPending();
        continue;
      }

      if (job.type === "download_model") {
        const p = runDownloadJob(job).finally(() => activeDownloadJobs.delete(job.job_id));
        activeDownloadJobs.set(job.job_id, p);
        continue; // not awaited -- poll again immediately, this one runs in the background
      }

      activity.busy = true;
      activity.currentJobReport = { job_id: job.job_id, phase: jobInitialPhase(job.type) };
      const control = new JobControl(job.job_id);
      activity.currentJob = control;
      log.info(`claimed job ${job.job_id} (${job.type})`);
      // Same instant-visibility kick a download job gets: without it the
      // first progress beat (and the client's busy/progress banner) waits on
      // whatever's left of the current idle heartbeat interval.
      kickHeartbeatSoon();
      try {
        let outcome: { ok: true } | { ok: false; error: string };
        try {
          if (JOB_NEEDS_GPU_TO_ITSELF[job.type]) await daemon.suspendForJob(job.type);
          await executeJob(control, job);
          log.info(`job ${job.job_id} (${job.type}) completed`);
          outcome = { ok: true };
        } catch (err) {
          const message = err instanceof Error ? err.message : String(err);
          log.error(`job ${job.job_id} (${job.type}) failed: ${message}`);
          outcome = { ok: false, error: message };
        }
        await reportJobOutcome(job.job_id, outcome);
        if (exitAfterJob()) await shutdown("shutdown_worker job");
      } finally {
        activity.busy = false;
        activity.currentJobReport = null;
        activity.currentJob = null;
        // Same instant-visibility kick as claiming a job above -- several job
        // types (delete_model_file, refresh_models, delete_build,
        // activate_build) change state a heartbeat reports (model_files,
        // llama.cpp builds), and without this the server's cached view stays
        // stale for up to a full idle HEARTBEAT_INTERVAL_MS after the job is
        // actually done.
        kickHeartbeatSoon();
      }
    } catch (err) {
      log.error(`worker loop error: ${err instanceof Error ? err.message : String(err)}`);
      // With the server unreachable no job can be claimed, so nothing is ahead of a
      // model waiting to come back, and agents depend on this machine alone.
      void daemon.restoreIfPending();
      await sleep(10_000);
    }
  }
}
