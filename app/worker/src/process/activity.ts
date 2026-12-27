// What the worker is doing right now: the one serial job, and the downloads beside it. The heartbeat
// reports it and delivers the server's stop, pause and cancel here.

import type { ActiveJobReport } from "../../../../shared/types.js";
import type { JobControl } from "../jobControl.js";
import { log } from "../log.js";

export interface Activity {
  // Whether a job is currently executing -- drives WorkerStatePush.status
  // (machineState.ts). Set/cleared only by the queue loop.
  busy: boolean;
  // Stop and pause for the job running right now (see jobControl.ts), null between
  // jobs. Driven by the heartbeat's control response; the executors are handed the
  // object itself rather than reading this.
  currentJob: JobControl | null;
  // What the heartbeat loop reports as ActiveJobReport while a job is running
  // -- job_id is set once when a job is claimed (queueLoop.ts) and never
  // undefined while `busy` is true. Phase/detail/item_idx/bytes are updated by
  // whichever job executor is currently running (updateJobReport).
  currentJobReport: ActiveJobReport | null;
  updateJobReport(patch: Partial<Omit<ActiveJobReport, "job_id">>): void;
  // Delivered on the heartbeat's control.cancel_job_ids -- ignored unless it
  // names the job actually running right now (a stale or mismatched signal,
  // e.g. one arriving just after this job already finished on its own,
  // naturally no-ops here rather than killing an unrelated process).
  requestStop(jobId: string): void;
  // Concurrently-running download_model jobs -- separate from currentJobReport
  // above, which stays reserved for the ONE serial (benchmark/build) job slot.
  // Keyed by job_id. The queue loop's download pool adds/removes entries as
  // downloads start and finish; the heartbeat loop reports Array.from(...) of
  // this on every beat (postHeartbeat's activeDownloads param) regardless of
  // whether the worker is otherwise idle or busy.
  readonly activeDownloadReports: Map<string, ActiveJobReport>;
  // One AbortController per active download, used by requestDownloadStop
  // (delivered via the heartbeat's cancel_job_ids, same channel requestStop
  // uses for the serial job) to cancel a specific in-flight fetch -- keyed
  // alongside activeDownloadReports rather than merged into it since
  // AbortController isn't JSON-serializable state.
  readonly activeDownloadControllers: Map<string, AbortController>;
  // Job ids the server has told this worker to discard (Cancel Download,
  // app/server/src/routes/workers.ts's cancel route -> heartbeat's
  // discard_job_ids), as opposed to merely pause (cancel_job_ids alone) --
  // executeDownloadModelJob checks this on abort to decide whether to delete
  // the .part file or keep it for resume. Cleared in runDownloadJob's finally
  // alongside activeDownloadReports/activeDownloadControllers.
  readonly discardRequestedJobIds: Set<string>;
  updateDownloadReport(jobId: string, patch: Partial<Omit<ActiveJobReport, "job_id">>): void;
  // Delivered on the heartbeat's cancel_job_ids -- the download equivalent of
  // requestStop. No-ops if jobId doesn't name a download this worker is
  // currently tracking (e.g. a stale/duplicate signal after it already
  // finished on its own).
  // The reason is what a job stopped while still waiting for another download of
  // its file reports (runDownloadJob); a running one reports its own.
  requestDownloadStop(jobId: string, reason?: string): void;
  requestDownloadDiscard(jobId: string): void;
}

export function createActivity(): Activity {
  const activeDownloadReports = new Map<string, ActiveJobReport>();
  const activeDownloadControllers = new Map<string, AbortController>();
  const discardRequestedJobIds = new Set<string>();

  function updateJobReport(patch: Partial<Omit<ActiveJobReport, "job_id">>): void {
    if (!activity.currentJobReport) return;
    Object.assign(activity.currentJobReport, patch);
  }

  function requestStop(jobId: string): void {
    if (activity.currentJob?.jobId !== jobId) return;
    activity.currentJob.requestStop();
    log.info(`job ${jobId}: stop requested via heartbeat control`);
  }

  function updateDownloadReport(jobId: string, patch: Partial<Omit<ActiveJobReport, "job_id">>): void {
    const cur = activeDownloadReports.get(jobId);
    if (cur) Object.assign(cur, patch);
  }

  function requestDownloadStop(jobId: string, reason = "paused by user"): void {
    activeDownloadControllers.get(jobId)?.abort(new Error(reason));
  }

  function requestDownloadDiscard(jobId: string): void {
    discardRequestedJobIds.add(jobId);
    requestDownloadStop(jobId, "cancelled by user");
  }

  const activity: Activity = {
    busy: false,
    currentJob: null,
    currentJobReport: null,
    updateJobReport,
    requestStop,
    activeDownloadReports,
    activeDownloadControllers,
    discardRequestedJobIds,
    updateDownloadReport,
    requestDownloadStop,
    requestDownloadDiscard,
  };
  return activity;
}
