// The heartbeat: reports this machine and its jobs, and brings back stops, pauses and the operator's settings.

import { PROBE_MAX_LOADS } from "../../../../shared/probeLadder.js";
import {
  isValidProbeMaxLoads,
  isVramDiscrepancyPolicy,
  type VramDiscrepancyPolicy,
  type WorkerStatePush,
} from "../../../../shared/types.js";
import { log } from "../log.js";
import { postHeartbeat } from "../vps-client.js";
import type { Activity } from "./activity.js";
import type { WorkerAuth } from "./auth.js";
import type { WorkerConfig } from "./config.js";

const HEARTBEAT_INTERVAL_MS = 10_000;
// While a download is active, this is the only channel that carries its
// progress to the server (see activity.ts's activeDownloadReports
// and the client's poll comment in useDownloads.ts) -- 10s made the
// progress bar sit at 0 for up to 10s after a download starts and made
// speed look like it's stalling/spiking, since the client's 2s poll was
// mostly re-reading the same stale sample. A short cadence specifically
// while downloads are in flight fixes both without changing the idle-worker
// heartbeat rate (and its server-load characteristics) at all.
const HEARTBEAT_INTERVAL_ACTIVE_DOWNLOAD_MS = 2_000;
// How soon kickHeartbeatSoon() (called the instant a download job is
// claimed) fires an out-of-cycle heartbeat -- short enough that the client's
// first 2s progress poll after starting a download has real data to show,
// long enough to not race the fetch() that's still resolving headers/status.
const HEARTBEAT_KICK_DELAY_MS = 300;

export function createHeartbeat({
  config,
  activity,
  collectState,
  withAuth,
}: {
  config: WorkerConfig;
  activity: Activity;
  collectState: () => Promise<WorkerStatePush>;
  withAuth: WorkerAuth["withAuth"];
}) {
  const { activeDownloadReports, requestDownloadDiscard, requestDownloadStop, requestStop } = activity;

  // Operator-set action for VRAM discrepancies (shared/types.ts's
  // VramDiscrepancyPolicy), refreshed from HeartbeatResponse.app_settings on
  // every beat -- flipping it on the supervise dashboard reaches an in-flight
  // run within one ~10s interval, applying from the next item onward.
  let vramDiscrepancyPolicy: VramDiscrepancyPolicy = "warn";

  // Operator-set hard cap on real model loads per N2 probe run (shared/
  // types.ts's AppSettings.probeMaxLoads), refreshed from HeartbeatResponse.
  // app_settings on every beat exactly like vramDiscrepancyPolicy above.
  // Seeded from shared/probeLadder.ts's own PROBE_MAX_LOADS rather than a
  // second hardcoded default, so the two can never drift apart before the
  // first heartbeat lands -- the live value from the server takes over on the
  // very first successful beat either way.
  let probeMaxLoads: number = PROBE_MAX_LOADS;

  let heartbeatTimer: ReturnType<typeof setTimeout> | undefined;

  // Runs forever, independent of job execution --
  // this is what lets the server see this worker as "busy" with live progress
  // for the whole duration of a job, and what delivers cancel/pause control
  // directives with a worst-case ~10s latency (or ~2s while a download is
  // active -- see HEARTBEAT_INTERVAL_ACTIVE_DOWNLOAD_MS above). A
  // self-rescheduling setTimeout rather than setInterval so the delay can
  // react to activeDownloadReports each tick, and so kickHeartbeatSoon() below
  // can pull the next tick forward instead of waiting on a fixed schedule.
  async function heartbeatTick(): Promise<void> {
    try {
      const state = await collectState();
      const res = await withAuth((token) =>
        postHeartbeat(
          config.url,
          token,
          state,
          activity.currentJobReport,
          Array.from(activeDownloadReports.values()),
          10_000
        )
      );
      // discard_job_ids is a subset of cancel_job_ids -- mark discards FIRST
      // so executeDownloadModelJob's abort handler (which may run
      // synchronously off the abort() call inside requestDownloadStop) sees
      // discardRequestedJobIds already populated for this job.
      for (const jobId of res.control.discard_job_ids) requestDownloadDiscard(jobId);
      for (const jobId of res.control.cancel_job_ids) {
        requestStop(jobId);
        requestDownloadStop(jobId);
      }
      activity.currentJob?.setPaused(res.control.pause);
      // Settings propagation channel (see HeartbeatResponse.app_settings) --
      // an unrecognized/absent value keeps whatever policy is current, so an
      // older server or a bad row can never reset a running worker to
      // anything unexpected.
      if (isVramDiscrepancyPolicy(res.app_settings?.workerVramDiscrepancyPolicy)) {
        const next = res.app_settings.workerVramDiscrepancyPolicy;
        if (next !== vramDiscrepancyPolicy) {
          vramDiscrepancyPolicy = next;
          // Self-explanatory on its own -- the raw "updated from heartbeat:
          // fail" line read like an error and sent people digging through
          // source to learn what it even controls.
          const policyMeaning: Record<typeof next, string> = {
            warn: "results with a hard VRAM fallback keep a warning attached",
            retry_once_then_fail: "hard VRAM fallback items are re-run once before failing",
            fail: "items with a hard VRAM fallback are marked failed with no results recorded",
          };
          log.info(`vram_discrepancy_policy updated from heartbeat: ${next} (${policyMeaning[next]})`);
        }
      }
      // Same propagation channel/shape as vramDiscrepancyPolicy just above --
      // an unrecognized/absent value keeps whatever cap is current, so an
      // older server or a bad row can never reset a running worker's ladder
      // budget to something unexpected.
      if (isValidProbeMaxLoads(res.app_settings?.probeMaxLoads)) {
        const next = res.app_settings.probeMaxLoads;
        if (next !== probeMaxLoads) {
          probeMaxLoads = next;
          log.info(
            `probe_max_loads updated from heartbeat: ${next} (at most ${next} real model loads per N2 probe run)`
          );
        }
      }
    } catch (err) {
      // Transient -- the server's lease is 6 heartbeats wide (LEASE_MS), so
      // one or two missed heartbeats in a row is recoverable without any
      // action here.
      log.debug(`heartbeat failed (non-fatal): ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      // Fast lane while anything byte-progress-shaped is live: the concurrent
      // model downloads (activeDownloadReports) AND a serial install_build in
      // its downloading/extracting phases -- both feed client progress bars
      // that read stale samples as stalling/spiking at the idle 10s cadence.
      const fastLane =
        activeDownloadReports.size > 0 ||
        activity.currentJobReport?.phase === "downloading" ||
        activity.currentJobReport?.phase === "extracting";
      const delay = fastLane ? HEARTBEAT_INTERVAL_ACTIVE_DOWNLOAD_MS : HEARTBEAT_INTERVAL_MS;
      heartbeatTimer = setTimeout(heartbeatTick, delay).unref();
    }
  }

  function startHeartbeatLoop(): void {
    heartbeatTimer = setTimeout(heartbeatTick, HEARTBEAT_INTERVAL_MS).unref();
  }

  // Pulls the next heartbeat forward instead of leaving a freshly-started
  // download waiting on whatever's left of the current (possibly ~10s, idle)
  // interval -- called the moment runDownloadJob claims a job. Harmless no-op
  // if called before startHeartbeatLoop has run once.
  function kickHeartbeatSoon(): void {
    if (!heartbeatTimer) return;
    clearTimeout(heartbeatTimer);
    heartbeatTimer = setTimeout(heartbeatTick, HEARTBEAT_KICK_DELAY_MS).unref();
  }

  return {
    startHeartbeatLoop,
    kickHeartbeatSoon,
    vramDiscrepancyPolicy: () => vramDiscrepancyPolicy,
    probeMaxLoads: () => probeMaxLoads,
  };
}
