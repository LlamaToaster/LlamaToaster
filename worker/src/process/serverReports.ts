// Reporting to the server: what must arrive is retried, progress is sent once and forgotten.

import { existsSync, readFileSync } from "node:fs";
import { gzipSync } from "node:zlib";
import type {
  ModelDownloadCallbackInput,
  ProbeAttemptReport,
  TestItemTerminalInput,
  TestItemTickInput,
} from "../../../shared/types.js";
import { sleep } from "../jobs/services.js";
import { log } from "../log.js";
import {
  HttpError,
  postModelDownloadResult,
  postProbeAttempt,
  postTestItemUpdate,
  pushTestLog,
  reportJobResult,
} from "../vps-client.js";
import type { WorkerAuth } from "./auth.js";
import type { WorkerConfig } from "./config.js";

const ITEM_RETRY_DELAYS_MS = [2000, 4000, 8000, 16000, 32000];

export type ServerReports = ReturnType<typeof createServerReports>;

export function createServerReports({
  config,
  withAuth,
  runLogFilePath,
}: {
  config: WorkerConfig;
  withAuth: WorkerAuth["withAuth"];
  runLogFilePath: (runId: string) => string;
}) {
  // The worker has no local record of a run once it's dispatched -- the server
  // is the only place run/item status lives. If a terminal update can't reach
  // it, retry with backoff rather than silently dropping the outcome and
  // leaving that item (and potentially the whole run) stuck "running" forever
  // with no way to recover it short of manual DB surgery.
  async function safeItemTerminal(
    runId: string,
    idx: number,
    payload: TestItemTerminalInput
  ): Promise<void> {
    for (let attempt = 0; ; attempt++) {
      try {
        await withAuth((token) => postTestItemUpdate(config.url, token, runId, idx, payload, 10_000));
        log.info(`item update ok for run ${runId} item ${idx} (status=${payload.status}, attempt ${attempt + 1})`);
        return;
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        if (attempt >= ITEM_RETRY_DELAYS_MS.length) {
          log.error(
            `item update failed for run ${runId} item ${idx} after ${attempt + 1} attempts, giving up: ${message}`
          );
          return;
        }
        const delay = ITEM_RETRY_DELAYS_MS[attempt];
        log.warn(
          `item update attempt ${attempt + 1} failed for run ${runId} item ${idx}, retrying in ${delay}ms: ${message}`
        );
        await sleep(delay);
      }
    }
  }

  // Reports a finished job's outcome, retrying on its own -- separately from
  // executing the job, so a network blip while reporting success can never be
  // turned into an ok:false that fails a job (and for install_build, its whole
  // run) that actually worked (audit 2026-10-11 N5). The job stays this
  // worker's active one meanwhile, so heartbeats keep its lease alive. If
  // every attempt fails, the server requeues the job once the lease runs out;
  // the re-run skips finished items (BenchmarkJob.completed_idx) and repeated
  // item reports are no-ops. A 4xx (e.g. the job is no longer ours) isn't
  // worth retrying.
  async function reportJobOutcome(jobId: string, outcome: { ok: true } | { ok: false; error: string }): Promise<void> {
    for (let attempt = 0; ; attempt++) {
      try {
        await withAuth((token) => reportJobResult(config.url, token, config.machine_id!, jobId, outcome));
        return;
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        const clientError = err instanceof HttpError && err.status >= 400 && err.status < 500 && err.status !== 408 && err.status !== 429;
        if (clientError || attempt >= ITEM_RETRY_DELAYS_MS.length) {
          log.error(`could not report job ${jobId} ${outcome.ok ? "completion" : "failure"} to the server, giving up: ${message}`);
          return;
        }
        const delay = ITEM_RETRY_DELAYS_MS[attempt];
        log.warn(`reporting job ${jobId} failed (attempt ${attempt + 1}), retrying in ${delay}ms: ${message}`);
        await sleep(delay);
      }
    }
  }

  // Fire-and-forget: losing one tick is harmless (the next tick or the
  // terminal update catches the server up), so this deliberately doesn't
  // retry or block the caller on the network round trip.
  function sendTick(runId: string, idx: number, tick: TestItemTickInput): void {
    withAuth((token) => postTestItemUpdate(config.url, token, runId, idx, tick, 3000)).catch((err) => {
      log.debug(
        `tick failed for run ${runId} item ${idx} (non-fatal): ${err instanceof Error ? err.message : String(err)}`
      );
    });
  }

  // N2 live progress -- same fire-and-forget posture as sendTick above: losing
  // one rung's tick is harmless (the final postProbeResult call at the end of
  // the ladder still reports everything through replaceForRun), so this
  // deliberately doesn't retry or block the ladder loop on the round trip.
  function sendProbeAttemptTick(runId: string, seq: number, attempt: ProbeAttemptReport): void {
    withAuth((token) => postProbeAttempt(config.url, token, runId, seq, attempt)).catch((err) => {
      log.debug(
        `probe attempt tick failed for run ${runId} seq ${seq} (non-fatal): ${err instanceof Error ? err.message : String(err)}`
      );
    });
  }

  // Same retry-with-backoff posture as safeItemTerminal above -- this is the
  // only thing that gets a completed download registered as a Model
  // server-side, so losing it silently would leave a fully downloaded file on
  // disk the app never learns about. Returns whether delivery ultimately
  // succeeded so callers can distinguish that from a silently-swallowed
  // failure -- see executeDownloadModelJob's success path, which used to
  // report the job as complete even when this returned false.
  async function safeReportDownloadResult(payload: ModelDownloadCallbackInput): Promise<boolean> {
    const key = `${payload.hf_repo}/${payload.hf_file}`;
    for (let attempt = 0; ; attempt++) {
      try {
        await withAuth((token) => postModelDownloadResult(config.url, token, payload, 10_000));
        log.info(`download callback ok for ${key} (ok=${payload.ok}, attempt ${attempt + 1})`);
        return true;
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        if (attempt >= ITEM_RETRY_DELAYS_MS.length) {
          log.error(`download callback failed for ${key} after ${attempt + 1} attempts, giving up: ${message}`);
          return false;
        }
        const delay = ITEM_RETRY_DELAYS_MS[attempt];
        log.warn(`download callback attempt ${attempt + 1} failed for ${key}, retrying in ${delay}ms: ${message}`);
        await sleep(delay);
      }
    }
  }

  // Best-effort push of a completed run's log to the server (MULTIUSER_PLAN.md
  // §1.10) -- gzipped, identified by X-Machine-Id. Called from
  // executeBenchmarkJob's finally block regardless of outcome (stopped/failed
  // runs still get a log). A failure here is logged but never thrown -- losing
  // the log is unfortunate, not a reason to fail the whole job when every item
  // already reported its own outcome individually.
  async function pushTestLogIfPresent(runId: string): Promise<void> {
    try {
      const path = runLogFilePath(runId);
      if (!existsSync(path)) return;
      const text = readFileSync(path, "utf8");
      const gzipped = gzipSync(Buffer.from(text, "utf8"));
      await withAuth((token) => pushTestLog(config.url, token, config.machine_id!, runId, gzipped));
      log.info(`run ${runId}: log pushed (${gzipped.length}B gzipped)`);
    } catch (err) {
      log.warn(`run ${runId}: failed to push log (non-fatal): ${err instanceof Error ? err.message : String(err)}`);
    }
  }

  return {
    safeItemTerminal,
    reportJobOutcome,
    sendTick,
    sendProbeAttemptTick,
    safeReportDownloadResult,
    pushTestLogIfPresent,
  };
}
