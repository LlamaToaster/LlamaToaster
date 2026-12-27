// Downloads from Hugging Face to a machine: starting, pausing and cancelling
// them, and following their progress until the worker is done.

import { useEffect, useRef, useState } from "react";
import { api, ApiError } from "../../api/client";
import type { HfFileEntry, Worker } from "../../types";
import { downloadKey, type DownloadState, loadPersistedDownloads, persistDownloads } from "./downloadState";

export type Downloads = ReturnType<typeof useDownloads>;

export function useDownloads({
  downloadWorker,
  setHfMsg,
  loadModels,
  loadLocations,
}: {
  downloadWorker: string;
  setHfMsg: (msg: string) => void;
  loadModels: () => Promise<void>;
  loadLocations: () => Promise<void>;
}) {
  const [pickWorkerWarning, setPickWorkerWarning] = useState(false);
  const workerPickerRef = useRef<HTMLSelectElement>(null);

  const [downloading, setDownloading] = useState<Record<string, DownloadState>>(loadPersistedDownloads);
  // { bytes, total } -- read off the owning worker's activeJobProgress,
  // not a dedicated per-file progress endpoint
  // (deleted, see the poll effect below). total is null until the worker
  // reports Content-Length.
  const [progress, setProgress] = useState<Record<string, { bytes: number; total: number | null }>>({});
  const [speeds, setSpeeds] = useState<Record<string, number>>({});
  // True while a download job sits behind the worker's max_concurrent_downloads
  // cap (worker_jobs.status still 'pending', never claimed) -- set/cleared by
  // the poll effect below. Drives showing "Queued" with a static bar instead
  // of "Starting…" with the indeterminate animation, which used to show for
  // both cases identically even though "queued, worker hasn't touched it yet"
  // and "claimed, about to report its first byte" are different states.
  const [queuedKeys, setQueuedKeys] = useState<Record<string, boolean>>({});
  const prevSampleRef = useRef<Record<string, { bytes: number; time: number }>>({});
  // Exponential moving average of each download's speed, keyed by path --
  // the raw poll-to-poll delta (see the effect below) is noisy on its own:
  // a 750ms sampling window is short enough that normal jitter in when the
  // worker's event loop gets to flush a chunk (worse with multiple downloads
  // competing for the same worker's bandwidth/CPU) shows up as visible
  // spikes. Smoothing the *displayed* rate instead of widening the sampling
  // window keeps the number responsive while damping single-sample noise.
  const smoothedSpeedRef = useRef<Record<string, number>>({});
  const seenRef = useRef<Record<string, boolean>>({});
  const missesRef = useRef<Record<string, number>>({});

  useEffect(() => {
    persistDownloads(downloading);
  }, [downloading]);

  // Cleans up a download once the worker stops reporting progress for it --
  // the only signal available that it's done, since the worker's download
  // now runs fully in the background (see app/worker/src/index.ts's POST
  // /models/download) and doesn't distinguish "finished" from "failed" via
  // this progress endpoint, only "no longer in flight". Refreshing the model
  // list either way is harmless: it either surfaces the newly-registered
  // model or changes nothing. This is the *only* completion path now -- the
  // POST that starts a download resolves as soon as the worker acks it, long
  // before the transfer itself finishes, so there's no blocking call left to
  // hang cleanup off of.
  // Shared by finalizeDownload (genuine completion/failure) and
  // handleCancelDownload (user-discarded) -- just the bookkeeping common to
  // both, since only the messaging/loadModels behavior after differs.
  function removeDownloadState(key: string) {
    setDownloading((d) => {
      const next = { ...d };
      delete next[key];
      return next;
    });
    setProgress((p) => {
      const next = { ...p };
      delete next[key];
      return next;
    });
    setSpeeds((s) => {
      const next = { ...s };
      delete next[key];
      return next;
    });
    setQueuedKeys((q) => {
      if (!(key in q)) return q;
      const next = { ...q };
      delete next[key];
      return next;
    });
    delete prevSampleRef.current[key];
    delete smoothedSpeedRef.current[key];
    delete seenRef.current[key];
    delete missesRef.current[key];
  }

  function finalizeDownload(key: string) {
    const label = downloading[key]?.file.path ?? key;
    removeDownloadState(key);
    setHfMsg(`${label} is no longer downloading -- refreshed the model list.`);
    // Both calls matter: loadModels() brings in the new registry row, but
    // presentModels/modelsByWorker gate visibility on `locations` (which
    // worker actually has the file) -- see handleDeleteModelFile in useModelCatalog.ts for
    // the same pairing. Without loadLocations() too, a freshly-completed
    // download stays invisible until a manual page reload.
    void loadModels();
    void loadLocations();
    // Safety net: the worker's progress entry disappearing only means the
    // byte transfer is done, not that the server has finished registering
    // the model (that still needs the worker's callback to reach
    // POST /api/models/download-callback and hit repo.registerModel -- see
    // app/worker/src/jobs/download.ts's executeDownloadModelJob). The pass above can race ahead
    // of that and miss the new row/location; this second pass catches it.
    setTimeout(() => {
      void loadModels();
      void loadLocations();
    }, 2000);
  }

  // Reads progress off the owning worker's activeDownloads (one
  // GET /api/workers read per tick, not one call per file) instead of a
  // dedicated per-file progress endpoint -- that endpoint doesn't exist
  // anymore (workers push progress via their
  // heartbeat, roughly every 10s, not continuously). Polling faster than
  // that heartbeat cadence wouldn't see any new data, so this ticks every 2s
  // (matching RunDetail's own live-poll interval) rather than the old 750ms.
  //
  // Each entry is matched by jobId now (app/worker/src/process/downloads.ts's pool
  // reports every concurrently-active download's own progress, keyed by its
  // own job id) rather than string-matching a single shared activeJobProgress
  // -- several downloads on the SAME worker genuinely run and report progress
  // at once now, not just one at a time.
  useEffect(() => {
    const entries = Object.entries(downloading);
    if (entries.length === 0) return;

    async function poll() {
      let workerList: Worker[];
      try {
        workerList = await api.listWorkers();
      } catch {
        return; // transient -- try again next tick
      }
      const byId = new Map(workerList.map((w) => [w.id, w]));

      for (const [key, state] of entries) {
        if (state.paused) continue; // legitimately gone from activeDownloads forever -- nothing to poll for
        const worker = byId.get(state.workerId);
        const active = worker?.activeDownloads?.find((d) => d.job_id === state.jobId);

        if (active) {
          seenRef.current[key] = true;
          missesRef.current[key] = 0;
          // Real progress data exists -- definitely not merely queued anymore
          // (covers a job that was pending a moment ago and just got claimed).
          setQueuedKeys((q) => (q[key] ? { ...q, [key]: false } : q));
          const bytes = active.bytes ?? 0;
          const total = active.total_bytes ?? null;
          setProgress((prev) => ({ ...prev, [key]: { bytes, total } }));
          const prevSample = prevSampleRef.current[key];
          const now = Date.now();
          // The server-side number only moves once per worker heartbeat
          // (app/worker/src/process/heartbeat.ts's HEARTBEAT_INTERVAL_MS/_ACTIVE_DOWNLOAD_MS),
          // which can still be slower than this 2s poll. Only recompute speed
          // when bytes actually advanced since the last real sample --
          // treating an unchanged poll as "0 B/s just now" (the old
          // behavior) fed a false near-zero reading into the EMA below on
          // every poll that re-read stale data, then a compensating spike
          // (delta measured over just the last ~2s) the moment fresh data
          // landed, which is exactly the "speed drops then jumps" jitter.
          // Leaving prevSample untouched on a no-change poll instead keeps
          // the window anchored to the last genuine reading, so the next
          // real delta is measured over its true elapsed time.
          if (prevSample && now > prevSample.time && bytes !== prevSample.bytes) {
            const instantBytesPerSec = Math.max(0, ((bytes - prevSample.bytes) / (now - prevSample.time)) * 1000);
            // EMA with alpha ~0.25 -- smooths sample-to-sample jitter without
            // lagging too far behind a real step change.
            const SPEED_SMOOTHING_ALPHA = 0.25;
            const prevSmoothed = smoothedSpeedRef.current[key];
            const smoothed =
              prevSmoothed == null
                ? instantBytesPerSec
                : prevSmoothed + SPEED_SMOOTHING_ALPHA * (instantBytesPerSec - prevSmoothed);
            smoothedSpeedRef.current[key] = smoothed;
            setSpeeds((s) => ({ ...s, [key]: smoothed }));
            prevSampleRef.current[key] = { bytes, time: now };
          } else if (!prevSample) {
            prevSampleRef.current[key] = { bytes, time: now };
          }
        } else if (seenRef.current[key]) {
          // Was actively downloading and just dropped out of activeDownloads.
          // A short grace period first, since the worker's heartbeat cadence
          // means "just changed" and "genuinely done" look identical for a
          // tick or two -- but past that grace period, confirm with the
          // server (same getDownloadStatus check the "never seen" branch
          // below always used) instead of trusting the miss count alone. A
          // job can legitimately vanish from activeDownloads while still
          // genuinely in progress -- e.g. its lease got reaped back to
          // 'pending' for retry (app/server/src/reaper.ts) while the worker
          // itself is still actually mid-transfer -- and blindly finalizing
          // after 3 misses used to drop a real in-progress download from the
          // UI (most visible right after a page reload, when seenRef has
          // just been freshly re-established and hasn't built up any slack).
          const misses = (missesRef.current[key] ?? 0) + 1;
          missesRef.current[key] = misses;
          const SEEN_GRACE_MISSES = 3;
          if (misses < SEEN_GRACE_MISSES) continue;
          try {
            const { status } = await api.getDownloadStatus(state.workerId, state.jobId);
            if (status === "pending" || status === "claimed") {
              missesRef.current[key] = 0; // confirmed still alive -- a future real gap gets its own fresh grace window
              continue;
            }
            finalizeDownload(key); // completed/failed/cancelled
          } catch (err) {
            if (err instanceof ApiError && err.status === 404) {
              finalizeDownload(key); // job/worker genuinely gone
            }
            // otherwise transient (network hiccup, server restart) -- try again next tick, still missing
          }
        } else {
          // Never seen active yet -- could be queued behind the worker's
          // max_concurrent_downloads cap (a pending job never appears in
          // activeDownloads until claimed, and can legitimately wait there
          // for a long time) rather than actually gone. Ask the server which
          // it is instead of guessing from a timeout, so a merely-queued
          // download doesn't get wrongly finalized as "dropped".
          try {
            const { status } = await api.getDownloadStatus(state.workerId, state.jobId);
            if (status === "pending") {
              setQueuedKeys((q) => (q[key] ? q : { ...q, [key]: true }));
              continue;
            }
            if (status === "claimed") {
              // Claimed but still absent from activeDownloads (e.g. it hasn't
              // reported its first byte yet) -- no longer merely queued.
              setQueuedKeys((q) => (q[key] ? { ...q, [key]: false } : q));
              continue;
            }
            finalizeDownload(key); // completed/failed/cancelled
          } catch (err) {
            if (err instanceof ApiError && err.status === 404) {
              finalizeDownload(key); // job/worker genuinely gone
            }
            // otherwise transient (network hiccup, server restart) -- try again next tick
          }
        }
      }
    }
    void poll();
    const id = setInterval(poll, 2000);
    return () => clearInterval(id);
    // Restarted whenever `downloading` changes, which is all finalizeDownload
    // reads; listing the function (new every render) would restart the poll
    // on every render instead.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [downloading]);

  async function handleDownload(repoId: string, file: HfFileEntry) {
    if (!downloadWorker) {
      setPickWorkerWarning(true);
      workerPickerRef.current?.focus();
      workerPickerRef.current?.scrollIntoView({ behavior: "smooth", block: "center" });
      return;
    }
    setPickWorkerWarning(false);
    await startDownload(downloadWorker, repoId, file);
  }

  async function startDownload(workerId: string, repoId: string, file: HfFileEntry) {
    setHfMsg("");
    try {
      // Resolves once the download is queued, not once it's done -- the
      // actual transfer happens once the worker claims the job (may take up
      // to one queue-poll cycle even for an idle machine), so completion is
      // only observable via the progress-poll effect below, same as an
      // entry restored from localStorage after a refresh. finalizeDownload
      // is the one place that ever clears `downloading` now. Also doubles as
      // "Resume" (ActiveDownloads.tsx) -- calling
      // this again for the same worker/repo/file just re-queues a fresh
      // download_model job, which the worker's own .part-file detection
      // (app/worker/src/jobs/download.ts's executeDownloadModelJob) picks up and
      // continues rather than restarting from byte 0.
      const { job_id } = await api.downloadHfFile(workerId, repoId, file.path);
      setDownloading((d) => ({
        ...d,
        [downloadKey(workerId, repoId, file.path)]: { repoId, workerId, startedAt: Date.now(), file, jobId: job_id },
      }));
    } catch (err) {
      setHfMsg(`Error: ${err instanceof Error ? err.message : String(err)}`);
    }
  }

  async function handlePauseDownload(key: string) {
    const state = downloading[key];
    if (!state) return;
    try {
      await api.pauseDownload(state.workerId, state.jobId);
      setDownloading((d) => (d[key] ? { ...d, [key]: { ...d[key], paused: true } } : d));
    } catch (err) {
      setHfMsg(`Error pausing: ${err instanceof Error ? err.message : String(err)}`);
    }
  }

  async function handleResumeDownload(key: string) {
    const state = downloading[key];
    if (!state) return;
    // On the download's own machine, which holds the partial file, whatever
    // the picker says now. startDownload overwrites this same key (downloadKey
    // is deterministic off worker/repo/path, not jobId) with a fresh, unpaused
    // entry.
    await startDownload(state.workerId, state.repoId, state.file);
  }

  async function handleCancelDownload(key: string) {
    const state = downloading[key];
    if (!state) return;
    const label = state.file.path;
    try {
      await api.cancelDownload(state.workerId, state.jobId);
      // Unlike a pause->finalize, there's genuinely nothing left (the
      // worker deletes the .part file too), so this skips finalizeDownload's
      // loadModels() calls -- nothing new could have been registered.
      removeDownloadState(key);
      setHfMsg(`${label} cancelled -- the partial download was deleted.`);
    } catch (err) {
      setHfMsg(`Error cancelling: ${err instanceof Error ? err.message : String(err)}`);
    }
  }

  return {
    downloading,
    progress,
    speeds,
    queuedKeys,
    pickWorkerWarning,
    setPickWorkerWarning,
    workerPickerRef,
    handleDownload,
    handlePauseDownload,
    handleResumeDownload,
    handleCancelDownload,
  };
}
