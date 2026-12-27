// The registered models and which machine has which file, with what the page
// can do to them: re-read a machine's folder, delete a file, look up a size.

import { useState } from "react";
import { api } from "../../api/client";
import type { Model, Worker } from "../../types";
import { findWorkerModelFile } from "./modelRows";

export type ModelCatalog = ReturnType<typeof useModelCatalog>;

export function useModelCatalog(downloadWorker: string) {
  const [models, setModels] = useState<Model[]>([]);
  // Keyed by "<model_id>:<worker_name>" since a delete now only ever targets
  // one worker's copy, and the same model can appear (with independent
  // in-flight state) under more than one worker's section at once.
  const [deletingKey, setDeletingKey] = useState<string | null>(null);
  const [modelsMsg, setModelsMsg] = useState("");
  // Per-row state for the "look up real parameter count" backfill action --
  // keyed by model id since, unlike delete, several rows could plausibly be
  // looked up around the same time.
  const [paramLookupBusyId, setParamLookupBusyId] = useState<string | null>(null);
  const [paramLookupErr, setParamLookupErr] = useState<Record<string, string>>({});

  // Live "which worker(s) have this model's file" map -- see
  // app/server/src/routes/models.ts's /api/models/locations. Drives the
  // Local/Remote (one collapsible section per configured worker) split
  // on the page.
  const [locations, setLocations] = useState<Record<string, string[]>>({});
  const [, setUnreachableLocationWorkers] = useState<string[]>([]);

  const [refreshingModels, setRefreshingModels] = useState(false);
  const [refreshModelsMsg, setRefreshModelsMsg] = useState("");

  async function loadModels() {
    setModels(await api.listModels());
  }

  async function loadLocations() {
    try {
      const res = await api.getModelLocations();
      setLocations(res.locations);
      setUnreachableLocationWorkers(res.unreachable);
    } catch {
      // Best-effort, same posture as NewRun's hfUpdates fetch -- if this
      // route is unreachable every worker section just shows no models
      // rather than breaking the page.
    }
  }

  async function handleRefreshModels() {
    if (!downloadWorker) {
      setRefreshModelsMsg("Please select a worker first");
      return;
    }
    setRefreshingModels(true);
    setRefreshModelsMsg("");
    try {
      const res = await api.refreshModels(downloadWorker);
      setRefreshModelsMsg(res.message);
      // Poll job status until refresh finishes (may take minutes for large files),
      // then reload models/locations. Fallback to fixed interval if job endpoint fails.
      const jobId = res.job_id;
      const workerId = downloadWorker;
      const maxPolls = 60; // ~60 * 2s = 2 minutes max
      let polls = 0;
      const poll = async () => {
        polls++;
        try {
          const job = await api.getJobStatus(workerId, jobId);
          if (job.status === "completed" || job.status === "failed" || job.status === "cancelled") {
            await Promise.all([loadModels(), loadLocations()]);
            setRefreshingModels(false);
            setRefreshModelsMsg(
              job.status === "completed" ? "Refresh complete" : `Refresh ended with: ${job.status}`
            );
            return;
          }
        } catch {
          // Job not found or transient -- fall back to reloading anyway after a few polls
        }
        if (polls >= maxPolls) {
          await Promise.all([loadModels(), loadLocations()]);
          setRefreshingModels(false);
          setRefreshModelsMsg("Refresh polling timed out — reloaded available data");
          return;
        }
        setTimeout(poll, 2000);
      };
      setTimeout(poll, 2000);
    } catch (err) {
      setRefreshModelsMsg(`Error: ${err instanceof Error ? err.message : String(err)}`);
      setRefreshingModels(false);
    }
  }

  // Deletes the file from exactly one worker's model_dir -- the registry row
  // (and every other worker's copy) is left untouched, so this never hits
  // the "N run result(s) reference it" conflict the old whole-registry
  // delete could -- there's no DB data being removed here at all.
  async function handleDeleteModelFile(m: Model, worker: Worker) {
    // Prefer the worker's own reported path over the model's registered
    // filename -- for a file manually renamed/moved on disk after download,
    // those differ (see findWorkerModelFile), and sending the stale
    // registered filename here would have the worker look for a path that
    // no longer exists, silently no-opping the delete instead of removing
    // the file that's actually there.
    const filename = findWorkerModelFile(m, worker)?.path ?? (m.source === "local" ? m.filename : m.hf_file);
    if (!filename) return;
    if (
      !window.confirm(
        `Delete ${m.filename} from ${worker.displayName}? This removes it from that machine and from this list -- you can re-download or re-import it later.`
      )
    ) {
      return;
    }
    const key = `${m.id}:${worker.id}`;
    setDeletingKey(key);
    setModelsMsg("");
    try {
      const res = await api.deleteModelFileFromWorker(worker.id, filename);
      setModelsMsg(`Queued: delete ${m.filename} from ${worker.displayName}`);
      // Poll job status until the worker actually claims and finishes the
      // delete (same pattern as handleRefreshModels above) before refreshing
      // locations -- an immediate reload here used to race the job: the
      // worker hasn't deleted the file yet (it may not even have claimed the
      // job), so /api/models/locations still reported this worker as an
      // owner and the row never disappeared until an unrelated page reload
      // happened to land after the next heartbeat.
      const jobId = res.job_id;
      const workerId = worker.id;
      const maxPolls = 30; // ~30 * 2s = 1 minute max
      let polls = 0;
      const poll = async () => {
        polls++;
        try {
          const job = await api.getJobStatus(workerId, jobId);
          if (job.status === "completed" || job.status === "failed" || job.status === "cancelled") {
            await Promise.all([loadModels(), loadLocations()]);
            setDeletingKey((k) => (k === key ? null : k));
            return;
          }
        } catch {
          // Job not found or transient -- fall back to reloading anyway after a few polls
        }
        if (polls >= maxPolls) {
          await Promise.all([loadModels(), loadLocations()]);
          setDeletingKey((k) => (k === key ? null : k));
          return;
        }
        setTimeout(poll, 2000);
      };
      setTimeout(poll, 2000);
    } catch (err) {
      setModelsMsg(`Error: ${err instanceof Error ? err.message : String(err)}`);
      setDeletingKey(null);
    }
  }

  // Backfills param_count for a model registered before real HF-derived
  // lookup existed (or downloaded before this app fetched it) -- see
  // app/server/src/routes/models.ts's backfill-param-count route. Never touches
  // a worker, just the model's hf_repo, so it's fast.
  async function lookupParamCount(m: Model) {
    setParamLookupBusyId(m.id);
    setParamLookupErr((s) => ({ ...s, [m.id]: "" }));
    try {
      const res = await api.backfillModelParamCount(m.id);
      if (res.param_count == null) {
        setParamLookupErr((s) => ({ ...s, [m.id]: "Not on Hugging Face." }));
      } else {
        await loadModels();
      }
    } catch (err) {
      setParamLookupErr((s) => ({ ...s, [m.id]: err instanceof Error ? err.message : String(err) }));
    } finally {
      setParamLookupBusyId(null);
    }
  }

  return {
    models,
    locations,
    deletingKey,
    modelsMsg,
    paramLookupBusyId,
    paramLookupErr,
    refreshingModels,
    refreshModelsMsg,
    loadModels,
    loadLocations,
    handleRefreshModels,
    handleDeleteModelFile,
    lookupParamCount,
  };
}
