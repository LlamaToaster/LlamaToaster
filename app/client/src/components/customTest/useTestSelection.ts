// Which machine, model and draft model are picked, remembered per machine, and the models on offer.

import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../../api/client";
import type { Model } from "../../types";
import { loadLastModel, loadLastWorker, rememberLastModel, rememberLastWorker } from "./remembered";

export function useTestSelection(workerOrder: string[]) {
  const [models, setModels] = useState<Model[]>([]);
  const [modelId, setModelId] = useState("");
  // Companion --model-draft model for a base model whose MTP head isn't
  // baked into its own file (Gemma-4-style) -- unused/irrelevant for a
  // Qwen-style model with its own metadata.mtp_layers. See the mtp toggle
  // section in SweepFields.tsx for how the two cases are distinguished in the UI.
  const [mtpModelId, setMtpModelId] = useState("");
  const [workerId, setWorkerId] = useState("");
  // Live per-model HF "last modified" check, keyed by model id -- not stored
  // anywhere, just fetched once for the picker's "Updated X ago" / "update?"
  // hints. See app/server/src/routes/models.ts's /api/models/hf-updates.
  const [hfUpdates, setHfUpdates] = useState<Record<string, string | null>>({});
  // Live "which worker(s) have this model's file" map, same endpoint Models.tsx
  // uses to hide deleted-from-disk models. null until the fetch resolves --
  // see presentModels below, which treats "no data yet" the same as "nothing
  // confirmed present" rather than guessing.
  const [locations, setLocations] = useState<Record<string, string[]> | null>(null);
  // Workers the locations scan couldn't reach right now -- purely informational
  // here (presentModels below already treats an unreachable worker as having
  // nothing confirmed, same as Models.tsx's per-worker grouping does), used
  // only to explain *why* the picker looks empty for that worker.
  const [unreachableLocationWorkers, setUnreachableLocationWorkers] = useState<string[]>([]);

  useEffect(() => {
    (async () => {
      setModels(await api.listModels());
    })();
    (async () => {
      try {
        setHfUpdates(await api.getModelHfUpdates());
      } catch {
        /* best-effort -- the picker just shows no "Updated"/"update?" hints */
      }
    })();
    (async () => {
      try {
        const res = await api.getModelLocations();
        setLocations(res.locations);
        setUnreachableLocationWorkers(res.unreachable);
      } catch {
        /* best-effort -- picker falls back to the unfiltered registry, see above */
      }
    })();
  }, []);

  // Only offer models actually confirmed present -- on the currently
  // selected worker once one's picked, or on any worker before that.
  // Deliberately strict, per the user's explicit call: no remembered model
  // for an offline worker, only ones actually there right now. So unlike an
  // earlier version of this filter, there's no "unreachable/not-loaded-yet
  // -> fall back to the unfiltered registry" escape hatch -- no confirmed
  // data means nothing is offered, exactly mirroring Models.tsx's own
  // per-worker `locations[id].includes(worker.name)` gating (which likewise
  // shows nothing for a worker it couldn't reach).
  const presentModels = useMemo(() => {
    if (!locations) return [];
    if (workerId) return models.filter((m) => locations[m.id]?.includes(workerId));
    return models.filter((m) => (locations[m.id]?.length ?? 0) > 0);
  }, [models, locations, workerId]);

  // Prefer whichever worker was picked last time (if it's still configured);
  // only fall back to auto-picking the sole worker when there's nothing
  // remembered yet.
  useEffect(() => {
    if (workerId || workerOrder.length === 0) return;
    const remembered = loadLastWorker();
    if (remembered && workerOrder.includes(remembered)) {
      setWorkerId(remembered);
    } else if (workerOrder.length === 1) {
      setWorkerId(workerOrder[0]);
    }
  }, [workerOrder, workerId]);

  useEffect(() => {
    if (workerId) rememberLastWorker(workerId);
  }, [workerId]);

  // A companion model picked for one base model doesn't carry over to a
  // different one -- reset whenever the base model selection changes.
  // Skipped once when handleModelSelect below sets both modelId and
  // mtpModelId together (picking an MTP/draft row pairs them in one click) --
  // without the flag this effect would fire right after and immediately wipe
  // out the mtpModelId it just set.
  const skipMtpResetRef = useRef(false);
  useEffect(() => {
    if (skipMtpResetRef.current) {
      skipMtpResetRef.current = false;
      return;
    }
    setMtpModelId("");
  }, [modelId]);

  function handleModelSelect(newModelId: string, draftId?: string) {
    if (draftId) skipMtpResetRef.current = true;
    setModelId(newModelId);
    setMtpModelId(draftId ?? "");
  }

  // Once a worker is picked (restored or manual) and this worker's models
  // have loaded, restore whichever model was last picked *for that worker* --
  // once per worker change (restoredForRef guards against re-firing after
  // the restore itself sets modelId), and never if the user has already
  // picked something for it in this session.
  const restoredModelForRef = useRef<string | null>(null);
  useEffect(() => {
    if (!workerId || presentModels.length === 0) return;
    if (restoredModelForRef.current === workerId) return;
    restoredModelForRef.current = workerId;
    if (modelId) return;
    const remembered = loadLastModel(workerId);
    if (!remembered || !presentModels.some((m) => m.id === remembered.modelId)) return;
    const draftId =
      remembered.mtpModelId && presentModels.some((m) => m.id === remembered.mtpModelId)
        ? remembered.mtpModelId
        : undefined;
    handleModelSelect(remembered.modelId, draftId);
  }, [workerId, presentModels, modelId]);

  useEffect(() => {
    if (!workerId || !modelId) return;
    rememberLastModel(workerId, { modelId, mtpModelId });
  }, [workerId, modelId, mtpModelId]);

  return {
    models,
    setModels,
    modelId,
    mtpModelId,
    setMtpModelId,
    workerId,
    setWorkerId,
    hfUpdates,
    unreachableLocationWorkers,
    presentModels,
    handleModelSelect,
  };
}
