// Whether the sweep's GPU layers fit the memory that is free on the machine right now.

import { useEffect, useMemo, useState } from "react";
import { macosMajor, resolveMetalBudget } from "../../../../../shared/metalBudget";
import { api } from "../../api/client";
import type { HardwareInfo, Model, WorkerVramInfo } from "../../types";
import { estimateSafeNgl, estimateVramNeededMib } from "../../vramEstimate";
import type { Sweep } from "./sweepForm";

export type VramFitEstimate = NonNullable<ReturnType<typeof useMemoryCheck>["vramFitEstimate"]>;

export function useMemoryCheck({
  workerId,
  workerHardware,
  selectedModel,
  baseLayerCount,
  sweep,
}: {
  workerId: string;
  workerHardware: HardwareInfo | undefined;
  selectedModel: Model | undefined;
  baseLayerCount: number | null;
  sweep: Sweep;
}) {
  // Live free-VRAM reading for the pre-flight VRAM-fit banner below (see
  // shared/vramEstimate.ts) -- fetched once per worker pick, not polled, so
  // it stays cheap and non-intrusive. null while unfetched, while no worker
  // is picked yet, or if the fetch failed (e.g. a cpu-backend worker with
  // nothing meaningful to report) -- vramFitEstimate below treats null the
  // same "don't guess" way every other unknown-context value on this page
  // does (see nglMax's NGL_FALLBACK_MAX fallback).
  const [liveVram, setLiveVram] = useState<WorkerVramInfo | null>(null);
  useEffect(() => {
    setLiveVram(null);
    if (!workerId) return;
    let cancelled = false;
    api
      .getWorkerVram(workerId)
      .then((info) => {
        if (!cancelled) setLiveVram(info);
      })
      .catch(() => {
        if (!cancelled) setLiveVram(null);
      });
    return () => {
      cancelled = true;
    };
  }, [workerId]);

  // Pre-flight VRAM-fit estimate -- null (no banner) whenever any input is
  // unknown (model size, layer count, or a live VRAM reading), same "don't
  // guess" posture as nglSuggestedLabel's own NGL_FALLBACK_MAX fallback
  // in sweepLimits.ts. Uses the highest -ngl value currently in the sweep (worst case for
  // VRAM) and the LOWEST --n-cpu-moe value (0 if unset -- the worst case,
  // since a higher n_cpu_moe only ever moves MORE bytes off GPU). Prefers the
  // model's real per-tensor breakdown when available -- see
  // shared/vramEstimate.ts's placeWeightBytes -- falling back to the flat
  // per-layer average (weakest for MoE/large-vocab models) otherwise.
  // On a Mac the GPU may hold only part of the unified pool (Metal's
  // working-set limit); everything below checks against that, not the pool.
  const metalLimit = useMemo(() => {
    if (workerHardware?.platform !== "darwin" || workerHardware.unified_memory !== true) return null;
    const totalMib =
      liveVram?.gpu_memory_total_mib ?? (workerHardware.mem_total_bytes ? workerHardware.mem_total_bytes / 1048576 : 0);
    const listed = workerHardware.gpu.find((g) => g.vram_listed_total_mb != null)?.vram_listed_total_mb;
    return resolveMetalBudget({ totalMib, listedMib: listed, macosMajor: macosMajor(workerHardware.os?.name) });
  }, [workerHardware, liveVram]);

  const vramFitEstimate = useMemo(() => {
    if (!selectedModel || baseLayerCount == null || liveVram?.vram_free_before_mib == null) return null;
    const requestedNgl = sweep.n_gpu_layers.length > 0 ? Math.max(...sweep.n_gpu_layers) : 0;
    if (requestedNgl <= 0) return null;
    const nCpuMoe = sweep.n_cpu_moe.length > 0 ? Math.min(...sweep.n_cpu_moe) : 0;
    const tensorBreakdown = selectedModel.metadata.tensor_layer_bytes ?? null;
    const neededMib = estimateVramNeededMib({
      modelSizeBytes: selectedModel.size_bytes,
      totalModelLayers: baseLayerCount,
      requestedNgl,
      nCpuMoe,
      tensorBreakdown,
    });
    if (neededMib == null) return null;
    // Pool free, capped by what is left under the Metal limit on a Mac.
    const poolFree = liveVram.vram_free_before_mib;
    const poolTotal = liveVram.gpu_memory_total_mib;
    const freeMib =
      metalLimit && poolTotal != null
        ? Math.min(poolFree, Math.max(0, metalLimit.mib - (poolTotal - poolFree)))
        : poolFree;
    return {
      modelSizeBytes: selectedModel.size_bytes,
      neededMib,
      freeMib,
      safeNgl: estimateSafeNgl(selectedModel.size_bytes, baseLayerCount, freeMib, tensorBreakdown),
      fits: neededMib <= freeMib,
    };
  }, [selectedModel, baseLayerCount, sweep.n_gpu_layers, sweep.n_cpu_moe, liveVram, metalLimit]);

  return { liveVram, metalLimit, vramFitEstimate };
}
