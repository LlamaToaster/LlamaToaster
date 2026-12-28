// How far the layer and thread sliders go for the picked machine and model, and what they suggest.

import type { HardwareInfo, Model } from "../../types";
import { NGL_FALLBACK_MAX, THREADS_FALLBACK_MAX } from "./sweepForm";

export type SweepLimits = ReturnType<typeof sweepLimits>;

export function sweepLimits({
  noGpu,
  modelLayerCount,
  selectedMtpDraftModel,
  workerHardware,
}: {
  noGpu: boolean;
  modelLayerCount: number | null;
  selectedMtpDraftModel: Model | undefined;
  workerHardware: HardwareInfo | undefined;
}) {
  // llama.cpp's own runtime layer accounting is n_layer + 1 -- it counts the
  // output layer separately from the transformer stack (confirmed live, see
  // shared/types.ts's ResultRow.total_model_layers comment) -- so the
  // slider's max has to match that, or a fully-offloaded run's own "X/43"
  // result can look like it silently undershot a request that was actually
  // correct (see -- the exact confusion this fixes).
  const OUTPUT_LAYER = 1;
  const baseLayerCount = modelLayerCount != null ? modelLayerCount + OUTPUT_LAYER : null;

  const draftLayerCount =
    typeof selectedMtpDraftModel?.metadata.n_layer === "number"
      ? selectedMtpDraftModel.metadata.n_layer + OUTPUT_LAYER
      : null;
  const draftNglMax = noGpu ? 0 : (draftLayerCount ?? NGL_FALLBACK_MAX);
  const draftNglSuggested = noGpu ? 0 : (draftLayerCount ?? NGL_FALLBACK_MAX);
  const draftNglSuggestedLabel = noGpu
    ? "Suggested: 0 -- this worker has no GPU backend"
    : draftLayerCount != null
      ? `Suggested: ${draftLayerCount} -- offload every layer (this draft model has ${draftLayerCount}, including the output layer)`
      : `Suggested: ${NGL_FALLBACK_MAX} -- draft model's layer count isn't known yet, showing the "offload everything" default`;

  const nglMax = noGpu ? 0 : (baseLayerCount ?? NGL_FALLBACK_MAX);
  const nglSuggested = noGpu ? 0 : (baseLayerCount ?? NGL_FALLBACK_MAX);
  const nglSuggestedLabel = noGpu
    ? "Suggested: 0 -- this worker has no GPU backend"
    : baseLayerCount != null
      ? `Suggested: ${baseLayerCount} -- offload every layer (this model has ${baseLayerCount}, including the output layer)`
      : `Suggested: ${NGL_FALLBACK_MAX} -- model's layer count isn't known yet, showing the "offload everything" default`;

  // --n-cpu-moe's own N counts transformer blocks the same way llama.cpp's
  // -ngl does at the low end (0 = off), but its ceiling is modelLayerCount
  // itself, NOT baseLayerCount (+1) above -- the output layer has no MoE
  // experts of its own to keep on CPU, so it isn't part of what --n-cpu-moe
  // counts. Suggested starts at 0 regardless of context (inert by default,
  // per the feature's own "greyed out/disabled until deliberately raised"
  // intent) rather than mirroring nglSuggested's "default to max" posture.
  const cpuMoeMax = noGpu ? 0 : (modelLayerCount ?? NGL_FALLBACK_MAX);
  const cpuMoeSuggested = 0;
  const cpuMoeSuggestedLabel = noGpu
    ? "Suggested: 0 -- this worker has no GPU backend"
    : modelLayerCount != null
      ? `Suggested: 0 -- raise to keep some of this model's ${modelLayerCount} MoE layers' experts on CPU RAM instead of GPU VRAM`
      : `Suggested: 0 -- model's layer count isn't known yet`;

  const threadsMax = workerHardware?.cpu.cores || THREADS_FALLBACK_MAX;
  const threadsSuggested = Math.max(1, threadsMax - 1);
  const threadsSuggestedLabel = workerHardware?.cpu.cores
    ? `Suggested: ${threadsSuggested} -- one less than this worker's ${threadsMax} threads`
    : `Suggested: ${threadsSuggested} -- worker thread count isn't known yet, showing a default range`;

  return {
    baseLayerCount,
    draftLayerCount,
    draftNglMax,
    draftNglSuggested,
    draftNglSuggestedLabel,
    nglMax,
    nglSuggested,
    nglSuggestedLabel,
    cpuMoeMax,
    cpuMoeSuggested,
    cpuMoeSuggestedLabel,
    threadsMax,
    threadsSuggested,
    threadsSuggestedLabel,
  };
}
