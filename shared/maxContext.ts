// The largest context that still fits a memory budget.

import {
  estimateKvCacheMib,
  kvBytesPerToken,
  type KvGeometry,
  SWA_PATTERN_FALLBACK,
  swaGlobalLayersInSuffix,
} from "./kvCache.js";

// --- M1 -- Affordability inversion: given this GPU, these weights, this KV
// type -- what is the largest context that still fits and stays practical?
// Same advisory-only posture as the other fit estimates: it ranks and
// annotates, it never gates a config out of a sweep.

const DEFAULT_MAX_CTX_SCRATCH_MIB = 256;
const DEFAULT_ACTIVATIONS_HEADROOM_FRAC = 0.1;

export interface MaxCtxInput {
  // VRAM total (RAM total for CPU workers).
  totalMib: number;
  // VRAM-resident weight share for the chosen placement (ngl / n-cpu-moe);
  // null when only a full-offload number exists.
  weightsMib: number | null;
  // Graphs + driver scratch; default 256.
  scratchMib?: number;
  activationsHeadroomFrac?: number;
  // Default 1; KV splits across slots.
  parallelSlots?: number;
  // Per-token KV inputs, identical fields to the forward estimator.
  nLayer: number;
  nHeadKv: number;
  headDimK?: number;
  headDimV?: number;
  // Consumed only by the dK/dV fallback below; required together for it,
  // absent => confidence drops a level.
  nEmbd?: number;
  nHead?: number;
  cacheTypeK: string;
  cacheTypeV: string;
  slidingWindow?: number;
  // <architecture>.attention.sliding_window_pattern / .shared_kv_layers --
  // see app/worker/src/gguf.ts's GgufInfo doc comments for what each means and
  // SWA_PATTERN_FALLBACK/swaGlobalLayersInSuffix for how they refine the SWA
  // branch below. Both undefined (the common case) reproduces the exact
  // pre-existing behavior: the hardcoded ~1-in-6 fallback, no shared layers.
  slidingWindowPattern?: number;
  sharedKvLayers?: number;
  // M1's own stated fallback when confidence can only be "unknown": offer
  // the full-trained_ctx load as a conservative floor candidate, explicitly
  // labeled conservative -- never invent a weights number instead.
  trainedCtx?: number | null;
}

export interface MaxCtxEstimate {
  tokens: number;
  confidence: "good" | "rough" | "unknown";
  binding: "kv" | "weights-placement" | null;
  // Populated only alongside confidence "unknown", when trainedCtx was
  // supplied: the conservative floor candidate M1 names as the fallback.
  // Never a substitute estimate -- callers must label it conservative.
  conservativeFloorTokens?: number | null;
}

// M1's "weightsMib === null -> interpolate from any prior run's
// vram_free_before_mib/gpu_memory_model_peak pair for this model+machine":
// a measured peak minus that item's own KV cost and scratch is the
// VRAM-resident weight share for the placement that produced it. Never
// invents a weights number -- null in, null out.
export function residentWeightsMibFromPeak(
  input: KvGeometry & {
    vramPeakMib: number | null;
    contextTokens: number;
    parallelSlots?: number;
    scratchMib?: number;
  }
): number | null {
  if (input.vramPeakMib == null || input.vramPeakMib <= 0) return null;
  const kvMib = estimateKvCacheMib({ ...input, tokens: input.contextTokens });
  if (kvMib == null) return null;
  const scratch = input.scratchMib ?? DEFAULT_MAX_CTX_SCRATCH_MIB;
  return Math.max(0, Math.round(input.vramPeakMib - kvMib - scratch));
}

export function maxAffordableContext(input: MaxCtxInput): MaxCtxEstimate {
  const scratchMib = input.scratchMib ?? DEFAULT_MAX_CTX_SCRATCH_MIB;
  const headroomFrac = input.activationsHeadroomFrac ?? DEFAULT_ACTIVATIONS_HEADROOM_FRAC;
  const slots = Math.max(1, input.parallelSlots ?? 1);

  // One formula for both directions -- see ./kvCache.ts's kvBytesPerToken.
  const perToken = kvBytesPerToken(input);
  if (perToken.bytes == null || input.totalMib <= 0 || input.weightsMib == null) {
    const conservativeFloorTokens =
      input.trainedCtx != null && input.trainedCtx > 0 ? Math.floor(input.trainedCtx) : null;
    return { tokens: 0, confidence: "unknown", binding: null, conservativeFloorTokens };
  }
  const confidence: MaxCtxEstimate["confidence"] = perToken.confidence;

  const usableMib = input.totalMib * (1 - headroomFrac) - input.weightsMib - scratchMib;
  const kvBytesPerTok = perToken.bytes;
  if (usableMib <= 0 || kvBytesPerTok <= 0) {
    const binding: MaxCtxEstimate["binding"] =
      input.weightsMib + scratchMib > input.totalMib * (1 - headroomFrac) ? "weights-placement" : "kv";
    return { tokens: 0, confidence, binding };
  }

  if (input.slidingWindow != null && input.slidingWindow > 0) {
    // SWA -- direction matters because this is the inverse. The forward
    // estimator's naive all-layers-full-context error overestimates cost;
    // here the same naivety would overestimate affordable tokens, which is
    // the unsafe direction. Uses the model's own declared global:local
    // interleave period when available, falling back to the Gemma-3-style
    // ~1-in-6 assumption otherwise -- see SWA_PATTERN_FALLBACK's doc comment.
    // Local layers contribute their window-bound bytes and the global budget
    // is solved for.
    const period = input.slidingWindowPattern ?? SWA_PATTERN_FALLBACK;
    // Shared (KV-reusing) layers are themselves the model's own trailing
    // suffix (llama.cpp reuses an earlier layer's cache for exactly its LAST
    // `sharedKvLayers` blocks -- see app/worker/src/gguf.ts's
    // GgufInfo.shared_kv_layers), so subtracting a same-anchor suffix count
    // from the whole-model count is exact given the pattern assumption, the
    // same trick ./poolFit.ts's GPU/CPU split uses. Clamped to
    // nLayer-1 (never nLayer itself): llama.cpp's own gemma3n/gemma4 loader
    // asserts at least 2 layers keep an independent KV cache, so a model
    // literally cannot have zero real KV-allocating layers.
    const sharedInSuffix = Math.min(Math.max(0, input.nLayer - 1), Math.max(0, input.sharedKvLayers ?? 0));
    const totalGlobal = swaGlobalLayersInSuffix(input.nLayer, period);
    const globalInSharedTail = swaGlobalLayersInSuffix(sharedInSuffix, period);
    // Clamped to >=1: a model whose ENTIRE global-layer set happened to fall
    // inside its shared tail would make this 0, which this inversion can't
    // divide by. Treating one local layer as if it scaled with context
    // charges MORE bytes per requested token than that layer really needs,
    // which can only shrink the inverted "max affordable context" -- the
    // safe direction, consistent with this whole branch's
    // never-overestimate-affordable-tokens posture.
    const g = Math.max(1, totalGlobal - globalInSharedTail);
    const effectiveLayers = input.nLayer - sharedInSuffix;
    const perLayerBytes = kvBytesPerToken({ ...input, nLayer: 1 }).bytes ?? 0;
    // Only the g GLOBAL layers scale with the requested context; the
    // (effectiveLayers - g) local layers are capped at slidingWindow tokens
    // each no matter how large the context gets, so their cost is fixed --
    // pay it out of the budget first, then divide what's left among just the
    // g layers that actually grow. Dividing the whole budget by
    // (perLayerBytes * effectiveLayers) here (as this used to) instead of by
    // (perLayerBytes * g) undercounts each global layer's real share by a
    // factor of effectiveLayers/g -- for a 49-layer model with 1-in-6 global
    // layers, roughly 49x too little.
    const localFixedCostMib = ((effectiveLayers - g) * input.slidingWindow * perLayerBytes) / 2 ** 20;
    const globalBudgetMib = Math.max(0, usableMib - localFixedCostMib);
    const tokens = (globalBudgetMib * 2 ** 20) / (perLayerBytes * g);
    return { tokens: Math.floor(tokens), confidence: "rough", binding: "kv" };
  }

  const tokens = Math.floor((usableMib * 2 ** 20) / (kvBytesPerTok * slots));
  const binding: MaxCtxEstimate["binding"] =
    input.weightsMib + scratchMib > input.totalMib * (1 - headroomFrac) ? "weights-placement" : "kv";
  return { tokens, confidence, binding };
}
