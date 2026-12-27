// How much video memory a requested offload needs, and the largest -ngl that still fits.

import { BYTES_PER_MIB } from "./kvCache.js";
import { placeWeightBytes, type TensorLayerBreakdown } from "./weightPlacement.js";

export const VRAM_ESTIMATE_FIXED_OVERHEAD_MIB = 512;

export interface VramNeedEstimateInput {
  modelSizeBytes: number;
  // n_layer + 1 (the output layer) -- matches llama.cpp's own "offloaded
  // X/Y" runtime convention, see shared/types.ts's ResultRow.total_model_layers.
  totalModelLayers: number;
  requestedNgl: number;
  // --n-cpu-moe -- see shared/sweep.ts's SweepItem.n_cpu_moe. Only consumed
  // alongside tensorBreakdown below; the flat fallback path has no way to
  // see which bytes are MoE-expert weights at all.
  nCpuMoe?: number;
  // Real per-tensor byte breakdown (app/worker/src/gguf.ts's readGgufInfo, see
  // ModelMetadata.tensor_layer_bytes) -- when present, drives the accurate
  // placeWeightBytes path instead of the flat per-layer average.
  // Absent/null for a model registered before this field existed (or a
  // "local" entry the app never had file bytes to parse), in which case this
  // falls back to the flat average exactly as before.
  tensorBreakdown?: TensorLayerBreakdown | null;
}

// Flat per-layer average of the whole on-disk file -- the fallback for a
// model with no real tensorBreakdown yet (see VramNeedEstimateInput). Weakest
// for MoE models specifically: a MoE layer's true footprint depends on how
// many of ITS experts actually end up GPU-resident (see --n-cpu-moe), which
// this formula has no way to see -- it just assumes every layer is the same
// size as the file-wide average. It also silently misattributes a share of
// the (often huge) token-embedding/output tensors to every requested layer,
// even though llama.cpp keeps those CPU-resident short of a full-model
// offload -- systematically overestimating VRAM need, which is the "less
// memory needed than the estimate" bug the tensor-based path above exists to
// fix. Good enough for an order-of-magnitude warning when no better data
// exists, not a precise budget. Null whenever an input can't produce a
// meaningful estimate (nothing requested, or a size/layer-count of 0) --
// callers treat null as "don't show a banner" rather than a false "fits" or
// "doesn't fit".
function estimateVramNeededMibFlat(input: VramNeedEstimateInput): number | null {
  if (input.modelSizeBytes <= 0 || input.totalModelLayers <= 0 || input.requestedNgl <= 0) return null;
  const bytesPerLayer = input.modelSizeBytes / input.totalModelLayers;
  const neededBytes = bytesPerLayer * input.requestedNgl + VRAM_ESTIMATE_FIXED_OVERHEAD_MIB * BYTES_PER_MIB;
  return Math.round(neededBytes / BYTES_PER_MIB);
}

// GPU-resident weight bytes for the requested placement, in MiB. Prefers the
// accurate tensor-based placeWeightBytes whenever a real tensorBreakdown is
// available (see TensorLayerBreakdown's doc comment for why this needs no
// per-quant-format table and stays correct for MoE/uneven-layer models),
// falling back to the flat per-layer average otherwise. See
// estimateVramNeededMibFlat above for that fallback's known weaknesses.
export function estimateVramNeededMib(input: VramNeedEstimateInput): number | null {
  if (input.requestedNgl <= 0) return null;
  if (input.tensorBreakdown && input.totalModelLayers > 0) {
    const nLayer = input.totalModelLayers - 1;
    if (nLayer > 0) {
      const { gpuBytes } = placeWeightBytes(input.tensorBreakdown, nLayer, input.requestedNgl, input.nCpuMoe ?? 0);
      return Math.round(gpuBytes / BYTES_PER_MIB + VRAM_ESTIMATE_FIXED_OVERHEAD_MIB);
    }
  }
  return estimateVramNeededMibFlat(input);
}

// Inverse of the above: the largest ngl whose estimate still fits under
// freeVramMib. Used both by the pre-flight banner (a starting suggestion)
// and the auto-cap action (CustomTest.tsx). Clamped to [0, totalModelLayers].
// Ignores nCpuMoe deliberately when a tensorBreakdown is given: this answers
// "how many layers can I add", and a caller not yet offloading any MoE
// experts to CPU should see the same ceiling regardless of what --n-cpu-moe
// might later be set to -- treating every candidate ngl as nCpuMoe:0 (the
// worst case for GPU bytes needed) keeps the suggestion conservative rather
// than optimistic.
export function estimateSafeNgl(
  modelSizeBytes: number,
  totalModelLayers: number,
  freeVramMib: number,
  tensorBreakdown?: TensorLayerBreakdown | null
): number {
  if (modelSizeBytes <= 0 || totalModelLayers <= 0) return 0;
  const usableBytes = Math.max(0, freeVramMib - VRAM_ESTIMATE_FIXED_OVERHEAD_MIB) * BYTES_PER_MIB;
  if (tensorBreakdown) {
    const nLayer = totalModelLayers - 1;
    if (nLayer > 0) {
      // Bytes are non-decreasing in ngl (each step only ever adds a block's
      // worth of tensors), so a linear scan for the largest fitting ngl is
      // safe and simple -- nLayer is at most a few hundred even for the
      // deepest real models.
      let best = 0;
      for (let ngl = 0; ngl <= totalModelLayers; ngl++) {
        const { gpuBytes } = placeWeightBytes(tensorBreakdown, nLayer, ngl, 0);
        if (gpuBytes > usableBytes) break;
        best = ngl;
      }
      return best;
    }
  }
  const bytesPerLayer = modelSizeBytes / totalModelLayers;
  const safeLayers = Math.floor(usableBytes / bytesPerLayer);
  return Math.max(0, Math.min(totalModelLayers, safeLayers));
}
