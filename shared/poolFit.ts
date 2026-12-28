// Does a configuration fit video memory and system RAM.

import {
  BYTES_PER_MIB,
  estimateKvCacheMib,
  kvBytesPerToken,
  SWA_PATTERN_FALLBACK,
  swaGlobalLayersInSuffix,
} from "./kvCache.js";
import { VRAM_ESTIMATE_FIXED_OVERHEAD_MIB } from "./vramNeed.js";
import { placeWeightBytes, type TensorLayerBreakdown } from "./weightPlacement.js";

// --- Dual-pool (VRAM + RAM) fit check ---------------------------------------
//
// Extends the single-pool inversion (./maxContext.ts) to what a partial -ngl offload
// actually creates: some layers' weights and KV cache sit in VRAM, the rest
// sit in system RAM, and both budgets must be checked independently -- except
// on a unified-memory machine (Metal, or any GPU with vram_dynamic:true),
// where VRAM and RAM are literally the same bytes and a split two-pool check
// would double-count them.
//
// Reuses kvBytesPerToken/estimateKvCacheMib UNCHANGED for the non-SWA case:
// because that formula is linear in nLayer, the GPU share of KV cache is the
// same call with nLayer:ngl and the CPU share is nLayer:(kvLayerCount-ngl) --
// no new KV math needed, just re-parameterizing the existing one twice.
//
// When slidingWindow IS set, splits each side's KV further into its global
// (full-attention) and local (window-bound) layer counts via
// swaGlobalLayersInSuffix, rather than falling back to the plain formula's
// blanket overestimate: llama.cpp always offloads the LAST `ngl` blocks
// first (placeWeightBytes' own i_gpu_start convention), and the Gemma-style
// pattern's global layer is always the model's LAST block -- so the
// GPU-resident side is always a suffix ending at that same anchor, making
// swaGlobalLayersInSuffix(gpuKvLayers) exact (given the pattern assumption),
// not just a whole-model approximation. The CPU side's global count is
// simply whatever's left: swaGlobalLayersInSuffix(kvLayerCount) -
// swaGlobalLayersInSuffix(gpuKvLayers) -- exact for the same reason, since
// both counts are taken from the same anchored pattern. Confidence still
// drops one level whenever slidingWindow is set (dualPoolConfidence below):
// even with a real slidingWindowPattern period read from the header, which
// layers carry NO independent KV at all still relies on sharedKvLayers being
// exactly the model's trailing N blocks (see swaGlobalLayersInSuffix's own
// doc comment) rather than something read layer-by-layer.
//
// sharedKvLayers (when set) further excludes the model's trailing
// KV-reusing blocks from both the global and local counts entirely -- see
// GgufInfo.shared_kv_layers's doc comment -- using the same suffix-anchored
// subtraction trick, since that trailing block is itself just another suffix
// of the same anchored pattern.

export const RAM_ESTIMATE_FIXED_OVERHEAD_MIB = 512;

export interface PoolReading {
  freeMib: number | null;
  totalMib: number | null;
}

export interface DualPoolInput {
  modelSizeBytes: number;
  // n_layer + 1, same convention as estimateVramNeededMib.
  totalModelLayers: number;
  // Raw n_layer (NO +1) -- only transformer layers carry a KV cache.
  kvLayerCount: number;
  ngl: number;
  ctxTokens: number;
  nHeadKv: number;
  headDimK?: number;
  headDimV?: number;
  nEmbd?: number;
  nHead?: number;
  cacheTypeK: string;
  cacheTypeV: string;
  slidingWindow?: number;
  // See MaxCtxInput's matching fields for what each means.
  slidingWindowPattern?: number;
  sharedKvLayers?: number;
  parallelSlots?: number;
  vram: PoolReading;
  ram: PoolReading;
  // Metal, or any visible GPU with vram_dynamic:true.
  unifiedPool: boolean;
  // --n-cpu-moe -- see shared/sweep.ts's SweepItem.n_cpu_moe. Only consumed
  // alongside tensorBreakdown below.
  nCpuMoe?: number;
  // Real per-tensor byte breakdown -- see estimateVramNeededMib's own doc
  // comment (VramNeedEstimateInput.tensorBreakdown) for what this changes and
  // why. Absent/null falls back to the flat per-layer average exactly as
  // before.
  tensorBreakdown?: TensorLayerBreakdown | null;
}

export interface PoolFit {
  weightsMib: number;
  kvMib: number;
  neededMib: number;
  freeMib: number | null;
  // null = insufficient data (no live reading yet) -- never treated as
  // "doesn't fit". Callers must branch on all three states explicitly.
  fits: boolean | null;
}

export interface DualPoolFit {
  gpu: PoolFit;
  cpu: PoolFit;
  unifiedPool: boolean;
  fits: boolean | null;
  confidence: "good" | "rough" | "unknown";
  // Unified pool only: the GPU-resident part against the GPU's own budget
  // (Metal's working-set limit), when one was read.
  gpuBudget?: PoolFit;
}

function dualPoolConfidence(input: DualPoolInput): "good" | "rough" | "unknown" {
  const base = kvBytesPerToken({
    nLayer: input.kvLayerCount,
    nHeadKv: input.nHeadKv,
    headDimK: input.headDimK,
    headDimV: input.headDimV,
    nEmbd: input.nEmbd,
    nHead: input.nHead,
    cacheTypeK: input.cacheTypeK,
    cacheTypeV: input.cacheTypeV,
  }).confidence;
  if (base === "unknown") return "unknown";
  return input.slidingWindow != null && input.slidingWindow > 0 ? "rough" : base;
}

export function computeDualPoolFit(input: DualPoolInput): DualPoolFit {
  const ngl = Math.max(0, Math.min(Math.round(input.ngl), input.totalModelLayers));
  let gpuWeightsMib: number;
  let cpuWeightsMib: number;
  if (input.tensorBreakdown && input.kvLayerCount > 0) {
    const { gpuBytes, cpuBytes } = placeWeightBytes(input.tensorBreakdown, input.kvLayerCount, ngl, input.nCpuMoe ?? 0);
    gpuWeightsMib = gpuBytes / BYTES_PER_MIB;
    cpuWeightsMib = cpuBytes / BYTES_PER_MIB;
  } else {
    const bytesPerLayer = input.modelSizeBytes / input.totalModelLayers;
    gpuWeightsMib = (bytesPerLayer * ngl) / BYTES_PER_MIB;
    cpuWeightsMib = (bytesPerLayer * (input.totalModelLayers - ngl)) / BYTES_PER_MIB;
  }

  // ngl's range includes the output layer, which carries no KV -- clamping
  // against kvLayerCount (not totalModelLayers) matches llama.cpp's own
  // offload order, where the output layer is offloaded only once ngl exceeds
  // n_layer, so this correctly counts only real KV-bearing layers per side.
  const gpuKvLayers = Math.min(ngl, input.kvLayerCount);
  const cpuKvLayers = input.kvLayerCount - gpuKvLayers;
  const kvGeometry = {
    nHeadKv: input.nHeadKv,
    headDimK: input.headDimK,
    headDimV: input.headDimV,
    nEmbd: input.nEmbd,
    nHead: input.nHead,
    cacheTypeK: input.cacheTypeK,
    cacheTypeV: input.cacheTypeV,
  };
  // estimateKvCacheMib returns null when nLayer<=0 -- the ?? 0 fallback is
  // correct here: zero GPU-resident KV layers genuinely need zero GPU KV
  // bytes, not "unknown".
  let gpuKvMib: number;
  let cpuKvMib: number;
  if (input.slidingWindow != null && input.slidingWindow > 0) {
    // See this function's doc comment above: the GPU side is always a
    // suffix ending at the model's last block, so swaGlobalLayersInSuffix
    // applies directly to it; the CPU side's global count is just the
    // model-wide total minus the GPU side's share. Uses the model's own
    // declared period when available, falling back to the Gemma-3-style
    // ~1-in-6 assumption otherwise -- see SWA_PATTERN_FALLBACK's doc comment.
    const period = input.slidingWindowPattern ?? SWA_PATTERN_FALLBACK;
    // The shared (KV-reusing) tail is itself a suffix of the whole model,
    // anchored at the same final block -- so splitting it across the GPU/CPU
    // boundary is the same min()-against-gpuKvLayers trick as gpuKvLayers
    // itself above: whichever of it lands within the GPU's own suffix stays
    // there, the rest falls to the CPU side.
    const sharedInSuffix = Math.min(input.kvLayerCount, Math.max(0, input.sharedKvLayers ?? 0));
    const gpuSharedInSuffix = Math.min(gpuKvLayers, sharedInSuffix);
    const cpuSharedInSuffix = sharedInSuffix - gpuSharedInSuffix;
    const totalGlobal = swaGlobalLayersInSuffix(input.kvLayerCount, period);
    const totalGlobalShared = swaGlobalLayersInSuffix(sharedInSuffix, period);
    const gpuGlobalAll = swaGlobalLayersInSuffix(gpuKvLayers, period);
    const gpuGlobalShared = swaGlobalLayersInSuffix(gpuSharedInSuffix, period);
    // Shared layers carry no independent KV cache at all (see
    // GgufInfo.shared_kv_layers) -- excluded from every count below rather
    // than priced as global OR local. When sharedKvLayers is 0/undefined
    // (the common case), sharedInSuffix/gpuSharedInSuffix/*Shared above are
    // all 0 and every line below reduces to exactly the pre-existing
    // formula.
    const gpuGlobal = Math.max(0, gpuGlobalAll - gpuGlobalShared);
    const cpuGlobal = Math.max(0, totalGlobal - totalGlobalShared - gpuGlobal);
    const gpuLocal = Math.max(0, gpuKvLayers - gpuSharedInSuffix - gpuGlobal);
    const cpuLocal = Math.max(0, cpuKvLayers - cpuSharedInSuffix - cpuGlobal);
    const perLayerBytes = kvBytesPerToken({ ...kvGeometry, nLayer: 1 }).bytes ?? 0;
    const localTokens = Math.min(input.ctxTokens, input.slidingWindow);
    const slots = Math.max(1, input.parallelSlots ?? 1);
    gpuKvMib = (perLayerBytes * (gpuGlobal * input.ctxTokens + gpuLocal * localTokens) * slots) / BYTES_PER_MIB;
    cpuKvMib = (perLayerBytes * (cpuGlobal * input.ctxTokens + cpuLocal * localTokens) * slots) / BYTES_PER_MIB;
  } else {
    gpuKvMib =
      estimateKvCacheMib({
        ...kvGeometry,
        nLayer: gpuKvLayers,
        tokens: input.ctxTokens,
        parallelSlots: input.parallelSlots,
      }) ?? 0;
    cpuKvMib =
      estimateKvCacheMib({
        ...kvGeometry,
        nLayer: cpuKvLayers,
        tokens: input.ctxTokens,
        parallelSlots: input.parallelSlots,
      }) ?? 0;
  }

  const confidence = dualPoolConfidence(input);

  if (input.unifiedPool) {
    // ngl is always pinned > 0 on a unified-memory machine by the caller's
    // own lock rule, so the overhead term is unconditional here -- gating it
    // on ngl>0 would make total need depend on ngl on a pool where it
    // physically can't (VRAM and RAM are the same bytes).
    const neededMib = gpuWeightsMib + cpuWeightsMib + gpuKvMib + cpuKvMib + VRAM_ESTIMATE_FIXED_OVERHEAD_MIB;
    const freeMib = input.ram.freeMib ?? input.vram.freeMib;
    const fit: PoolFit = {
      weightsMib: gpuWeightsMib + cpuWeightsMib,
      kvMib: gpuKvMib + cpuKvMib,
      neededMib,
      freeMib,
      fits: freeMib == null ? null : neededMib <= freeMib,
    };
    // Metal lets the GPU hold only part of the pool (shared/metalBudget.ts;
    // vram is that budget on a Mac). What sits on the CPU is outside it, so
    // only the GPU-resident weights + KV count against it. Where vram is the
    // whole pool (an iGPU with no such cap) this never binds: it is at most
    // the whole need checked above.
    let gpuBudget: PoolFit | undefined;
    let fits = fit.fits;
    if (input.vram.freeMib != null) {
      const gpuNeeded = gpuWeightsMib + gpuKvMib + VRAM_ESTIMATE_FIXED_OVERHEAD_MIB;
      gpuBudget = {
        weightsMib: gpuWeightsMib,
        kvMib: gpuKvMib,
        neededMib: gpuNeeded,
        freeMib: input.vram.freeMib,
        fits: gpuNeeded <= input.vram.freeMib,
      };
      fits = gpuBudget.fits === false || fit.fits === false ? false : fit.fits;
    }
    return { gpu: fit, cpu: fit, unifiedPool: true, fits, confidence, ...(gpuBudget ? { gpuBudget } : {}) };
  }

  // Split pool (discrete GPU). All comparisons use FREE, not total, mib --
  // matching estimateSafeNgl's own precedent, deliberately not the total-mib
  // convention maxAffordableContext/GoalQuestionnaire's affordabilityFor use.
  const gpuNeededMib = gpuWeightsMib + gpuKvMib + (ngl > 0 ? VRAM_ESTIMATE_FIXED_OVERHEAD_MIB : 0);
  const cpuNeededMib = cpuWeightsMib + cpuKvMib + RAM_ESTIMATE_FIXED_OVERHEAD_MIB;
  const gpu: PoolFit = {
    weightsMib: gpuWeightsMib,
    kvMib: gpuKvMib,
    neededMib: gpuNeededMib,
    freeMib: input.vram.freeMib,
    // Needing 0 bytes from a pool always fits, even without a live reading
    // for it -- otherwise every CPU-only worker (which never reports a VRAM
    // total/free at all, since it has no GPU) would be stuck at "unknown"
    // forever purely because ngl is pinned at 0, never reaching "ok".
    fits: gpuNeededMib === 0 ? true : input.vram.freeMib == null ? null : gpuNeededMib <= input.vram.freeMib,
  };
  const cpu: PoolFit = {
    weightsMib: cpuWeightsMib,
    kvMib: cpuKvMib,
    neededMib: cpuNeededMib,
    freeMib: input.ram.freeMib,
    fits: input.ram.freeMib == null ? null : cpuNeededMib <= input.ram.freeMib,
  };
  const fits = gpu.fits == null || cpu.fits == null ? null : gpu.fits && cpu.fits;
  return { gpu, cpu, unifiedPool: false, fits, confidence };
}
