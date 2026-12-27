// Does a configuration fit video memory and system RAM, and which placements to suggest when it does not.

import {
  BYTES_PER_MIB,
  estimateKvCacheMib,
  kvBytesPerToken,
  SWA_PATTERN_FALLBACK,
  swaGlobalLayersInSuffix,
} from "./kvCache.js";
import { maxAffordableContext } from "./maxContext.js";
import { estimateSafeNgl, VRAM_ESTIMATE_FIXED_OVERHEAD_MIB } from "./vramNeed.js";
import { placeWeightBytes, type TensorLayerBreakdown } from "./weightPlacement.js";

// --- Dual-pool (VRAM + RAM) fit check and auto-suggested placement ---------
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
      estimateKvCacheMib({ ...kvGeometry, nLayer: gpuKvLayers, tokens: input.ctxTokens, parallelSlots: input.parallelSlots }) ??
      0;
    cpuKvMib =
      estimateKvCacheMib({ ...kvGeometry, nLayer: cpuKvLayers, tokens: input.ctxTokens, parallelSlots: input.parallelSlots }) ??
      0;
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

// Matches MIN_PROBE_CTX (app/server/src/routes/measurements.ts) -- every
// suggestion below must also be a legal later probe candidate.
export const MIN_FEASIBLE_CTX = 256;

export type SuggestedConfigLabel =
  | "target_ctx_reduce_offload"
  | "max_offload_reduce_ctx"
  | "balanced"
  | "minimum_viable";

export interface SuggestedConfig {
  label: SuggestedConfigLabel;
  ngl: number;
  ctx: number;
}

export interface SuggestionResult {
  // cannot_run: confirmed nothing fits, ever. unknown: insufficient data
  // (missing live reading or KV geometry) -- distinct from cannot_run, never
  // conflated. ok: 1-3 configs, guaranteed non-empty (see the fallback
  // below).
  outcome: "cannot_run" | "unknown" | "ok";
  configs: SuggestedConfig[];
}

export interface SuggestInput {
  modelSizeBytes: number;
  totalModelLayers: number;
  kvLayerCount: number;
  currentNgl: number;
  currentCtx: number;
  trainedCtx?: number | null;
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
  unifiedPool: boolean;
  noGpu: boolean;
  // See DualPoolInput's matching fields -- threaded through to every internal
  // fitAt/estimateSafeNgl/maxAffordableContext call below.
  nCpuMoe?: number;
  tensorBreakdown?: TensorLayerBreakdown | null;
}

// Three deterministic auto-suggested placements for when the caller's
// current (ngl, ctx) doesn't fit: A keeps ctx and reduces offload, B
// maximizes offload and reduces ctx, C balances both. See the plan this
// implements (dreamy-drifting-zephyr) for the full derivation.
export function suggestPlacementConfigs(input: SuggestInput): SuggestionResult {
  const fitAt = (ngl: number, ctx: number): DualPoolFit =>
    computeDualPoolFit({
      modelSizeBytes: input.modelSizeBytes,
      totalModelLayers: input.totalModelLayers,
      kvLayerCount: input.kvLayerCount,
      ngl,
      ctxTokens: ctx,
      nHeadKv: input.nHeadKv,
      headDimK: input.headDimK,
      headDimV: input.headDimV,
      nEmbd: input.nEmbd,
      nHead: input.nHead,
      cacheTypeK: input.cacheTypeK,
      cacheTypeV: input.cacheTypeV,
      slidingWindow: input.slidingWindow,
      slidingWindowPattern: input.slidingWindowPattern,
      sharedKvLayers: input.sharedKvLayers,
      parallelSlots: input.parallelSlots,
      vram: input.vram,
      ram: input.ram,
      unifiedPool: input.unifiedPool,
      nCpuMoe: input.nCpuMoe,
      tensorBreakdown: input.tensorBreakdown,
    });

  // A missing reading is "we don't know", never "0 MiB free" -- guard BEFORE
  // estimateSafeNgl rather than coercing with `?? 0` inside the call, which
  // would silently force nglCeiling to 0 and cascade into a false
  // cannot_run instead of unknown.
  if (!input.noGpu && !input.unifiedPool && input.vram.freeMib == null) {
    return { outcome: "unknown", configs: [] };
  }
  // ram.freeMib is non-null whenever WorkerVramInfo exists at all -- null
  // here means no reading has arrived yet at all (e.g. an offline worker).
  if (!input.unifiedPool && input.ram.freeMib == null) {
    return { outcome: "unknown", configs: [] };
  }

  // Step 0: the hard ceiling -- max ngl whose WEIGHTS ALONE fit VRAM at
  // ctx=0. On a unified pool this isn't a meaningful VRAM-only question
  // (all weights draw from the one shared pool regardless of split), so the
  // ceiling is simply every layer, matching the caller's own lock rule that
  // always pins ngl there.
  const nglCeiling = input.noGpu
    ? 0
    : input.unifiedPool
      ? input.totalModelLayers
      : estimateSafeNgl(input.modelSizeBytes, input.totalModelLayers, input.vram.freeMib ?? 0, input.tensorBreakdown);

  const floorFit = fitAt(0, MIN_FEASIBLE_CTX).fits;
  if (floorFit === false) return { outcome: "cannot_run", configs: [] };
  if (floorFit === null) return { outcome: "unknown", configs: [] };

  const bytesPerLayer = input.modelSizeBytes / input.totalModelLayers;
  const trainedCtxOrInf = input.trainedCtx != null && input.trainedCtx > 0 ? input.trainedCtx : Infinity;
  const currentCtxOrInf = input.currentCtx > 0 ? input.currentCtx : Infinity;

  // Config A's own search primitive, reused verbatim for the guaranteed
  // fallback at the bottom (same loop, different fixed ctx).
  const searchDescending = (ctx: number, from: number): SuggestedConfig | null => {
    for (let ngl = Math.min(input.currentNgl, from); ngl >= 0; ngl--) {
      if (fitAt(ngl, ctx).fits === true) return { label: "target_ctx_reduce_offload", ngl, ctx };
    }
    return null;
  };

  // Config A -- target context, reduce offload.
  const A = searchDescending(input.currentCtx, nglCeiling);

  // Config B -- max layers on VRAM, reduce context.
  let B: SuggestedConfig | null = null;
  {
    const ngl = nglCeiling;
    let ctx: number;
    if (ngl === 0) {
      // Degenerate: not even one layer's weights fit VRAM at ctx=0, so
      // there's no meaningful GPU KV budget to invert -- this is simply
      // "everything on CPU", same starting point as the floor check.
      const bound = Math.min(trainedCtxOrInf, currentCtxOrInf);
      ctx = Number.isFinite(bound) ? Math.max(MIN_FEASIBLE_CTX, bound) : MIN_FEASIBLE_CTX;
    } else {
      const gpuWeightsMib =
        input.tensorBreakdown && input.kvLayerCount > 0
          ? placeWeightBytes(input.tensorBreakdown, input.kvLayerCount, ngl, input.nCpuMoe ?? 0).gpuBytes / BYTES_PER_MIB
          : (bytesPerLayer * ngl) / BYTES_PER_MIB;
      // activationsHeadroomFrac:0 -- vram.freeMib is ALREADY the reserved
      // budget; maxAffordableContext's own 10% headroom is calibrated
      // against every existing caller's use of TOTAL vram, and stacking it
      // on an already-free-mib figure would double-apply headroom silently.
      const vramCeil = maxAffordableContext({
        totalMib: input.vram.freeMib ?? 0,
        weightsMib: gpuWeightsMib,
        nLayer: Math.min(ngl, input.kvLayerCount),
        nHeadKv: input.nHeadKv,
        headDimK: input.headDimK,
        headDimV: input.headDimV,
        nEmbd: input.nEmbd,
        nHead: input.nHead,
        cacheTypeK: input.cacheTypeK,
        cacheTypeV: input.cacheTypeV,
        activationsHeadroomFrac: 0,
      });
      const upperBound = Math.min(trainedCtxOrInf, currentCtxOrInf);
      const capped = Number.isFinite(upperBound) ? Math.min(vramCeil.tokens, upperBound) : vramCeil.tokens;
      ctx = Math.max(MIN_FEASIBLE_CTX, capped);
    }
    // Halve ctx until BOTH pools fit -- vramCeil above only ever checked
    // VRAM; RAM for the (totalModelLayers-ngl) CPU-resident layers hasn't
    // been checked at all yet.
    while (fitAt(ngl, ctx).fits !== true && ctx > MIN_FEASIBLE_CTX) {
      ctx = Math.max(MIN_FEASIBLE_CTX, Math.floor(ctx / 2));
    }
    if (fitAt(ngl, ctx).fits === true) B = { label: "max_offload_reduce_ctx", ngl, ctx };
  }

  // Config C -- balanced: midpoint of A and B, then ratchet ctx down by
  // half, then ngl down by single layers, until it fits. Reuses only
  // primitives A/B already needed -- nothing new invented. A.ngl <= B.ngl
  // and B.ctx <= A.ctx always hold by construction, so the midpoint always
  // sits strictly between them on both axes.
  let C: SuggestedConfig | null = null;
  if (A && B) {
    let ngl = Math.round((A.ngl + B.ngl) / 2);
    let ctx = Math.round((A.ctx + B.ctx) / 2);
    while (fitAt(ngl, ctx).fits !== true && ctx > MIN_FEASIBLE_CTX) {
      ctx = Math.max(MIN_FEASIBLE_CTX, Math.floor(ctx / 2));
    }
    while (fitAt(ngl, ctx).fits !== true && ngl > 0) {
      ngl -= 1;
    }
    if (fitAt(ngl, ctx).fits === true) C = { label: "balanced", ngl, ctx };
  }

  const seen = new Set<string>();
  const configs: SuggestedConfig[] = [];
  for (const c of [A, B, C]) {
    if (!c) continue;
    const key = `${c.ngl}:${c.ctx}`;
    if (seen.has(key)) continue;
    seen.add(key);
    configs.push(c);
  }

  // Guaranteed non-empty: floorFit===true already PROVES (ngl=0,
  // ctx=MIN_FEASIBLE_CTX) fits, but A/B/C can each independently miss it (A
  // only tries ctx=currentCtx; B is pinned at ngl=nglCeiling, which can be
  // sized so tightly against VRAM that not even MIN_FEASIBLE_CTX of KV fits
  // there). Without this, outcome:"ok" could legitimately pair with an
  // empty configs list. Only ever engaged in this rare all-three-empty edge
  // case -- normal cases still show up to 3 cards, not 4.
  if (configs.length === 0) {
    const fallback = searchDescending(MIN_FEASIBLE_CTX, nglCeiling);
    if (fallback) configs.push({ ...fallback, label: "minimum_viable" });
  }

  return { outcome: "ok", configs };
}
