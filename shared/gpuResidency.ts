// Did the layers llama.cpp reports as offloaded really stay in video memory? Checks and estimates from what was
// measured.

import { BYTES_PER_MIB } from "./kvCache.js";
import { VRAM_ESTIMATE_FIXED_OVERHEAD_MIB } from "./vramNeed.js";

// Deliberately generous: the real diagnosed case (shared/vramEstimate.ts's top comment) was off by roughly
// 25x, so flagging anything under half the estimate still catches that
// failure mode while staying quiet on ordinary estimate error -- the flat
// per-layer average (./vramNeed.ts) is never exact, especially for a MoE model whose
// real per-layer footprint isn't uniform.
export const VRAM_DISCREPANCY_RATIO = 0.5;

// True when a claimed-successful offload's OBSERVED vram_peak_mib is
// implausibly low relative to what estimateVramNeededMib predicted for that
// many requested layers -- the signal that llama.cpp's own "offloaded X/Y"
// line was honest about intent but wrong about outcome (see
// shared/vramEstimate.ts's top comment). estimatedMib must already be a non-null estimate (callers skip
// this check entirely when estimateVramNeededMib returned null -- nothing
// to compare against).
//
// Every estimate passed here includes VRAM_ESTIMATE_FIXED_OVERHEAD_MIB: room
// to leave free, not memory the load must take. It is taken off first, or a
// small model fails with all its layers in place -- Qwen2.5-1.5B Q2_K with 10
// layers offloaded (Vulkan b13412) holds 329 MiB of weights on the GPU, under
// half of an estimate that is 163 MiB of weights and 512 MiB of room.
export function isVramDiscrepancy(estimatedMib: number, observedPeakMib: number): boolean {
  return observedPeakMib < (estimatedMib - VRAM_ESTIMATE_FIXED_OVERHEAD_MIB) * VRAM_DISCREPANCY_RATIO;
}

/**
 * Fraction of the best clean prompt-processing rate below which prefill is
 * considered to have fallen off a cliff.
 *
 * A SECOND, EARLIER boundary than the weights one, and a different mechanism:
 * the batch compute buffer moves to host memory before any weight does, and
 * prompt evaluation -- which is dominated by that buffer -- collapses when it
 * happens, while token generation (bandwidth-bound per token, not
 * buffer-bound) carries on improving for several more layers.
 *
 * Measured on the reference machine, one layer apart:
 *
 *   ngl 6   pp 69.2 t/s   TTFT  2583 ms   tg 12.23
 *   ngl 7   pp 17.7 t/s   TTFT 10056 ms   tg 12.28   <- 3.9x collapse
 *   ngl 10  pp 18.9 t/s   TTFT  9389 ms   tg 13.10   <- fastest tg, prefill still ruined
 *
 * pp never recovers (17-24 t/s all the way to full offload). For a 130-token
 * prompt with 80 generated that makes ngl 6 finish 1.5x sooner end to end than
 * the layer count with the best tok/s -- which is why this is reported rather
 * than folded into the pass/fail rule: which one is "best" depends on whether
 * the workload is prefill- or decode-heavy, and only the caller knows that.
 *
 * 0.5 discriminates a 3.9x step, so its exact value is not load-bearing;
 * anything from 0.3 to 0.8 identifies the same rung on this data.
 */
export const PREFILL_CLIFF_RATIO = 0.5;

/**
 * True when this rung's prompt-processing rate has collapsed relative to the
 * best rate seen at a genuinely-resident placement. `bestCleanPpTps` must come
 * from rungs the host-backed check left alone -- comparing against a rung that
 * was already over the cliff would hide it.
 */
export function isPrefillCliff(ppTps: number | null, bestCleanPpTps: number | null): boolean {
  if (ppTps == null || bestCleanPpTps == null || bestCleanPpTps <= 0) return false;
  return ppTps < bestCleanPpTps * PREFILL_CLIFF_RATIO;
}

export interface ResidentGpuLayersInput {
  modelSizeBytes: number;
  totalModelLayers: number;
  claimedNgl: number;
  // Peak VRAM reading sampled while this run's process was live -- the same
  // figure isVramDiscrepancy already judged implausibly low.
  observedPeakMib: number;
  // Whole-adapter VRAM already in use before the process spawned
  // (gpu_memory_total minus vram_free_before), so only the run-attributable
  // growth above that baseline counts toward residency. Null when either
  // component wasn't readable -- an un-attributable peak can't be turned
  // into a number here without counting other processes' allocations as
  // model layers, so callers get null back instead of a guess.
  baselineUsedMib: number | null;
}

// Inverse problem of ./vramNeed.ts's estimateVramNeededMib: instead of predicting how
// much VRAM a claimed offload needs, derive how many of the claimed layers
// were ACTUALLY resident from the telemetry the sampler did see --
//
//   resident ~= floor((vram_peak - baseline_used) / per-layer file share)
//
// clamped to [0, claimedNgl]. Only ever meaningful once isVramDiscrepancy has
// fired (when it hasn't, llama.cpp's own claim stands and callers leave this
// unset rather than displaying a noisy near-claim figure as if it were a
// measurement). Deliberately coarse for exactly the same reasons as
// estimateVramNeededMib -- flat per-layer average, KV-cache/compute-buffer
// bytes not separable from weights, other processes allocating mid-run
// inflate the delta -- an order-of-magnitude display figure ("~0/33 actually
// resident" next to a claimed 33/33), never a precise count. Null whenever
// any input needed to attribute the peak is missing.
export function estimateResidentGpuLayers(input: ResidentGpuLayersInput): number | null {
  if (input.modelSizeBytes <= 0 || input.totalModelLayers <= 0 || input.claimedNgl <= 0) return null;
  if (!Number.isFinite(input.observedPeakMib) || input.baselineUsedMib == null) return null;
  const bytesPerLayer = input.modelSizeBytes / input.totalModelLayers;
  const runDeltaMib = Math.max(0, input.observedPeakMib - input.baselineUsedMib);
  const layers = Math.floor((runDeltaMib * BYTES_PER_MIB) / bytesPerLayer);
  return Math.max(0, Math.min(input.claimedNgl, layers));
}

// Preferred sibling of estimateResidentGpuLayers above, used whenever
// app/worker/src/bench.ts's parseModelBufferSizes actually found llama.cpp's own
// per-backend "model buffer size" lines for this item (see that function's
// doc comment). Strictly better than the vram-sample-based estimate: instead
// of a flat file-size-per-layer average compared against an OS-level VRAM
// sample (vulnerable to other processes, driver-counter timing, and the
// unverified nvidia-smi pid-matching in app/worker/src/vram.ts), this divides
// llama.cpp's own reported GPU-vs-CPU buffer split proportionally across ALL
// the model's layers, then caps at the claim -- ground truth about which
// backend the allocator actually used, straight from the process that made the decision. Still an estimate
// (individual layers aren't equally sized, and a MoE model's real per-layer
// footprint varies with how many experts loaded -- same caveat
// estimateVramNeededMib documents), just a better-informed one. Null when
// there's nothing to divide (no claim, or llama.cpp reported zero bytes on
// every backend, which parseModelBufferSizes already turns into null rather
// than a real ModelBufferSizes for the caller to reach here with).
//
// The share is taken of totalModelLayers, not claimedNgl: the CPU bytes hold
// the layers -ngl deliberately left on the CPU as well as any that fell back,
// so on a 10/31 partial offload a 1:2 GPU:CPU split means ~10 layers resident,
// not ~3. The input embeddings always sit in a CPU buffer, so a full offload
// can read one layer short.
export function estimateResidentGpuLayersFromBufferSizes(
  claimedNgl: number,
  totalModelLayers: number,
  gpuMib: number,
  cpuMib: number
): number | null {
  const totalMib = gpuMib + cpuMib;
  if (claimedNgl <= 0 || totalModelLayers <= 0 || totalMib <= 0) return null;
  const layers = Math.round((totalModelLayers * gpuMib) / totalMib);
  return Math.max(0, Math.min(claimedNgl, layers));
}
