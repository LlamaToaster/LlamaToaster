// What a context test load is expected to need, and how its readings are worded in the log.

import type { SpillAnchor } from "../../../../../shared/gpuSpill.js";
import type { TestProbeJobPayload } from "../../../../../shared/types.js";
import { computeDualPoolFit } from "../../../../../shared/vramEstimate.js";
import { collapseTensorLoadSpam } from "../../bench.js";
import { filterDiagnosticOutput } from "../../benchOutput.js";
import { type ProbeAttemptOutcome, signedMib } from "../../runtimeBench.js";

// Logged right before each probe load so the run log shows a predicted
// figure next to the real outcome the next line reports -- surfaces exactly
// what shared/vramEstimate.ts's accurate tensor-based path (or its flat
// fallback, for a model not yet carrying a tensor_layer_bytes breakdown)
// predicts for THIS model/ngl/context/KV-type combination, before llama.cpp
// ever loads it. Reuses computeDualPoolFit verbatim rather than a new
// formula, and returns its PoolFit.neededMib figures as-is (weights + KV +
// the fixed per-pool overhead) so this "needed" number is the SAME one
// computeDualPoolFit's own fits check used -- a caller comparing "needed" to
// "free" must see the identical figure the pass/fail verdict was computed
// from, not a trimmed-down one. Earlier this summed only weightsMib+kvMib,
// which silently dropped VRAM/RAM_ESTIMATE_FIXED_OVERHEAD_MIB and made a
// fully-offloaded rung's RAM figure a literal 0 MiB -- misleading, since the
// host process never actually uses zero RAM regardless of placement (freeMib
// is still irrelevant to a "how much is needed" log line, so vram/ram
// readings are passed as unknown and unifiedPool is a light guess from the
// backend alone -- neither affects the needed-bytes math, only the `fits`
// verdict this caller ignores). Returns null when the model's own header
// metadata can't support even the flat fallback (n_layer or KV head geometry
// unresolved) -- the caller then logs the candidate context with no estimate
// rather than a fabricated one.
export function estimateProbeMemoryNeed(
  payload: TestProbeJobPayload,
  candidateCtx: number,
  ngl: number
): { vramMib: number; ramMib: number } | null {
  const meta = payload.model.metadata;
  const nLayer = meta.n_layer;
  if (nLayer == null || nLayer <= 0 || meta.n_head_kv == null) return null;
  const fit = computeDualPoolFit({
    modelSizeBytes: payload.model.size_bytes,
    totalModelLayers: nLayer + 1,
    kvLayerCount: nLayer,
    ngl,
    ctxTokens: candidateCtx,
    nHeadKv: meta.n_head_kv,
    headDimK: meta.head_dim_k,
    headDimV: meta.head_dim_v,
    nEmbd: meta.n_embd,
    nHead: meta.n_head,
    cacheTypeK: payload.kvPair[0],
    cacheTypeV: payload.kvPair[1],
    slidingWindow: meta.sliding_window,
    slidingWindowPattern: meta.sliding_window_pattern,
    sharedKvLayers: meta.shared_kv_layers,
    parallelSlots: payload.placement.slots,
    vram: { freeMib: null, totalMib: payload.gpu_total_mib ?? null },
    ram: { freeMib: null, totalMib: null },
    unifiedPool: payload.llama_cpp_backend === "metal",
    nCpuMoe: payload.placement.nCpuMoe,
    tensorBreakdown: meta.tensor_layer_bytes ?? null,
  });
  return {
    vramMib: Math.round(fit.gpu.neededMib),
    ramMib: Math.round(fit.cpu.neededMib),
  };
}

// The log line's own wording, unchanged -- kept as a thin formatter over the
// numbers above so the persisted probe_attempts row and the log a reader
// compares it against can never be computed two different ways.
export function describeEstimatedMemoryNeed(estimate: { vramMib: number; ramMib: number } | null): string | null {
  if (!estimate) return null;
  return `estimated need: ${estimate.vramMib}MiB VRAM, ${estimate.ramMib}MiB RAM`;
}

// One rung's measured memory, in the order a reader needs it: what this process
// held in VRAM and as system-RAM-backed GPU memory, the whole adapter --
// labelled, because it includes the desktop and every other process on the
// card -- and llama.cpp's own GPU buffers against what VRAM held once loaded,
// signed, so a clean load's reading below zero stays visible for calibration.
// A missing reading prints "?" rather than disappearing.
export function describeProbePeak(attempt: ProbeAttemptOutcome): string {
  const fmt = (v: number | null | undefined) => (v != null ? `${Math.round(v)}MiB` : "?");
  const buffers = attempt.gpuBuffersMib;
  const inRam = attempt.gpuInSystemRamMib;
  const spill =
    attempt.spillMethod === "anchor"
      ? `; llama.cpp put ${fmt(buffers)} on the GPU; anchor load, what every other load is measured against`
      : attempt.spillMethod === "growth" && inRam != null
        ? `; llama.cpp put ${fmt(buffers)} on the GPU; since the anchor, shared ${signedMib(attempt.spillSharedGrowthMib)}, ` +
          `claim not in VRAM ${signedMib(attempt.spillUnlandedGrowthMib)} -> spill ${signedMib(inRam)} against a tolerance of ` +
          `${fmt(attempt.gpuSpillJitterMib ?? 0)} (ready ${signedMib(attempt.spillReadyMib)} / ${fmt(attempt.spillReadyJitterMib)}, ` +
          `work ${signedMib(attempt.spillWorkMib)} / ${fmt(attempt.spillWorkJitterMib)})`
        : buffers != null && inRam != null
          ? `; llama.cpp put ${fmt(buffers)} on the GPU, VRAM held ${fmt(buffers - inRam)} ` +
            `(${inRam >= 0 ? "+" : ""}${Math.round(inRam)}MiB not in VRAM, readings moved ${fmt(attempt.gpuSpillJitterMib ?? 0)})`
          : "; spill not measured";
  const free = attempt.listDevicesFreeMib;
  const claim =
    buffers != null && free != null
      ? `; claim ${fmt(buffers)} ${buffers < free ? "fits" : "does not fit"} the ${fmt(free)} --list-devices reports free`
      : "";
  return (
    `peak: ${fmt(attempt.vramProcessPeakMib)} in VRAM + ${fmt(attempt.vramSharedPeakMib)} system-RAM-backed, ` +
    `this process; ${fmt(attempt.vramPeakMib)} across the whole adapter${spill}${claim}`
  );
}

// The anchor as it stands after one of its loads: the baseline every later
// load's growth is taken from, then how far its second load differed.
export function describeSpillAnchor(anchor: SpillAnchor | null, role: "first" | "control"): string {
  if (!anchor) {
    return "spill anchor could not be measured (no GPU buffer report or no per-process readings) -- every later load's spill is unmeasured";
  }
  const phase = (name: string, p: SpillAnchor["ready"]) =>
    p == null
      ? `${name} not measured`
      : `${name} dedicated ${Math.round(p.dedicatedMib)}MiB, shared ${p.sharedMib != null ? `${Math.round(p.sharedMib)}MiB` : "not measured"}, ` +
        `readings moved ${Math.round(p.movementMib)}MiB` +
        (role === "control" ? `, second load differed by ${Math.round(p.noiseMib)}MiB` : "");
  return (
    `spill anchor ${role === "first" ? "measured" : "controlled"} -- claim ${Math.round(anchor.claimMib)}MiB; ` +
    `${phase("ready", anchor.ready)}; ${phase("work", anchor.work)}`
  );
}

// Appends an explanation to a rung whose spill could NOT be measured but whose
// observed VRAM came in far below the estimate -- runtimeBench.ts's
// probeSucceeded infers a fallback there, and only warns. A measured spill
// already carries its own reason, in MiB, and is left alone.
// vramDiscrepancyPolicy's fail/retry_once_then_fail escalation is still
// deliberately NOT applied here, unlike the sweep path's hardFallback check in
// finalizeSweepItemResult -- a retry re-measures the same deterministic
// placement, and an inference alone never fails a rung.
export function describeProbeVramDiscrepancy(
  rung: { ctx: number; ngl: number },
  estimatedVramMib: number | null,
  initialAttempt: ProbeAttemptOutcome
): ProbeAttemptOutcome {
  if (!initialAttempt.vramDiscrepancy || initialAttempt.gpuInSystemRamMib != null) return initialAttempt;
  const observed = initialAttempt.vramProcessPeakMib ?? initialAttempt.vramPeakMib;
  const note =
    `candidate ${rung.ctx}/${rung.ngl} looks like a silent VRAM fallback: claimed ${rung.ngl} layers on GPU ` +
    `(~${estimatedVramMib ?? "?"}MiB expected) but observed VRAM peaked at only ` +
    `${observed != null ? Math.round(observed) : "?"}MiB -- likely silently running from system RAM ` +
    `instead of erroring, not actual GPU offload`;
  return { ...initialAttempt, error: [initialAttempt.error, note].filter(Boolean).join(" -- ") };
}

const PROBE_STDERR_TAIL_CHARS = 2000;

// A short, best-effort look at what actually killed a probe candidate that
// classifyFailure could NOT tag as OOM -- otherwise the worker log is left
// with only the bare "exited before it became ready", with no way to tell
// "a genuine startup bug" from "an OOM phrasing this regex doesn't know"
// without reproducing the load by hand. The TAIL (not head) is kept: the
// actual crash reason is almost always the last thing printed, past however
// much ordinary tensor-load spam preceded it.
export function probeStderrTail(stderr: string): string {
  const collapsed = filterDiagnosticOutput(collapseTensorLoadSpam(stderr)).trim();
  if (!collapsed) return "";
  return collapsed.length > PROBE_STDERR_TAIL_CHARS
    ? `...[${collapsed.length - PROBE_STDERR_TAIL_CHARS} earlier chars elided] ${collapsed.slice(-PROBE_STDERR_TAIL_CHARS)}`
    : collapsed;
}
