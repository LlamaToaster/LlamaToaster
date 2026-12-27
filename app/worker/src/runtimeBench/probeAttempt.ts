// One load of a context test: what was measured, whether it passed, and how it is reported.

import type { ProbeAttemptReport } from "../../../../shared/types.js";
import { isVramDiscrepancy } from "../../../../shared/vramEstimate.js";
import {
  type GpuBufferReport,
  type GpuSpillVerdict,
  type GrowthSpillVerdict,
  measureGpuSpill,
  type SpillAnchor,
  UNMEASURED_GPU_SPILL,
} from "../../../../shared/gpuSpill.js";

// --- N2: the probe ----------------------------------------------------------

export interface ProbeAttemptOutcome {
  candidateCtx: number;
  ok: boolean;
  oom: boolean;
  spill: boolean;
  /** MemorySampler's vram_peak_mib -- WHOLE-ADAPTER despite the name (every
   * process on the GPU combined). vramProcessPeakMib below is the
   * llama.cpp-only figure. */
  vramPeakMib: number | null;
  /** The probe's own RSS peak (MemorySampler.stop()'s ram_peak_mib) -- the
   * real measured, per-process RAM usage, alongside vramPeakMib. Pairs with
   * ramTotalPeakMib below the same way vramProcessPeakMib pairs with
   * vramPeakMib. */
  ramPeakMib?: number | null;
  /** MemorySampler's vram_process_peak_mib -- this load's own (llama.cpp-
   * only) peak VRAM usage, as distinct from vramPeakMib's whole-adapter
   * reading above. Undefined/null wherever the backend/platform never
   * attributed a reading to this pid during the whole load (not a measured
   * 0) -- more likely here than for vramPeakMib, since per-process
   * attribution can lag a fresh spawn or never catch up on a short load. */
  vramProcessPeakMib?: number | null;
  /** MemorySampler's ram_total_peak_mib -- whole-system RAM in use (every
   * process combined), the RAM-side counterpart to vramPeakMib's
   * whole-adapter reading. */
  ramTotalPeakMib?: number | null;
  /** The probe's own peak system-RAM-backed GPU allocation (MemorySampler's
   * vram_process_shared_peak_mib -- vram.ts's GpuMemoryReading.processShared:
   * Windows WDDM "Shared Usage" or Linux amdgpu GTT). The DIRECT measured
   * answer to "how much silently spilled into system RAM instead of erroring"
   * -- vramDiscrepancy above only ever INFERS that from a needed-vs-peak gap.
   * Null wherever no such counter/file exists at all (not a measured 0). */
  vramSharedPeakMib?: number | null;
  /** MemorySampler's vram_total_shared_peak_mib -- WHOLE-ADAPTER
   * system-RAM-backed GPU memory (every process combined), the total beside
   * vramSharedPeakMib's llama-only figure. Null where no such counter exists. */
  vramSharedTotalPeakMib?: number | null;
  /** MemorySampler's vram_process_claimed_peak_mib -- llama-server's own
   * dedicated + shared GPU memory, summed within one reading and peaked:
   * everything it claimed on the device, however the driver split it between
   * VRAM and system RAM. Null when no per-process dedicated reading was taken. */
  vramClaimedPeakMib?: number | null;
  genTps: number | null;
  /**
   * Whether this load produced any tokens at all -- the rung's liveness
   * proof, deliberately SEPARATE from genTps. A rate is a measurement and can
   * legitimately be unavailable (no decode timing reported, a reading that
   * failed its cross-check); "it generated" is a fact about whether the
   * placement works, and the ladder's fitsFree reasoning depends on it. They
   * were the same field until v7, which meant any future tightening of what
   * counts as a usable RATE would silently start classifying working rungs
   * as failed loads. Undefined on an outcome that never ran a request.
   */
  generated?: boolean;
  /** Fraction of the adapter total still free at this candidate. */
  headroomFrac?: number | null;
  /** The placement this rung loaded at -- the ladder moves ngl too. */
  ngl?: number | null;
  /** computeDualPoolFit's prediction for this rung, and the real free pools. */
  vramNeededMib?: number | null;
  vramFreeMib?: number | null;
  ramNeededMib?: number | null;
  ramFreeMib?: number | null;
  error?: string;
  /** Set when this attempt failed in a way no other (ctx, ngl) rung can fix
   * -- currently just a LlamaServerOutputError (the model's own output
   * rejected by llama-server independent of placement, see runtimeBench.ts).
   * Tells the ladder loop to stop searching immediately instead of re-
   * discovering the identical failure at every remaining rung. */
  fatal?: boolean;
  /** A short, worker-log-only tail of this attempt's captured process output
   * -- populated only when the failure was NOT classified as OOM, so a
   * genuine startup bug is debuggable from the worker log instead of a bare
   * "exited before it became ready". Never sent to the server: the report's
   * own `error` already carries the short message. */
  stderrTail?: string;
  /** N2 batch dedup -- set when this "attempt" was never actually loaded,
   * but reused verbatim from an earlier sibling run's own measurement of
   * this exact (candidateCtx, ngl) point (see app/worker/src/jobs/probe.ts's
   * findDedupMatch). Names the sibling run it came from. */
  reusedFromRunId?: string | null;
  /** True when this rung's GPU memory was not all in VRAM: MEASURED when
   * probeSucceeded could hold llama.cpp's buffer report against a per-process
   * dedicated reading (gpuInSystemRamMib is set, and the rung failed), else
   * INFERRED from an observed VRAM peak far below computeDualPoolFit's
   * prediction, which only ever warns. app/worker/src/jobs/probe.ts's
   * describeProbeVramDiscrepancy explains the inferred case.
   * vramDiscrepancyPolicy's retry/fail escalation never applies here -- that is
   * the sweep path's. */
  vramDiscrepancy?: boolean;
  /** The measured spill (shared/gpuSpill.ts): every buffer llama.cpp reported
   * putting on the GPU, how much of it this process's dedicated VRAM did not
   * hold once loaded (negative when VRAM holds more -- the normal clean
   * reading), and how far those dedicated readings moved. All null when the
   * spill could not be measured. */
  gpuBuffersMib?: number | null;
  gpuInSystemRamMib?: number | null;
  gpuSpillJitterMib?: number | null;
  /** What `llama-server --list-devices` reported free on the probe's devices,
   * read once before the ladder's first load (binary-probe.ts's
   * readListDevicesFreeMib). gpuBuffersMib below it is the probe's second
   * target. */
  listDevicesFreeMib?: number | null;
  /** "full" -- loaded, prompted, generated, spill judged. "claim_stop" -- stopped
   * once ready because the claim did not fit free VRAM: no generation, no spill
   * verdict. "claim_only" -- stopped once ready because the claim fit and the
   * load could only ever answer that target (probeLadder.ts nextClaimOnly): no
   * generation, no spill verdict. "error" -- failed for a reason that is not memory (readiness
   * timeout, a crash without an out-of-memory signature, a rejected request),
   * so it decides nothing about the claim. */
  loadKind?: "full" | "claim_stop" | "claim_only" | "error";
  /** Target 2's verdict for this load, judged per device where llama.cpp's
   * buffer report and --list-devices both name the devices
   * (claimFitsFreeByDevice), on the totals otherwise. Undefined from a load
   * that never reported buffers. */
  claimFitsFree?: boolean | null;
  /** Spill per phase (shared/gpuSpill.ts measureGrowthSpill): each phase's
   * min(s, d) against the anchor, with its tolerance. Null where the phase had
   * no reading. */
  spillReadyMib?: number | null;
  spillReadyJitterMib?: number | null;
  spillWorkMib?: number | null;
  spillWorkJitterMib?: number | null;
  /** See ProbeAttemptReport.spill_method and its siblings. */
  spillMethod?: "anchor" | "growth" | null;
  spillSharedGrowthMib?: number | null;
  spillUnlandedGrowthMib?: number | null;
  /** llama.cpp's *_Host buffers and CPU_Mapped model buffers for this load. */
  gpuHostPinnedMib?: number | null;
  gpuCpuMappedMib?: number | null;
  /** The anchor as it stands after an anchor load (built from the first, noise
   * folded in by the second). Worker-only: the ladder loop carries it to every
   * later load; never reported. Undefined on every other load. */
  spillAnchor?: SpillAnchor | null;
  /** The ladder's bounds, repeated on every row -- see ProbeAttemptReport. */
  ladderNglMax?: number | null;
  ladderMaxCtx?: number | null;
  /** Which spill failed this rung: its LAYERS (more in system RAM than the
   * context's whole KV cache and compute buffer, so no smaller context fixes
   * it) or its context's buffers. Null on a pass and on every other kind of
   * failure. */
  hostBackedFailCause?: "layers" | "cache" | null;
  /** Prompt-processing rate for this rung, from llama-server's own
   * timings.prompt_n / prompt_ms. Reported per rung because prefill has its
   * OWN placement cliff, several layers below the weights one -- see
   * PREFILL_CLIFF_RATIO. */
  ppTps?: number | null;
  /** Time to first streamed token, measured client-side from request send.
   * The user-visible face of the prefill cliff: it jumped 2.6s -> 10.1s across
   * a single layer on the reference machine. */
  ttftMs?: number | null;
  /** Set when ppTps collapsed against the best clean rung in this run
   * (isPrefillCliff). Never flips `ok`: the placement works, it is just a bad
   * trade for a prompt-heavy workload. */
  prefillCliff?: boolean;
  /** How many of `ngl`'s claimed layers actually landed in a GPU buffer,
   * per benchOutput.ts's computeResidentLayers -- the same claimed-vs-
   * landed check the sweep path already surfaces as ResultRow's
   * gpu_layers_resident_est, now available for a probe rung too. EXACT when
   * this build printed its per-layer "assigned to device" lines under -v,
   * a byte-ratio estimate from the post-allocation buffer-size report
   * otherwise (see gpuLayersResidentExact), null when neither was available
   * (ngl<=0, an older build, or the load failed before tensor loading
   * finished). */
  gpuLayersResidentEst?: number | null;
  /** True when gpuLayersResidentEst came from llama.cpp's own per-layer
   * "assigned to device" lines (an exact count), false when it's the
   * coarser buffer-byte-ratio estimate. Meaningless when
   * gpuLayersResidentEst is null. */
  gpuLayersResidentExact?: boolean;
}

// The ladder that used to live here -- one context axis, x0.75 on failure and
// x1.33 on a roomy success, three loads max -- has been replaced by
// shared/probeLadder.ts, which searches placement as well as context and is
// shared with the client so the two cannot disagree about what a legal
// context is. Only the per-rung success rule stayed with the worker, because it
// is about one load's verdict rather than about the search.

// A probe's own success rule, kept next to the ladder that consumes it: no
// OOM, no spill past the adapter total, some generation, and nothing llama.cpp
// put on the GPU being served from system RAM instead.
//
// That last rule is the one a silently oversubscribed placement meets. On a
// driver that backs an overcommitted allocation with system RAM instead of
// erroring (Windows WDDM on any vendor, amdgpu GTT) none of the other three can
// fire: nothing OOMs, dedicated VRAM never passes the adapter total because the
// overflow lands in shared memory, and the load still generates. Observed live:
// max_gpu on a 10GiB RTX 3080 "verified" every layer of a model several GiB
// larger than the card. It is measured by holding llama.cpp's own buffer report
// against this process's dedicated VRAM -- no reference load, no estimate, no
// tuned limit; see shared/gpuSpill.ts.
//
// Where that cannot be measured (no per-process VRAM reading, as on Metal, or a
// build that printed no buffer sizes) the older needed-vs-observed inference
// still runs, and only ever warns: it cannot tell a real fallback from an
// estimate that was merely pessimistic, and failing on it is what 926ab8c
// backed out.
/** "+145MiB", "-3MiB", or "not measured" -- a growth reading, sign always shown. */
export function signedMib(v: number | null | undefined): string {
  if (v == null) return "not measured";
  const r = Math.round(v);
  return `${r >= 0 ? "+" : ""}${r}MiB`;
}

export function probeSucceeded(input: {
  oom: boolean;
  // WHOLE-ADAPTER VRAM peak, every process combined -- read only by the
  // adapter-total rule below, which is a statement about the device.
  vramPeakMib: number | null;
  gpuTotalMib: number | null;
  /**
   * Whether the load produced any tokens. This, not genTps, is what the
   * "generated nothing" rule below asks: a rung that generated tokens worked,
   * even if no usable RATE could be computed for it (an older build reporting
   * no decode timing, or a reading that failed its cross-check). Conflating
   * the two is how a tightened rate check could start failing working rungs.
   */
  generated: boolean;
  /** Telemetry only -- no rule below reads it. */
  genTps: number | null;
  // The rung's requested layer count and computeDualPoolFit's predicted GPU
  // need for it: the inference's inputs, consulted only when the spill could
  // not be measured. ngl<=0 or a missing estimate never infers anything.
  ngl: number;
  estimatedVramMib: number | null;
  // This process's own dedicated VRAM peak over the whole load, for that same
  // inference. Null when the platform never attributed a reading to this pid.
  vramProcessPeakMib?: number | null;
  // The measured rule's two sides: llama.cpp's report of what it put on the
  // GPU (bench.ts's parseGpuBufferReport), and this process's dedicated VRAM
  // once the model had loaded, with how far those readings moved
  // (MemorySampler's vram_process_loaded_*).
  gpuBuffers?: GpuBufferReport | null;
  loadedDedicatedMib?: number | null;
  loadedDedicatedJitterMib?: number | null;
  // This rung already runs at the smallest context the probe ever tries, so no
  // smaller context can fix a spill (see GpuSpillInput.atSmallestContext).
  atSmallestContext?: boolean;
  // A spill verdict measured elsewhere (the context test's per-phase trace).
  // When present it replaces the loaded-peak measurement below.
  gpuSpillOverride?: GpuSpillVerdict;
}): {
  ok: boolean;
  spill: boolean;
  vramDiscrepancy: boolean;
  gpuSpill: GpuSpillVerdict;
  /** Which spill failed the rung, if one did -- see ProbeAttemptOutcome.hostBackedFailCause. */
  failCause: "layers" | "cache" | null;
  reason: string | null;
} {
  if (input.oom) {
    return {
      ok: false,
      spill: false,
      vramDiscrepancy: false,
      gpuSpill: UNMEASURED_GPU_SPILL,
      failCause: null,
      reason: "out of memory at this context",
    };
  }
  // Still the whole-adapter reading, and deliberately so: "spilled past the
  // adapter's VRAM total" is a statement about the DEVICE, not about this
  // process's share of it. It never fires under Windows WDDM, whose whole
  // behaviour is to back oversubscription with shared memory rather than push
  // dedicated past the adapter total -- which is why the measured rule exists.
  const spill =
    input.vramPeakMib != null && input.gpuTotalMib != null && input.vramPeakMib > input.gpuTotalMib;
  if (spill) {
    return {
      ok: false,
      spill: true,
      vramDiscrepancy: false,
      gpuSpill: UNMEASURED_GPU_SPILL,
      failCause: null,
      reason: "the allocation spilled past this adapter's VRAM total",
    };
  }
  const gpuSpill = input.gpuSpillOverride ?? measureGpuSpill({
    buffers: input.gpuBuffers ?? null,
    dedicatedMib: input.loadedDedicatedMib ?? null,
    dedicatedJitterMib: input.loadedDedicatedJitterMib ?? null,
    atSmallestContext: input.atSmallestContext,
  });
  // A measurement decides whenever one exists; the inference is strictly worse
  // evidence of the same fact. Per-process where available -- the whole-adapter
  // reading credits the rung with every other process's VRAM.
  const observedMib = input.vramProcessPeakMib ?? input.vramPeakMib;
  const vramDiscrepancy = gpuSpill.measured
    ? gpuSpill.spilled
    : input.ngl > 0 &&
      input.estimatedVramMib != null &&
      observedMib != null &&
      isVramDiscrepancy(input.estimatedVramMib, observedMib);
  // "Generated nothing" is still a failure -- that is not a slow
  // configuration, it is one that did not work. Any token at all passes.
  if (!input.generated) {
    return {
      ok: false,
      spill: false,
      vramDiscrepancy,
      gpuSpill,
      failCause: null,
      reason: "the model loaded but generated nothing",
    };
  }
  if (gpuSpill.spilled && gpuSpill.inSystemRamMib != null && input.gpuBuffers) {
    // Judged as growth over the anchor, what a smaller context can take back is
    // what this context ADDS in KV cache and compute buffer over the anchor's.
    const growth = (gpuSpill as Partial<GrowthSpillVerdict>).unlandedGrowthMib != null ? (gpuSpill as GrowthSpillVerdict) : null;
    const contextBuffersMib = growth?.contextGrowthMib ?? input.gpuBuffers.contextMib;
    const contextMib = Math.round(contextBuffersMib);
    const beyondContext = gpuSpill.inSystemRamMib - (gpuSpill.jitterMib ?? 0) > contextBuffersMib;
    const contextWords = growth ? "what this context adds in KV cache and compute buffer over the anchor" : "this context's entire KV cache and compute buffer";
    const consequence =
      gpuSpill.cause === "cache"
        ? `no more than ${contextWords} (${contextMib}MiB), so a smaller context can bring it back into VRAM`
        : beyondContext
          ? `more than ${contextWords} (${contextMib}MiB), so the model's layers are in system RAM and no smaller ` +
            `context fixes it`
          : `and this is already the smallest context the probe tries, so only fewer layers can bring it back into VRAM`;
    return {
      ok: false,
      spill: false,
      vramDiscrepancy,
      gpuSpill,
      failCause: gpuSpill.cause,
      reason: growth
        ? `${Math.round(gpuSpill.inSystemRamMib)}MiB more of llama.cpp's GPU memory is in system RAM than at the ` +
          `anchor load (shared ${signedMib(growth.sharedGrowthMib)}, claim not in VRAM ` +
          `${signedMib(growth.unlandedGrowthMib)}, tolerance ${Math.round(gpuSpill.jitterMib ?? 0)}MiB) -- ${consequence}`
        : `${Math.round(gpuSpill.inSystemRamMib)}MiB of the ${Math.round(input.gpuBuffers.deviceMib)}MiB llama.cpp ` +
          `put on the GPU is being served from system RAM, not VRAM -- ${consequence}`,
    };
  }
  return { ok: true, spill: false, vramDiscrepancy, gpuSpill, failCause: null, reason: null };
}

/**
 * Did this rung fail BECAUSE its layers were in system RAM, as opposed to its
 * context's buffers, or not fitting at all?
 *
 * The ladder needs the distinction (LadderAttempt.hostBacked): a smaller
 * context cannot rescue a placement whose weights are in system RAM, so a
 * context phase stops walking on the first one -- while a context-sized spill
 * is exactly what a smaller context fixes. Read from the cause probeSucceeded
 * recorded, which a rung reused from a batch sibling carries too.
 */
export function failedForHostBackedLayers(attempt: Pick<ProbeAttemptOutcome, "ok" | "hostBackedFailCause">): boolean {
  return !attempt.ok && attempt.hostBackedFailCause === "layers";
}

/**
 * The batch sibling's reading a probe may reuse for its next load of a point:
 * the n-th load reuses a sibling's n-th load of that point, never the same
 * reading twice -- a control is only a control if it is a second real load.
 * `loadsHere` is how many times this probe has already loaded the point.
 * `needsSpill`: this load has to judge target 1, so a sibling's claim_only load
 * -- stopped before any spill verdict -- cannot stand in for it.
 */
export function pickDedupPoint<P extends { candidate_ctx: number; ngl: number | null; load_kind?: string | null }>(
  points: readonly P[],
  ctx: number,
  ngl: number,
  loadsHere: number,
  needsSpill = true
): P | undefined {
  return points.filter(
    (p) => p.candidate_ctx === ctx && p.ngl === ngl && !(needsSpill && p.load_kind === "claim_only")
  )[loadsHere];
}

// The outcome -> wire shape for one probe rung, used by BOTH the live per-rung
// tick and the final result post. Lives here rather than in index.ts purely so
// it can be unit-tested: a field that exists on the outcome but is missing
// from this mapping is computed, logged, and then silently thrown away, which
// is exactly how pp/ttft/slope reached production as a column of em-dashes.
export function toProbeAttemptReport(attempt: ProbeAttemptOutcome): ProbeAttemptReport {
  return {
    candidate_ctx: attempt.candidateCtx,
    ok: attempt.ok,
    oom: attempt.oom,
    spill: attempt.spill,
    ngl: attempt.ngl,
    vram_peak_mib: attempt.vramPeakMib,
    gen_tps: attempt.genTps,
    vram_needed_mib: attempt.vramNeededMib,
    vram_free_mib: attempt.vramFreeMib,
    ram_needed_mib: attempt.ramNeededMib,
    ram_free_mib: attempt.ramFreeMib,
    ram_peak_mib: attempt.ramPeakMib,
    vram_process_peak_mib: attempt.vramProcessPeakMib,
    ram_total_peak_mib: attempt.ramTotalPeakMib,
    vram_shared_peak_mib: attempt.vramSharedPeakMib,
    vram_shared_total_peak_mib: attempt.vramSharedTotalPeakMib,
    vram_claimed_peak_mib: attempt.vramClaimedPeakMib,
    gpu_buffers_mib: attempt.gpuBuffersMib,
    gpu_in_system_ram_mib: attempt.gpuInSystemRamMib,
    gpu_spill_jitter_mib: attempt.gpuSpillJitterMib,
    list_devices_free_mib: attempt.listDevicesFreeMib,
    load_kind: attempt.loadKind,
    claim_fits_free: attempt.claimFitsFree,
    spill_ready_mib: attempt.spillReadyMib,
    spill_ready_jitter_mib: attempt.spillReadyJitterMib,
    spill_work_mib: attempt.spillWorkMib,
    spill_work_jitter_mib: attempt.spillWorkJitterMib,
    spill_method: attempt.spillMethod,
    spill_shared_growth_mib: attempt.spillSharedGrowthMib,
    spill_unlanded_growth_mib: attempt.spillUnlandedGrowthMib,
    gpu_host_pinned_mib: attempt.gpuHostPinnedMib,
    gpu_cpu_mapped_mib: attempt.gpuCpuMappedMib,
    ladder_ngl_max: attempt.ladderNglMax,
    ladder_max_ctx: attempt.ladderMaxCtx,
    host_backed_fail: attempt.hostBackedFailCause,
    pp_tps: attempt.ppTps,
    ttft_ms: attempt.ttftMs,
    prefill_cliff: attempt.prefillCliff,
    error: attempt.error,
    reused_from_run_id: attempt.reusedFromRunId,
    vram_discrepancy: attempt.vramDiscrepancy,
    gpu_layers_resident_est: attempt.gpuLayersResidentEst,
    gpu_layers_resident_exact: attempt.gpuLayersResidentExact,
  };
}
