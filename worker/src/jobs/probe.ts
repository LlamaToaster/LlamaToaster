import { existsSync } from "node:fs";
import type { ProbeDedupPoint } from "../../../shared/api-v8.js";
import { buildSpillAnchor, measureGrowthSpill, spillBaselineFromAnchor, withAnchorControl, type SpillAnchor } from "../../../shared/gpuSpill.js";
import { detectMoe, toArgs as toPlacementArgs } from "../../../shared/moePlacement.js";
import {
  claimFitsFree,
  claimFitsFreeByDevice,
  isProbeMode,
  probeOutcome,
  PROBE_LADDER_MIN_CTX,
  type LadderAttempt,
} from "../../../shared/probeLadder.js";
import type { SweepItem } from "../../../shared/sweep.js";
import { METHOD_VERSION, type TestProbeJobPayload, type ProbeResultInput } from "../../../shared/types.js";
import { estimateSafeNgl, computeDualPoolFit } from "../../../shared/vramEstimate.js";
import { classifyFailure, collapseTensorLoadSpam, parseModelBufferSizes, parseGpuBufferReport } from "../bench.js";
import { computeResidentLayers, filterDiagnosticOutput } from "../benchOutput.js";
import { readListDevices, usedListedDevices } from "../binary-probe.js";
import { fetchFillerBlocks } from "../fillerPrompt.js";
import { JobControl } from "../jobControl.js";
import { getInstalledBuild } from "../llama-builds.js";
import { generationRate } from "../loadDriver.js";
import { applyLocalHeader } from "../local-header.js";
import { log, setRunLogFile } from "../log.js";
import { MemoryTrace } from "../memoryTrace.js";
import {
  spawnRuntimeServer,
  streamedCompletion,
  completeWithRetries,
  probeSucceeded,
  signedMib,
  toProbeAttemptReport,
  pickDedupPoint,
  PROBE_GEN_TOKENS,
  PROBE_PROMPT_TOKENS,
  RuntimeServerStartupError,
  LlamaServerOutputError,
  type ProbeAttemptOutcome,
} from "../runtimeBench.js";
import { MemorySampler, captureFreeMemoryBaseline } from "../sampler.js";
import { postProbeResult, getProbeDedup } from "../vps-client.js";
import { sleep, TICK_INTERVAL_MS, type WorkerServices } from "./services.js";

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
function estimateProbeMemoryNeed(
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
function describeEstimatedMemoryNeed(estimate: { vramMib: number; ramMib: number } | null): string | null {
  if (!estimate) return null;
  return `estimated need: ${estimate.vramMib}MiB VRAM, ${estimate.ramMib}MiB RAM`;
}

// One rung's measured memory, in the order a reader needs it: what this process
// held in VRAM and as system-RAM-backed GPU memory, the whole adapter --
// labelled, because it includes the desktop and every other process on the
// card -- and llama.cpp's own GPU buffers against what VRAM held once loaded,
// signed, so a clean load's reading below zero stays visible for calibration.
// A missing reading prints "?" rather than disappearing.
function describeProbePeak(attempt: ProbeAttemptOutcome): string {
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
function describeSpillAnchor(anchor: SpillAnchor | null, role: "first" | "control"): string {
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
function describeProbeVramDiscrepancy(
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
function probeStderrTail(stderr: string): string {
  const collapsed = filterDiagnosticOutput(collapseTensorLoadSpam(stderr)).trim();
  if (!collapsed) return "";
  return collapsed.length > PROBE_STDERR_TAIL_CHARS
    ? `...[${collapsed.length - PROBE_STDERR_TAIL_CHARS} earlier chars elided] ${collapsed.slice(-PROBE_STDERR_TAIL_CHARS)}`
    : collapsed;
}

// BENCHMARKING_PLAN_V8.md N2 -- the usable-config probe. Engine pinned to
// llama-server: the tok/s floor below is meaningless on llama-bench, which
// has no request lifecycle. Success per rung means no OOM, no spill, and
// generation above the floor, because "loads successfully" is not the same as
// "actually usable".
//
// The search itself lives in shared/probeLadder.ts -- which axis a mode
// moves, how far, and when to stop. This function is only the loop that turns
// its decisions into real model loads, so the strategy stays testable without
// a GPU.
export async function executeRunProbeJob(
  worker: WorkerServices,
  job: JobControl,
  payload: TestProbeJobPayload,
  /** One real load; replaced in tests. */
  load: typeof runOneProbeLoad = runOneProbeLoad
): Promise<void> {
  const modelPath = await worker.resolveModelPath(payload.model);
  if (!existsSync(modelPath)) throw new Error(`model file not found at ${modelPath}`);
  // This machine's own read of the file beats the server's shared copy.
  payload.model = await applyLocalHeader(payload.model, modelPath);
  // The probe's context ceiling rides separately (the server copied it out of
  // the shared metadata when it built the job) -- same rule applies.
  if (typeof payload.model.metadata.trained_ctx === "number") payload.trained_ctx = payload.model.metadata.trained_ctx;
  const resolvedBuild = getInstalledBuild(worker.buildsDir, payload.llama_cpp_build);
  if (!resolvedBuild) throw new Error(`build ${payload.llama_cpp_build} is not installed on this worker`);
  if (!resolvedBuild.server_path) {
    throw new Error("a probe needs llama-server, and this build has no llama-server binary");
  }
  // Narrowed to a local const: TS doesn't carry the guard above's narrowing
  // of resolvedBuild.server_path through the loadAt closure below.
  const serverPath = resolvedBuild.server_path;
  const buildTag = resolvedBuild.tag;

  // The removed modes (max_gpu, max_context, balanced) and a payload with no
  // mode at all are refused outright rather than run as something else: a
  // queued job from before the removal should fail saying why.
  if (!isProbeMode(payload.mode)) {
    throw new Error(
      `unsupported context test mode "${payload.mode ?? "(none)"}" -- this worker runs frontier, keep_context, fixed_offload and custom`
    );
  }
  const mode = payload.mode;
  const label = `probe ${payload.run_id}`;
  setRunLogFile(worker.runLogFilePath(payload.run_id));
  const attempts: ProbeAttemptOutcome[] = [];

  // N2 batch dedup -- an earlier sibling scenario in the same batch may
  // already have measured some of the (ctx, ngl) points this ladder is
  // about to try (keep_context/balanced/fixed_offload routinely start from
  // and land on the same point). Best-effort: an empty/failed fetch just
  // means every candidate gets genuinely measured, same as before this
  // existed.
  const dedupPoints = await worker.withAuth((token) => getProbeDedup(worker.url, token, payload.run_id)).catch(() => []);
  if (dedupPoints.length > 0) {
    log.info(`${label}: ${dedupPoints.length} point(s) already measured by an earlier batch sibling`);
  }
  function findDedupMatch(ctx: number, ngl: number, loadsHere: number, needsSpill: boolean): ProbeDedupPoint | undefined {
    return pickDedupPoint(dedupPoints, ctx, ngl, loadsHere, needsSpill);
  }
  // The ladder never probes above the model's maximum context. With no
  // trained_ctx in the header there is no honest ceiling to search toward, so
  // the caller's own candidate stands as one rather than inventing a bound.
  const maxCtx = payload.trained_ctx ?? payload.candidateCtx;
  // ngl's ceiling is llama.cpp's own "+1" convention (n_layer plus the output
  // pseudo-layer), the same total_model_layers the rest of the app uses.
  const layerNglMax =
    payload.model.metadata.n_layer != null && payload.model.metadata.n_layer > 0
      ? payload.model.metadata.n_layer + 1
      : payload.placement.ngl;
  // With a placement ladder the search axis is the ladder's index.
  const nglMax = payload.ladder && payload.ladder.length > 0 ? payload.ladder.length - 1 : layerNglMax;

  // Captured ONCE, before any load -- the ladder's "calculated" anchors are a
  // pre-flight heuristic, not a live-updated one; what's free right before
  // this whole probe starts is a stable enough basis for it.
  const preflight = await captureFreeMemoryBaseline(payload.llama_cpp_backend).catch(() => null);
  const freeVramMib = preflight?.vram_free_before_mib ?? payload.gpu_total_mib ?? 0;
  // The second target's line: what this llama.cpp build itself reports free on
  // the devices the loads will use. Read ONCE, before any load, so every rung is
  // judged against the same threshold -- a figure re-read between loads would
  // move the boundary the search is bisecting. Measured stable across 24
  // back-to-back loads on the RX 6600 XT, so once loses nothing. Null (no
  // --list-devices, or nothing listed) leaves the probe on its spill target alone.
  // Kept per device too: a load fits only if every device it uses has room, so an
  // integrated GPU's large shared "free" cannot hide a full discrete card.
  const usedDevices = usedListedDevices(await readListDevices(serverPath).catch(() => []), payload.main_gpu);
  const listDevicesFreeMib = usedDevices.length > 0 ? usedDevices.reduce((sum, d) => sum + d.freeMib, 0) : null;
  const freeByDevice = usedDevices.length > 0 ? Object.fromEntries(usedDevices.map((d) => [d.name, d.freeMib])) : null;

  // Only ever the first load's layer count (probeOutcome's opener), never a
  // verdict. estimateSafeNgl sizes weights only, so it does not vary with context.
  // The optimization flow seeds every stop with fit's own answer instead.
  function calculateNgl(ctx: number): number {
    const seeded = payload.seed?.[String(ctx)];
    if (typeof seeded === "number") return seeded;
    if (payload.ladder && payload.ladder.length > 0) return Math.floor(nglMax / 2);
    return estimateSafeNgl(payload.model.size_bytes, nglMax, freeVramMib, payload.model.metadata.tensor_layer_bytes ?? null);
  }

  const ladderInput = {
    mode,
    candidateCtx: payload.candidateCtx,
    candidateNgl: payload.placement.ngl,
    nglMax,
    maxCtx,
    calculateNgl,
    // Live admin-configurable cap (see WorkerServices.probeMaxLoads) rather
    // than the ladder module's own PROBE_MAX_LOADS default -- an operator's
    // override on the supervise dashboard must actually take effect here, not
    // just be advertised.
    maxLoads: worker.probeMaxLoads(),
    freeVramMib: listDevicesFreeMib,
    // Every spill verdict is growth over the anchor load (shared/gpuSpill.ts), so
    // the ladder loads it twice before any search.
    anchored: true,
    stops: payload.ctx_stops,
    capNgl: payload.cap ? (ctx: number) => payload.cap?.[String(ctx)] ?? null : undefined,
  };
  log.info(
    `${label}: ${mode} ladder -- context within [${PROBE_LADDER_MIN_CTX}, ${maxCtx}], ` +
      `layers within [0, ${nglMax}], at most ${worker.probeMaxLoads()} loads`
  );
  log.info(
    listDevicesFreeMib != null
      ? `${label}: targets -- no spill, and llama.cpp's GPU claim below what --list-devices reports free on ` +
        usedDevices.map((d) => `${d.name} (${d.freeMib}MiB)`).join(", ")
      : `${label}: --list-devices reported no free VRAM figure -- searching the no-spill target only`
  );

  let stoppedMidLadder = false;
  let fatalError: string | undefined;
  // Built by the first anchor load, noise folded in by the second; every later
  // load's spill is judged against it. Null until then -- or for the whole probe
  // when the anchor could not be measured, leaving every verdict unmeasured.
  let spillAnchor: SpillAnchor | null = null;
  // Where the same placement's memory lands is repeatable back to back but not
  // from one sitting to the next, so a pause ends what the anchor can vouch for.
  let anchorStale = false;

  function loadAt(
    point: { ctx: number; ngl: number },
    how: Pick<ProbeLoadInput, "claimOnly" | "anchorRole" | "spillAnchor"> & { estimate: ProbeLoadInput["estimate"] }
  ): Promise<ProbeAttemptOutcome> {
    return load(worker, job, {
      payload,
      modelPath,
      serverPath,
      candidateCtx: point.ctx,
      ngl: point.ngl,
      label,
      listDevicesFreeMib,
      freeByDevice,
      ladderNglMax: nglMax,
      ladderMaxCtx: maxCtx,
      ...how,
    });
  }

  // The Serve page judges its own loads against this anchor's overhead.
  function keepBaseline(anchor: SpillAnchor | null): void {
    const baseline = spillBaselineFromAnchor(anchor);
    if (baseline) worker.keepSpillBaseline({ modelPath, backend: payload.llama_cpp_backend, buildTag }, baseline);
  }

  // The anchor loads again, outside the search: they answer nothing about the
  // model, so they are neither ladder history nor part of the load budget. Null
  // when they could not be measured.
  async function remeasureAnchor(roles: readonly ("first" | "control")[]): Promise<SpillAnchor | null> {
    const { candidateCtx: ctx } = attempts[0];
    const ngl = attempts[0].ngl ?? 0;
    let fresh: SpillAnchor | null = null;
    for (const [i, role] of roles.entries()) {
      log.info(`${label}: measuring the anchor again after the pause (${ctx}/${ngl}, load ${i + 1} of ${roles.length})`);
      worker.sendTick(payload.run_id, 0, {
        status: "benchmarking",
        detail: `after the pause: anchor load ${i + 1} of ${roles.length}`,
      });
      const estimate = estimateProbeMemoryNeed(payload, ctx, ngl);
      const attempt = await loadAt({ ctx, ngl }, { estimate, claimOnly: false, anchorRole: role, spillAnchor: fresh });
      if (job.stopped || !attempt.ok || !attempt.spillAnchor) return null;
      fresh = attempt.spillAnchor;
      log.info(`${label}: ${describeSpillAnchor(fresh, role)}`);
      keepBaseline(fresh);
    }
    return fresh;
  }

  try {
    for (;;) {
      // Checked before every rung, same as the sweep-item loop -- a
      // stop request only kills whatever candidate is loading RIGHT NOW
      // (JobControl.requestStop), so without this the ladder just
      // keeps trying lower and lower layer counts on its own until it either
      // converges or exhausts maxLoads, reporting a real (but user-uninvited)
      // failed/failed_oom instead of the stop the user actually asked for.
      if (job.stopped) {
        stoppedMidLadder = true;
        break;
      }
      if (attempts.length >= worker.probeMaxLoads()) break;
      const planned = probeOutcome({ ...ladderInput, history: attempts.map(toLadderAttempt) });
      const rung = planned.next;
      if (!rung) break;
      // Only with a load still to make: a finished search reports even while paused.
      if (job.paused) {
        log.info(`${label}: paused before candidate ${rung.ctx}/${rung.ngl}`);
        await job.waitWhilePaused();
        anchorStale = spillAnchor != null;
        continue;
      }
      const claimOnly = planned.nextClaimOnly === true;
      const anchorRole: "first" | "control" | null = planned.nextIsAnchor
        ? attempts.some((a) => a.candidateCtx === rung.ctx && a.ngl === rung.ngl)
          ? "control"
          : "first"
        : null;
      // N2 batch dedup -- an earlier sibling already measured this EXACT
      // point, so reuse its outcome instead of spawning llama-server to
      // rediscover the same answer. Still feeds probeOutcome's bisection
      // (attempts.push below) and still gets a live tick, just with no real
      // load in between.
      const loadsHere = attempts.filter((a) => a.candidateCtx === rung.ctx && a.ngl === rung.ngl).length;
      // Never for the anchor: it has to be this probe's own loads, since the same
      // placement spills differently from one session to the next.
      const dedupMatch = anchorRole ? undefined : findDedupMatch(rung.ctx, rung.ngl, loadsHere, !claimOnly);
      if (dedupMatch) {
        log.info(
          `${label}: candidate ${rung.ctx}/${rung.ngl} reused from batch sibling ${dedupMatch.source_run_id} -- not reloaded`
        );
        const reusedAttempt: ProbeAttemptOutcome = {
          candidateCtx: rung.ctx,
          ngl: rung.ngl,
          ok: dedupMatch.ok,
          oom: dedupMatch.oom,
          spill: dedupMatch.spill,
          vramPeakMib: dedupMatch.vram_peak_mib,
          ramPeakMib: dedupMatch.ram_peak_mib,
          vramSharedPeakMib: dedupMatch.vram_shared_peak_mib,
          vramSharedTotalPeakMib: dedupMatch.vram_shared_total_peak_mib,
          vramClaimedPeakMib: dedupMatch.vram_claimed_peak_mib,
          // A reused rung is a real measurement, just one this run did not pay
          // a load for -- so it carries the sibling's figures verbatim rather
          // than rendering as "not measured".
          vramProcessPeakMib: dedupMatch.vram_process_peak_mib,
          ramTotalPeakMib: dedupMatch.ram_total_peak_mib,
          genTps: dedupMatch.gen_tps,
          ppTps: dedupMatch.pp_tps,
          ttftMs: dedupMatch.ttft_ms,
          prefillCliff: dedupMatch.prefill_cliff,
          gpuBuffersMib: dedupMatch.gpu_buffers_mib,
          gpuHostPinnedMib: dedupMatch.gpu_host_pinned_mib,
          gpuCpuMappedMib: dedupMatch.gpu_cpu_mapped_mib,
          gpuInSystemRamMib: dedupMatch.gpu_in_system_ram_mib,
          gpuSpillJitterMib: dedupMatch.gpu_spill_jitter_mib,
          hostBackedFailCause: dedupMatch.host_backed_fail,
          vramNeededMib: dedupMatch.vram_needed_mib,
          vramFreeMib: dedupMatch.vram_free_mib,
          ramNeededMib: dedupMatch.ram_needed_mib,
          ramFreeMib: dedupMatch.ram_free_mib,
          reusedFromRunId: dedupMatch.source_run_id,
          vramDiscrepancy: dedupMatch.vram_discrepancy,
          gpuLayersResidentEst: dedupMatch.gpu_layers_resident_est,
          gpuLayersResidentExact: dedupMatch.gpu_layers_resident_exact,
          // The sibling's claim, judged against THIS probe's threshold.
          listDevicesFreeMib,
          claimFitsFree: dedupMatch.claim_fits_free ?? undefined,
          loadKind: dedupMatch.load_kind ?? "full",
          spillReadyMib: dedupMatch.spill_ready_mib,
          spillReadyJitterMib: dedupMatch.spill_ready_jitter_mib,
          spillWorkMib: dedupMatch.spill_work_mib,
          spillWorkJitterMib: dedupMatch.spill_work_jitter_mib,
          // Judged against the sibling's own anchor, in the same batch.
          spillMethod: dedupMatch.spill_method,
          spillSharedGrowthMib: dedupMatch.spill_shared_growth_mib,
          spillUnlandedGrowthMib: dedupMatch.spill_unlanded_growth_mib,
          ladderNglMax: nglMax,
          ladderMaxCtx: maxCtx,
        };
        attempts.push(reusedAttempt);
        worker.sendProbeAttemptTick(payload.run_id, attempts.length - 1, toProbeAttemptReport(reusedAttempt));
        continue;
      }
      // A claim-only load is never judged for spill, so it can go first.
      if (anchorStale && !claimOnly) {
        anchorStale = false;
        // Between the two anchor loads, only the first is redone: the search still
        // has the second to make.
        const fresh = await remeasureAnchor(anchorRole === "control" ? ["first"] : ["first", "control"]);
        if (fresh) spillAnchor = fresh;
        else if (!job.stopped) {
          log.warn(`${label}: the anchor could not be measured again after the pause -- judging the next loads against the one from before it`);
        }
        continue;
      }
      const estimate = estimateProbeMemoryNeed(payload, rung.ctx, rung.ngl);
      const estimateNote = describeEstimatedMemoryNeed(estimate);
      log.info(
        `${label}: loading at candidate context ${rung.ctx}, ${rung.ngl} layers on GPU` +
          `${estimateNote ? ` -- ${estimateNote}` : ""}`
      );
      // Live progress for the Benchmark page's Tested-configurations cards --
      // a probe run always has exactly one run_item (idx 0, the sweep block
      // verifyPlacement sends alongside it expands to a single combo). Best-
      // effort/fire-and-forget, same as every other sendTick call: a probe
      // routinely runs 5-10+ loads over several minutes, and losing one tick
      // just means the card's live text lags until the next candidate's.
      const isControl = attempts.some((a) => a.candidateCtx === rung.ctx && a.ngl === rung.ngl);
      worker.sendTick(payload.run_id, 0, {
        status: "benchmarking",
        detail:
          `probe load ${attempts.length + 1} of up to ${worker.probeMaxLoads()}: ctx ${rung.ctx.toLocaleString()} / ${rung.ngl} layers` +
          (isControl ? " (control)" : ""),
      });
      let attempt = await loadAt(rung, { estimate, claimOnly, anchorRole, spillAnchor });
      // A stop mid-load kills the child the same way an OOM would, so this
      // attempt's ok/oom fields describe the kill, not the config -- discard
      // it rather than recording a fake failure for a candidate that was
      // never actually let run to completion.
      if (job.stopped) {
        stoppedMidLadder = true;
        log.info(`${label}: candidate ${rung.ctx}/${rung.ngl} discarded -- stopped mid-load`);
        break;
      }
      if (anchorRole && attempt.spillAnchor !== undefined) {
        spillAnchor = attempt.spillAnchor;
        log.info(`${label}: ${describeSpillAnchor(spillAnchor, anchorRole)}`);
        keepBaseline(spillAnchor);
      }
      attempt = describeProbeVramDiscrepancy(rung, estimate?.vramMib ?? null, attempt);
      attempts.push(attempt);
      worker.sendProbeAttemptTick(payload.run_id, attempts.length - 1, toProbeAttemptReport(attempt));
      // Measured figures alongside the "estimated need" line logged before
      // this load started, on EVERY rung, pass or fail. The per-process split
      // used to surface only inside a failure's explanation, so the rung that
      // became a verdict was the one rung whose real placement no log reader
      // could see.
      const actualNote = ` (${describeProbePeak(attempt)})`;
      log.info(
        `${label}: candidate ${rung.ctx}/${rung.ngl} -> ` +
          `${attempt.loadKind === "claim_only" ? "claim fits; stopped at ready -- above what the no-spill search can still use here" : attempt.ok ? "ok" : "failed"}${actualNote}` +
          (attempt.error ? ` (${attempt.error})` : "")
      );
      // Not classified as OOM -- the generic case a human actually has to
      // debug, so the process output that would otherwise be discarded goes
      // to the log rather than leaving just the bare error message above.
      if (!attempt.ok && !attempt.oom && attempt.stderrTail) {
        log.info(`${label}: candidate ${rung.ctx}/${rung.ngl} raw output (not classified as OOM):\n${attempt.stderrTail}`);
      }
      // A fatal attempt (see ProbeAttemptOutcome.fatal's doc comment) fails
      // the same way at every placement -- confirmed live across the full
      // ngl range for the model that surfaced this. Searching further would
      // just re-spend the remaining load budget re-discovering the identical
      // failure instead of reporting it once and stopping.
      if (attempt.fatal) {
        fatalError = attempt.error;
        log.info(`${label}: candidate ${rung.ctx}/${rung.ngl} failed in a way no other placement can fix -- stopping the ladder`);
        break;
      }
    }

    const outcome = probeOutcome({ ...ladderInput, history: attempts.map(toLadderAttempt) });
    const best = outcome.clean;
    // The stored ceiling stays target 1 (no spill) -- it is what every other
    // consumer of verified limits means by "fits". Target 2 and the Wizard's
    // curve live on the rows themselves and are derived where they are shown.
    for (const stop of outcome.curve ?? []) {
      const fmt = (v: number | null, resolved: boolean) => (!resolved ? "not measured" : v == null ? "none" : `${v} layers`);
      log.info(
        `${label}: ${stop.ctx} tokens -- no spill ${fmt(stop.clean.value, stop.clean.resolved)}` +
          (stop.clean.control === "confirmed" ? " (control confirmed)" : stop.clean.control === "pending" ? " (control not run)" : "") +
          (stop.fit ? `; claim fits free VRAM ${fmt(stop.fit.value, stop.fit.resolved)}` : "")
      );
    }
    if (!outcome.curve) {
      log.info(
        `${label}: no spill -- ${best ? `${best.ctx}/${best.ngl} (control ${best.control})` : "none"}` +
          (listDevicesFreeMib != null
            ? `; claim below ${listDevicesFreeMib}MiB free -- ${outcome.fit ? `${outcome.fit.ctx}/${outcome.fit.ngl}` : "none"}`
            : "")
      );
    }
    if (outcome.nothingFitsFrom != null) {
      log.info(`${label}: nothing fits free VRAM from ${outcome.nothingFitsFrom} tokens up -- stopped there`);
    }
    if (outcome.next != null) {
      log.warn(`${label}: the load budget (${worker.probeMaxLoads()}) ran out before the search finished -- unfinished answers are reported as not measured`);
    }
    // Labelled, not silently promoted: a verdict whose placement was never
    // measured means "it loaded", not "it stayed in VRAM".
    if (best && !best.judged) {
      log.warn(
        `${label}: verdict ${best.ctx}/${best.ngl} rests on a load whose placement was never measured -- ` +
          `it loaded, but part of it may be in system RAM`
      );
    }
    // Reported EXACTLY as loaded, both axes. This used to snap the context
    // down to a slider stop before storing it, on the theory that a ceiling
    // the rest of the app cannot express is not a usable one -- but a `fine`
    // ladder only ever refines BETWEEN two adjacent stops, so snapping down
    // always landed back on the lower stop `basic` had already found. That
    // made every extra `fine` load unable to change the stored number by
    // construction. The snap now happens where a slider value is actually
    // needed (the Benchmark page's Apply, via snapToSafeCtx) instead of
    // where the measurement is recorded. The layer count goes with it: the
    // ladder routinely resolves an ngl far from the one the probe was
    // requested at, and a ceiling filed under the requested placement is a
    // ceiling attributed to a placement that was never verified.
    const bestAttempt = best ? attempts.find((a) => a.candidateCtx === best.ctx && a.ngl === best.ngl) : undefined;
    const budgetNote = outcome.next != null ? ` -- the ${worker.probeMaxLoads()}-load budget ran out before the search finished` : "";
    const report: ProbeResultInput = best != null
      ? {
          status: "verified",
          verified_ctx_tokens: best.ctx,
          verified_ngl: best.ngl,
          margin_observed_frac: bestAttempt?.headroomFrac ?? null,
          method_version: METHOD_VERSION,
          attempts: attempts.map(toProbeAttemptReport),
        }
      : stoppedMidLadder
        ? {
            // Distinct from failed/failed_oom: the ladder was interrupted by
            // the user, not exhausted -- reporting a real OOM/failure verdict
            // here would tell the user their model doesn't fit anywhere, when
            // all that's actually known is that nobody let the search finish.
            status: "stopped",
            verified_ctx_tokens: null,
            method_version: METHOD_VERSION,
            attempts: attempts.map(toProbeAttemptReport),
            error: "stopped by user before the ladder found a usable placement",
          }
        : fatalError != null
          ? {
              // Distinct from failed/failed_oom for the same reason as
              // "stopped" above: this isn't "no placement fits", it's "this
              // model can't be tested at all on this build" -- a different
              // fact the UI should say plainly rather than folding into a
              // capacity-sounding verdict.
              status: "failed_unsupported",
              verified_ctx_tokens: null,
              method_version: METHOD_VERSION,
              attempts: attempts.map(toProbeAttemptReport),
              error: fatalError,
            }
          : {
              status: attempts.some((a) => a.oom) ? "failed_oom" : "failed",
              verified_ctx_tokens: null,
              method_version: METHOD_VERSION,
              attempts: attempts.map(toProbeAttemptReport),
              error:
                (attempts[attempts.length - 1]?.error ?? "no placement loaded without spilling into system RAM") + budgetNote,
            };
    await worker.withAuth((token) => postProbeResult(worker.url, token, payload.run_id, report));
    log.info(
      `${label}: ${report.status}` +
        (report.verified_ctx_tokens != null
          ? ` up to ${report.verified_ctx_tokens} tokens at ${report.verified_ngl} layers`
          : "") +
        ` after ${attempts.length} load(s)`
    );
  } finally {
    setRunLogFile(null);
    await worker.pushTestLogIfPresent(payload.run_id);
  }
}

// The ladder reasons over (ctx, ngl, ok) alone -- everything else on an
// outcome is telemetry it has no opinion about.
function toLadderAttempt(attempt: ProbeAttemptOutcome): LadderAttempt {
  return {
    ctx: attempt.candidateCtx,
    ngl: attempt.ngl ?? 0,
    ok: attempt.ok,
    // Whether this rung's memory placement was actually measured. A pass
    // without it means "it loaded" and nothing about where the memory went, so
    // neither the frontier nor the reported verdict lets it stand in for one
    // that was.
    placementJudged: attempt.gpuInSystemRamMib != null,
    claimedMib: attempt.gpuBuffersMib ?? null,
    inconclusive: attempt.loadKind === "error",
    // The per-device verdict recorded at load time wins; otherwise the totals. A
    // load that generated nothing either never allocated or died doing it --
    // unless it was stopped on purpose once its claim was known.
    fitsFree:
      attempt.claimFitsFree !== undefined
        ? attempt.claimFitsFree
        : claimFitsFree({
            claimedMib: attempt.gpuBuffersMib,
            freeMib: attempt.listDevicesFreeMib,
            loaded:
              (attempt.generated ?? attempt.genTps != null) ||
              attempt.loadKind === "claim_stop" ||
              attempt.loadKind === "claim_only",
          }),
  };
}

interface ProbeLoadInput {
  payload: TestProbeJobPayload;
  modelPath: string;
  serverPath: string;
  candidateCtx: number;
  /** This rung's own placement -- the ladder moves ngl, not just context. */
  ngl: number;
  /** What this rung was predicted to need -- carried onto the outcome row. */
  estimate: { vramMib: number; ramMib: number } | null;
  label: string;
  /** This load can only answer target 2 (probeOutcome's nextClaimOnly): once its
   * claim is known to fit, it stops at ready instead of generating. */
  claimOnly?: boolean;
  /** "first" builds the spill anchor from this load, "control" folds this load
   * in as its noise; null judges this load against `spillAnchor`. */
  anchorRole?: "first" | "control" | null;
  /** The anchor as it stands before this load. */
  spillAnchor?: SpillAnchor | null;
  /** The probe's --list-devices free reading, carried onto every rung. */
  listDevicesFreeMib: number | null;
  /** The same reading per device name, for the per-device claim verdict. */
  freeByDevice: Record<string, number> | null;
  /** The ladder's own bounds, carried onto every row so a stored probe can be
   * re-resolved exactly (shared/probeLadder.ts's probeOutcome). */
  ladderNglMax: number;
  ladderMaxCtx: number;
}

// How long a load sits idle after the server reports ready, before any request:
// long enough for about three once-a-second readings of where its memory landed
// with nothing yet touching it (shared/gpuSpill.ts's measurePhasedGpuSpill).
const PROBE_READY_HOLD_MS = 3500;
// After the last token, long enough for the reading covering it to arrive.
const PROBE_TRAILING_READING_MS = 1200;

// The optimization flow's real-load search runs over a placement ladder
// (shared/moePlacement.ts): the rung's ngl is then an index into it, and the
// load's real -ngl / -ot come from the ladder state. Without a ladder the
// index IS -ngl.
function probePlacementFor(payload: TestProbeJobPayload, index: number): { ngl: number; ot: string | null } {
  const ladder = payload.ladder;
  if (!ladder || ladder.length === 0) return { ngl: index, ot: null };
  const state = ladder[Math.max(0, Math.min(ladder.length - 1, index))];
  return toPlacementArgs(state, detectMoe(payload.model.metadata.tensor_layer_bytes ?? null));
}

async function runOneProbeLoad(worker: WorkerServices, job: JobControl, input: ProbeLoadInput): Promise<ProbeAttemptOutcome> {
  const { payload, candidateCtx, estimate } = input;
  // ngl stays the ladder coordinate on the stored row; placed is what loads.
  const ngl = input.ngl;
  const placed = probePlacementFor(payload, ngl);
  const sampler = new MemorySampler();
  const trace = new MemoryTrace();
  // Taken BEFORE the spawn, same as every sweep path: "free" has to mean
  // free-before-this-load, not free-while-the-model-is-resident.
  const baseline = await captureFreeMemoryBaseline(payload.llama_cpp_backend).catch(() => null);
  const memoryFields = {
    ngl,
    vramNeededMib: estimate?.vramMib ?? null,
    ramNeededMib: estimate?.ramMib ?? null,
    vramFreeMib: baseline?.vram_free_before_mib ?? null,
    ramFreeMib: baseline?.ram_free_before_mib ?? null,
    listDevicesFreeMib: input.listDevicesFreeMib,
    ladderNglMax: input.ladderNglMax,
    ladderMaxCtx: input.ladderMaxCtx,
  };
  const item = {
    idx: 0,
    n_prompt: Math.max(1, Math.min(candidateCtx - PROBE_GEN_TOKENS - 8, candidateCtx)),
    n_gen: PROBE_GEN_TOKENS,
    n_depth: 0,
    concurrency: payload.placement.slots,
    threads: 0,
    // This rung's placement, not the payload's -- the ladder moves it too.
    n_gpu_layers: placed.ngl,
    batch_size: 2048,
    ubatch_size: 512,
    cache_type_k: payload.kvPair[0],
    cache_type_v: payload.kvPair[1],
    flash_attn: payload.fa ?? "on",
    mtp: "off",
    n_gpu_layers_draft: 0,
    n_cpu_moe: payload.placement.nCpuMoe ?? 0,
  } as SweepItem;

  let server: Awaited<ReturnType<typeof spawnRuntimeServer>> | null = null;
  try {
    server = await spawnRuntimeServer({
      llamaServerPath: input.serverPath,
      modelPath: input.modelPath,
      port: worker.serverPort,
      item,
      slots: payload.placement.slots,
      mainGpu: payload.main_gpu,
      contextSizeOverride: candidateCtx,
      // Loaded with --load-mode mlock, like every run: shared/gpuSpill.ts takes
      // the resulting pinned host buffers out of its reading.
      extraArgs: placed.ot ? ["-ot", placed.ot] : undefined,
      log,
      onSpawn: (proc) => {
        job.attach(proc);
        sampler.start(proc.pid, payload.llama_cpp_backend, TICK_INTERVAL_MS);
        trace.start(proc.pid, payload.llama_cpp_backend);
      },
    });
    // Ready means loaded: every buffer llama.cpp allocates for this load exists
    // from here on, so dedicated readings can be held against its buffer report.
    sampler.markLoaded();
    const readyAtMs = Date.now();

    // Target 2 is decided the moment the claim is known. A claim not below the
    // free VRAM can be neither answer, so the load stops here: no prompt, no
    // generation, no spill to judge.
    const claimAtReady = parseGpuBufferReport(server.stderr());
    const fitsAtReady =
      claimAtReady == null
        ? null
        : (claimFitsFreeByDevice(claimAtReady.byDeviceMib, input.freeByDevice) ??
          claimFitsFree({ claimedMib: claimAtReady.deviceMib, freeMib: input.listDevicesFreeMib, loaded: true }));
    // A claim that fits on a claim-only load is equally finished: no layer count
    // this high can be target 1's answer at this context, so a spill verdict
    // would decide nothing -- and generating costs minutes a load.
    if (claimAtReady != null && (fitsAtReady === false || (fitsAtReady === true && input.claimOnly))) {
      const fits = fitsAtReady === true;
      const stats = sampler.stop();
      trace.stop();
      return {
        candidateCtx,
        ok: false,
        oom: false,
        spill: false,
        vramPeakMib: stats.vram_peak_mib,
        ramPeakMib: stats.ram_peak_mib,
        vramProcessPeakMib: stats.vram_process_peak_mib,
        ramTotalPeakMib: stats.ram_total_peak_mib,
        vramSharedPeakMib: stats.vram_process_shared_peak_mib,
        vramSharedTotalPeakMib: stats.vram_total_shared_peak_mib,
        vramClaimedPeakMib: stats.vram_process_claimed_peak_mib,
        genTps: null,
        ...memoryFields,
        loadKind: fits ? "claim_only" : "claim_stop",
        claimFitsFree: fits,
        gpuBuffersMib: claimAtReady.deviceMib,
        gpuHostPinnedMib: claimAtReady.hostPinnedMib,
        gpuCpuMappedMib: claimAtReady.cpuMappedMib,
        error: fits
          ? undefined
          : `llama.cpp's GPU claim (${Object.entries(claimAtReady.byDeviceMib)
            .map(([device, mib]) => `${device} ${Math.round(mib)}MiB`)
            .join(", ")}) does not fit what --list-devices reported free (${Object.entries(input.freeByDevice ?? {})
            .map(([device, mib]) => `${device} ${Math.round(mib)}MiB`)
            .join(", ")}) -- stopped without generating`,
      };
    }
    await sleep(PROBE_READY_HOLD_MS);
    const workFromMs = Date.now();
    // Retries a rejected generation on a rotated prompt, and falls back to a
    // grammar-constrained attempt, rather than letting one parser failure mark
    // the whole ladder fatal (see completeWithRetries).
    const { sample, grammarConstrained } = await completeWithRetries({
      completion: streamedCompletion,
      port: server.port,
      tokenCount: PROBE_PROMPT_TOKENS,
      offset: 0,
      nonce: 0,
      blocks: await fetchFillerBlocks(server.port),
      nPredict: PROBE_GEN_TOKENS,
      cachePrompt: false,
      log,
    });
    if (grammarConstrained) {
      // The rung still answers what the probe asks -- does this placement load
      // and generate -- but its rate carries constrained-sampling overhead, so
      // it is not a throughput reading anyone should compare.
      log.warn(
        `${input.label}: this configuration only generated under a grammar constraint; ` +
          `treating it as usable, but its ${PROBE_GEN_TOKENS}-token rate is not comparable`
      );
    }
    // The rate comes from llama-server's own decode timer, cross-checked --
    // NOT from the wall-clock span after the first streamed chunk, which
    // excludes the first token and is empty for a one-token generation.
    const genReading = generationRate(sample);
    const genTps = genReading?.value ?? null;
    if (genReading?.suspect) {
      log.warn(`${input.label}: generation reading flagged -- ${genReading.reason}`);
    }
    // Liveness, not speed: a rung that produced tokens loaded, whatever the
    // rate reading did (see ProbeAttemptOutcome.generated).
    const generated = sample.tokensPredicted > 0;
    // No prefill rate or TTFT: a PROBE_PROMPT_TOKENS prompt is timed almost
    // entirely on first-request setup, so neither would describe the placement.
    const workToMs = Date.now();
    // Two readings taken now, whatever the tick cadence managed during a short
    // load: the fallback spill (no trace readings) needs at least one after
    // markLoaded, and a second shows how far the counter itself moves.
    await sampler.sampleVramNow();
    await sampler.sampleVramNow();
    const stats = sampler.stop();
    const sinceWork = Date.now() - workToMs;
    if (sinceWork < PROBE_TRAILING_READING_MS) await sleep(PROBE_TRAILING_READING_MS - sinceWork);
    const readings = trace.stop();
    const serverOutput = server?.stderr() ?? "";
    const gpuBuffers = parseGpuBufferReport(serverOutput);
    const measuredLoad = {
      buffers: gpuBuffers,
      readings,
      ready: { fromMs: readyAtMs, toMs: workFromMs },
      work: { fromMs: workFromMs, toMs: workToMs },
    };
    // The anchor this load is judged against: built from it, completed by it,
    // or the one the ladder carried in.
    const anchor =
      input.anchorRole === "first"
        ? buildSpillAnchor(measuredLoad)
        : input.anchorRole === "control" && input.spillAnchor
          ? withAnchorControl(input.spillAnchor, measuredLoad)
          : (input.spillAnchor ?? null);
    const phased = measureGrowthSpill({ ...measuredLoad, atSmallestContext: candidateCtx <= PROBE_LADDER_MIN_CTX }, anchor);
    // Every reading, in the run's log: what the phases were judged on.
    if (readings.length > 0) {
      const phaseOf = (at: number) => (at <= readyAtMs ? "load" : at <= workFromMs + 1000 ? "ready" : at <= workToMs + 1000 ? "work" : "after");
      const round = (v: number | null | undefined) => (v != null ? Math.round(v) : "?");
      log.info(
        `${input.label}: dedicated/shared GPU memory once a second (${Math.round(gpuBuffers?.deviceMib ?? 0)}MiB claimed): ` +
          readings.map((r) => `${phaseOf(r.atMs)} ${round(r.dedicatedMib)}/${round(r.sharedMib)}`).join(", ")
      );
    }
    const verdict = probeSucceeded({
      oom: false,
      vramPeakMib: stats.vram_peak_mib,
      gpuTotalMib: payload.gpu_total_mib ?? null,
      generated,
      genTps,
      ngl: placed.ngl,
      estimatedVramMib: estimate?.vramMib ?? null,
      vramProcessPeakMib: stats.vram_process_peak_mib,
      gpuBuffers,
      loadedDedicatedMib: stats.vram_process_loaded_peak_mib,
      loadedDedicatedJitterMib: stats.vram_process_loaded_jitter_mib,
      atSmallestContext: candidateCtx <= PROBE_LADDER_MIN_CTX,
      // Growth over the anchor decides, measured or not: an unmeasured verdict
      // falls to the estimate-based inference, which only warns -- never to a
      // difference against zero.
      gpuSpillOverride: phased,
    });
    const headroomFrac =
      stats.vram_peak_mib != null && payload.gpu_total_mib != null && payload.gpu_total_mib > 0
        ? Math.max(0, 1 - stats.vram_peak_mib / payload.gpu_total_mib)
        : null;
    // Claimed-vs-landed, same check the sweep path already runs
    // (finalizeSweepItemResult's mainResident) -- reused verbatim rather than
    // a second formula, now against the probe's own captured server output.
    // The requested ngl/totalModelLayers are used directly as the "claim"
    // here rather than re-parsing llama.cpp's own "offloaded X/Y" line: the
    // probe already pins -ngl to exactly `ngl` on the command line, so
    // there's nothing for that line to tell us that we don't already know.
    const totalModelLayers =
      payload.model.metadata.n_layer != null && payload.model.metadata.n_layer > 0
        ? payload.model.metadata.n_layer + 1
        : null;
    const modelBufferSizes = parseModelBufferSizes(serverOutput)?.main ?? null;
    const resident = computeResidentLayers(
      placed.ngl > 0 && totalModelLayers != null ? { gpu_layers_loaded: placed.ngl, total_model_layers: totalModelLayers } : null,
      modelBufferSizes,
      /* exactOnly */ true
    );
    return {
      candidateCtx,
      ok: verdict.ok,
      oom: false,
      spill: verdict.spill,
      vramPeakMib: stats.vram_peak_mib,
      ramPeakMib: stats.ram_peak_mib,
      vramProcessPeakMib: stats.vram_process_peak_mib,
      ramTotalPeakMib: stats.ram_total_peak_mib,
      vramSharedPeakMib: stats.vram_process_shared_peak_mib,
      vramSharedTotalPeakMib: stats.vram_total_shared_peak_mib,
      vramClaimedPeakMib: stats.vram_process_claimed_peak_mib,
      genTps,
      generated,
      ppTps: null,
      ttftMs: null,
      headroomFrac,
      ...memoryFields,
      error: verdict.reason ?? undefined,
      vramDiscrepancy: verdict.vramDiscrepancy,
      // Kept whether or not the spill could be measured: it is also the claim
      // target 2 holds against --list-devices, which needs no VRAM counter.
      gpuBuffersMib: gpuBuffers?.deviceMib ?? null,
      gpuHostPinnedMib: gpuBuffers?.hostPinnedMib ?? null,
      gpuCpuMappedMib: gpuBuffers?.cpuMappedMib ?? null,
      gpuInSystemRamMib: verdict.gpuSpill.inSystemRamMib,
      gpuSpillJitterMib: verdict.gpuSpill.jitterMib,
      hostBackedFailCause: verdict.failCause,
      gpuLayersResidentEst: resident.layers,
      gpuLayersResidentExact: resident.exact,
      loadKind: "full",
      claimFitsFree: fitsAtReady,
      spillReadyMib: phased.readyPhase.inSystemRamMib,
      spillReadyJitterMib: phased.readyPhase.jitterMib,
      spillWorkMib: phased.workPhase.inSystemRamMib,
      spillWorkJitterMib: phased.workPhase.jitterMib,
      spillMethod: input.anchorRole ? "anchor" : "growth",
      spillSharedGrowthMib: phased.sharedGrowthMib,
      spillUnlandedGrowthMib: phased.unlandedGrowthMib,
      spillAnchor: input.anchorRole ? anchor : undefined,
    };
  } catch (err) {
    const stats = sampler.stop();
    trace.stop();
    const message = err instanceof Error ? err.message : String(err);
    // llama-server accepted the request and generated *something* -- this
    // isn't a load/capacity failure at all, and no other (ctx, ngl) rung will
    // fare any differently (confirmed live: identical across every layer
    // count from full-GPU down to CPU-only). Short-circuits the ladder below
    // instead of re-running the same doomed request up to maxLoads times.
    if (err instanceof LlamaServerOutputError) {
      return {
        candidateCtx,
        ok: false,
        oom: false,
        spill: false,
        vramPeakMib: stats.vram_peak_mib,
        ramPeakMib: stats.ram_peak_mib,
        // Carried on the failure paths too, not just the success one: a rung
        // that DIED is exactly the rung whose memory placement a reader most
        // wants to see, and dropping these here left the "shared"/per-process
        // columns blank on every failed load.
        vramProcessPeakMib: stats.vram_process_peak_mib,
        ramTotalPeakMib: stats.ram_total_peak_mib,
        vramSharedPeakMib: stats.vram_process_shared_peak_mib,
        vramSharedTotalPeakMib: stats.vram_total_shared_peak_mib,
        vramClaimedPeakMib: stats.vram_process_claimed_peak_mib,
        genTps: null,
        ...memoryFields,
        error: message,
        fatal: true,
        loadKind: "error",
        // llama-server's own error text, unrewritten -- `error` above may
        // have been replaced with a friendlier sentence that no longer
        // quotes it directly, so this is where the raw diagnostic survives
        // for the worker log. Not real process stderr, so it skips
        // probeStderrTail's tensor-load-spam filtering, which doesn't apply.
        stderrTail: err.rawMessage,
      };
    }
    // A RuntimeServerStartupError (the child died, or its health port never
    // opened, before readiness) is the ONLY case where `server` above stays
    // null -- spawnRuntimeServer throws before ever returning a handle -- so
    // that error carries its own captured stderr/signal directly. Any other
    // error (e.g. the /completion request itself failing once the server WAS
    // ready) leaves `server` non-null, and its stderr() is still there.
    const stderrText = err instanceof RuntimeServerStartupError ? err.stderr : (server?.stderr() ?? "");
    const signal = err instanceof RuntimeServerStartupError ? err.signal : null;
    const oom = classifyFailure({ stderr: stderrText, signal, timedOut: false }) === "failed_oom";
    return {
      candidateCtx,
      ok: false,
      oom,
      spill: false,
      vramPeakMib: stats.vram_peak_mib,
      ramPeakMib: stats.ram_peak_mib,
      vramProcessPeakMib: stats.vram_process_peak_mib,
      ramTotalPeakMib: stats.ram_total_peak_mib,
      vramSharedPeakMib: stats.vram_process_shared_peak_mib,
      vramSharedTotalPeakMib: stats.vram_total_shared_peak_mib,
      vramClaimedPeakMib: stats.vram_process_claimed_peak_mib,
      genTps: null,
      ...memoryFields,
      error: message,
      // Out of memory is a memory verdict: it did not fit. Anything else (a
      // readiness timeout, a crash, a failed request) says nothing about memory.
      loadKind: oom ? "full" : "error",
      stderrTail: !oom ? probeStderrTail(stderrText) || undefined : undefined,
    };
  } finally {
    trace.stop();
    job.detach();
    await server?.stop();
  }
}
