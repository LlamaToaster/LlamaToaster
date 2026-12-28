// One real load of a context test: start the server, hold it idle, generate, and measure the memory it took.

import {
  buildSpillAnchor,
  measureGrowthSpill,
  type SpillAnchor,
  withAnchorControl,
} from "../../../../../shared/gpuSpill.js";
import { detectMoe, toArgs as toPlacementArgs } from "../../../../../shared/moePlacement.js";
import { claimFitsFree, claimFitsFreeByDevice, PROBE_LADDER_MIN_CTX } from "../../../../../shared/probeLadder.js";
import type { SweepItem } from "../../../../../shared/sweep.js";
import type { TestProbeJobPayload } from "../../../../../shared/types.js";
import { classifyFailure, parseGpuBufferReport, parseModelBufferSizes } from "../../bench.js";
import { computeResidentLayers } from "../../benchOutput.js";
import { fetchFillerBlocks } from "../../fillerPrompt.js";
import type { JobControl } from "../../jobControl.js";
import { generationRate } from "../../loadDriver.js";
import { testLoadArgs } from "../../loadPlan.js";
import { log } from "../../log.js";
import { MemoryTrace } from "../../memoryTrace.js";
import {
  completeWithRetries,
  LlamaServerOutputError,
  PROBE_GEN_TOKENS,
  PROBE_PROMPT_TOKENS,
  type ProbeAttemptOutcome,
  probeSucceeded,
  RuntimeServerStartupError,
  spawnRuntimeServer,
  streamedCompletion,
} from "../../runtimeBench.js";
import { captureFreeMemoryBaseline, MemorySampler } from "../../sampler.js";
import { sleep, TICK_INTERVAL_MS, type WorkerServices } from "../services.js";
import { probeStderrTail } from "./describe.js";

export interface ProbeLoadInput {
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

export async function runOneProbeLoad(
  worker: WorkerServices,
  job: JobControl,
  input: ProbeLoadInput
): Promise<ProbeAttemptOutcome> {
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
    // Not on the attempt's row: whether it fits is the answer here, not how fast it was.
    const load = baseline
      ? await testLoadArgs({
          binaryPath: input.serverPath,
          modelPath: input.modelPath,
          item,
          ctx: candidateCtx,
          backend: payload.llama_cpp_backend,
          hardware: worker.hardware,
          before: baseline,
        })
      : { args: [] };
    if (load.note) log.info(`context test at ${candidateCtx}: ${load.note}`);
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
      extraArgs: [...(placed.ot ? ["-ot", placed.ot] : []), ...load.args],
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
    const phased = measureGrowthSpill(
      { ...measuredLoad, atSmallestContext: candidateCtx <= PROBE_LADDER_MIN_CTX },
      anchor
    );
    // Every reading, in the run's log: what the phases were judged on.
    if (readings.length > 0) {
      const phaseOf = (at: number) =>
        at <= readyAtMs ? "load" : at <= workFromMs + 1000 ? "ready" : at <= workToMs + 1000 ? "work" : "after";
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
      placed.ngl > 0 && totalModelLayers != null
        ? { gpu_layers_loaded: placed.ngl, total_model_layers: totalModelLayers }
        : null,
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
