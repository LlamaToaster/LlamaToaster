import { deriveTestType, type SweepItem } from "../../../../shared/sweep.js";
import {
  type IngestResultInput,
  type Backend,
  type TestItemTickInput,
  type TerminalTestItemStatus,
  METHOD_VERSION,
} from "../../../../shared/types.js";
import {
  estimateResidentGpuLayers,
  estimateVramNeededMib,
  isVramDiscrepancy,
  type TensorLayerBreakdown,
} from "../../../../shared/vramEstimate.js";
import {
  runBench,
  matchOffloadLine,
  extractCudaDiagnosticLines,
  classifyFailure,
  parseGpuBufferReport,
  type BenchResult,
  type OffloadResult,
} from "../bench.js";
import {
  computeResidentLayers,
  filterDiagnosticOutput,
  formatItemParams,
  formatDeviceSelection,
  formatOffloadLine,
  formatMemoryLines,
  formatResultsLine,
  formatTtftLine,
  formatSpecDecodeLine,
  logDiagnosticOutput,
  type OffloadDiscrepancy,
  rawJsonSubdir,
} from "../benchOutput.js";
import { JobControl } from "../jobControl.js";
import { joinNotes, testLoadArgs } from "../loadPlan.js";
import { log } from "../log.js";
import { MemorySampler, captureFreeMemoryBaseline, type SampleStats, type FreeMemoryBaseline } from "../sampler.js";
import { runServerBench } from "../serverBench.js";
import { writeRawJson } from "../vps-client.js";
import { resolveVramDiscrepancyAction } from "../vram-policy.js";
import { readNvidiaDriverInfo, type NvidiaDriverInfo } from "../vram.js";
import { TICK_INTERVAL_MS, type WorkerServices } from "./services.js";

// Ticks fire every TICK_INTERVAL_MS but only reach the server -- a worker log
// watcher (pm2 logs, the daily log file) otherwise sees nothing between
// "spawning llama-bench" and process-close, which for a long CPU sweep can be
// tens of minutes of apparent silence. Mirror one tick in HEARTBEAT_EVERY_N
// to the worker's own log so it's visible without querying the API.
const HEARTBEAT_EVERY_N = 10; // 10 * TICK_INTERVAL_MS = 20s
// Fallback only: when a build's llama-bench predates --progress (see
// bench.ts's supportsProgressFlag) there's no structured "model loaded, now
// benchmarking" signal at all (stdout is fully buffered until exit with -o
// json), so the loading->benchmarking transition is inferred from stderr
// going quiet for this long instead. Ignored entirely once a real --progress
// marker line has been seen for the item (see runSweepItem's
// usedProgressMarkers flag) -- a real signal always wins over the heuristic.
const QUIET_PERIOD_MS = 1800;
interface TestSweepItemInput {
  runId: string;
  item: SweepItem;
  repeats: number;
  /** The build's own instruction set (WorkerServices.readCpuIsa), recorded on the rows. */
  cpuIsa: string | null;
  modelPath: string;
  // On-disk byte size of the model at modelPath -- forwarded to
  // finalizeSweepItemResult's VRAM-discrepancy check (see
  // shared/vramEstimate.ts), not used for anything else here.
  modelSizeBytes: number;
  // Real per-tensor weight-byte breakdown -- same forwarding purpose as
  // modelSizeBytes above, see ModelMetadata.tensor_layer_bytes.
  tensorBreakdown: TensorLayerBreakdown | null;
  llamaBenchPath: string;
  backend: Backend;
  // See shared/types.ts's TestConfig.main_gpu -- forwarded to bench.ts's
  // buildArgs unchanged.
  mainGpu?: number;
  timeoutMs: number | undefined;
  url: string;
  rawJsonDir: string;
  // 0 on the first run of this item; >=1 on a policy-driven retry (see
  // SweepItemOutcome.retryForVramFallback). Suffixes the raw JSON dump
  // filename so the retried attempt's transcript doesn't overwrite the
  // first one's, and gates the retry decision in finalization.
  attempt?: number;
  /** Appended to llama-bench's args (the thread sweep's -ot/-C/--cpu-strict). */
  extraArgs?: string[];
}

// Marker lines llama-bench prints to stderr when run with --progress (see
// app/worker/src/bench.ts's supportsProgressFlag) -- e.g.
// "llama-bench: benchmark 1/1: prompt run 2/3". Confirmed against upstream
// llama-bench.cpp; there's no live in-repeat percentage or tokens/sec, only
// these repeat-boundary markers, so live t/s below is derived by timing the
// gap between them rather than read directly.
const PP_RUN_RE = /benchmark\s+\d+\/\d+:\s+prompt run\s+(\d+)\/(\d+)/i;
const TG_RUN_RE = /benchmark\s+\d+\/\d+:\s+generation run\s+(\d+)\/(\d+)/i;
const WARMUP_RE = /benchmark\s+\d+\/\d+:\s+warmup prompt run/i;
const STARTING_RE = /benchmark\s+\d+\/\d+:\s+starting/i;

// Maps a finished BenchResult into a terminal run-item report -- shared by
// both the llama-bench path (runSweepItem) and the llama-server/MTP path
// (runSweepItemViaServer below) since both produce the same BenchResult
// shape and this classification (success vs. OOM vs. plain failure vs.
// user-cancelled, see classifyFailure) doesn't care which process ran.
// `attempt` is 0 on the first run of an item and 1 on its policy-driven
// retry (see SweepItemOutcome.retryForVramFallback) -- it gates the
// retry_once_then_fail decision and annotates the recorded error text.
export async function finalizeSweepItemResult(
  worker: WorkerServices,
  job: JobControl,
  runId: string,
  item: SweepItem,
  label: string,
  processName: string,
  bench: BenchResult,
  stats: SampleStats,
  baseline: FreeMemoryBaseline,
  mainGpu: number | undefined,
  modelSizeBytes: number,
  tensorBreakdown: TensorLayerBreakdown | null,
  attempt = 0,
  repeats = 0,
  // N6 -- the running build's own ISA dispatch, parsed from llama.cpp's
  // startup banner once per binary identity. Recorded on CPU-bound rows so
  // two CPUs running the same build tag are no longer silently comparable.
  cpuIsa: string | null = null
): Promise<SweepItemOutcome> {
  // Read from llama.cpp's own runtime output (see bench.ts's
  // parseOffloadLayers) -- both null when the line was never seen at all
  // (item failed before model load finished, or a build too old to support
  // the required verbosity flag).
  const offload: OffloadResult = bench.offload ?? { main: null, draft: null };
  // llama.cpp's own "offloaded X/Y layers to GPU" line only ever reflects
  // buffer *assignment* -- the ggml scheduler's plan, printed before any
  // buffer is actually allocated -- never confirmed residency (see
  // shared/vramEstimate.ts's top comment). A claimed-full offload can still
  // mean the model never really left system RAM -- Windows can silently
  // back an oversubscribed GPU allocation with host RAM instead of erroring,
  // confirmed on both NVIDIA/CUDA and AMD/Vulkan -- regardless of what
  // llama.cpp's own plan-stage line says.
  // Checked two ways, in order of trust:
  //   1. bench.modelBufferSizes -- llama.cpp's own POST-allocation report of
  //      which backend buffer it actually created for the weights (see
  //      bench.ts's parseModelBufferSizes). Ground truth about the
  //      scheduler's real decision, independent of the external VRAM
  //      sampler entirely -- so it still catches a scheduler-level CPU
  //      fallback even when readGpuMemory's nvidia-smi pid-matching (see
  //      vram.ts, unverified live) missed this process, or a sample landed
  //      at an unlucky moment.
  //   2. The original vram_peak_mib-vs-estimate heuristic -- only reached
  //      when (1) found nothing, i.e. an older llama.cpp build without
  //      -v/-lv 4 support for the buffer-size line, or an item that failed
  //      before tensor loading finished.
  // Neither path runs at all unless there's something real to compare: a
  // positive offload claim (both null/0 on a cpu-backend or -ngl 0 run --
  // nothing to flag). Also skipped whenever item.n_cpu_moe > 0 AND there's no
  // real tensorBreakdown to account for it: a deliberate partial MoE-to-CPU
  // placement *correctly* produces a smaller GPU share than the flat-average
  // estimate expects (that's the whole point of --n-cpu-moe, see
  // shared/sweep.ts's SweepItem.n_cpu_moe) -- without this guard, every
  // legitimate cpu-moe run would false-positive against the exact warning
  // built to catch the opposite problem. A real tensorBreakdown removes the
  // need for the guard entirely, since estimateVramNeededMib's accurate path
  // (see shared/vramEstimate.ts's placeWeightBytes) already subtracts the
  // pinned-CPU expert bytes itself.
  let vramDiscrepancyWarning: string | undefined;
  // Structured sibling of the string below, carrying the same numbers onward
  // to formatOffloadLine (the log's offload line) and each result row's
  // gpu_layers_resident_est -- so a silently-sysmem-backed run shows
  // "claimed 33/33, ~=0 actually resident" everywhere, not just in this
  // warning paragraph.
  let offloadDiscrepancy: OffloadDiscrepancy | undefined;

  // Always-on "actual GPU layers" figure for the base model -- how many of
  // the layers llama.cpp's own "offloaded X/Y" line *claimed* actually landed
  // in a GPU buffer. EXACT whenever this build printed its per-layer
  // "assigned to device" lines (every current build does under -v -- see
  // computeResidentLayers), byte-ratio estimate otherwise. The claim is
  // the scheduler's pre-allocation plan; the assignments/buffer split are
  // where the loader really put the weights, so the two can diverge without
  // any error (a driver too old for the CUDA runtime means zero devices and
  // an exact 0/49; Windows silently backing an overcommitted GPU allocation
  // with system RAM -- confirmed on both NVIDIA/CUDA and AMD/Vulkan -- produces
  // a full "offloaded 33/33" claim with ~0 bytes on the GPU buffer). Computed
  // for every item, not just
  // suspicious ones, so logs/UI/CSV can always show claimed-vs-actual side by
  // side. Null when nothing was claimed or no report was captured.
  const mainResident = computeResidentLayers(offload.main, bench.modelBufferSizes?.main ?? null);
  // Draft-model sibling of mainResident above -- the MTP/draft companion's
  // own claimed-vs-actual, from its own separately-attributed buffer lines
  // (see parseModelBufferSizes). Only meaningful on an MTP item with a
  // separate --model-draft file. No VRAM-sample fallback here: the external
  // sampler attributes its peak to the process as a whole and can't split
  // base vs draft, so llama.cpp's own output is the only honest source.
  const draftResident = computeResidentLayers(offload.draft, bench.modelBufferSizes?.draft ?? null);

  if ((item.n_cpu_moe === 0 || tensorBreakdown != null) && offload.main && offload.main.gpu_layers_loaded > 0) {
    const estimatedMib = estimateVramNeededMib({
      modelSizeBytes,
      totalModelLayers: offload.main.total_model_layers,
      requestedNgl: offload.main.gpu_layers_loaded,
      nCpuMoe: item.n_cpu_moe,
      tensorBreakdown,
    });
    if (estimatedMib != null && bench.modelBufferSizes?.main) {
      const { gpuMib, cpuMib } = bench.modelBufferSizes.main;
      if (isVramDiscrepancy(estimatedMib, gpuMib)) {
        // When llama.cpp's own per-layer assignments are available, say the
        // exact number out loud instead of hiding behind buffer MiB ratios.
        const exactLayers =
          mainResident.exact && mainResident.layers != null
            ? ` -- exactly ${mainResident.layers} of the ${offload.main.gpu_layers_loaded} claimed layers were assigned to the GPU`
            : "";
        vramDiscrepancyWarning =
          `claimed offload ${offload.main.gpu_layers_loaded}/${offload.main.total_model_layers} layers to GPU, ` +
          `but llama.cpp's own allocator put only ~${Math.round(gpuMib)}MiB of model weights on the GPU buffer ` +
          `(~${estimatedMib}MiB expected on GPU; ~${Math.round(cpuMib)}MiB of weights are in system RAM in total, ` +
          `counting any layers -ngl left on the CPU)${exactLayers} -- likely ` +
          `silently running from system RAM (a Windows GPU-memory oversubscription fallback, not CUDA-specific), not actual GPU offload`;
        offloadDiscrepancy = {
          estimatedMib,
          observedMib: Math.round(gpuMib),
          residentEst: mainResident.layers,
          residentExact: mainResident.exact,
          source: "llama_cpp_buffer",
        };
      }
    } else if (
      estimatedMib != null &&
      stats.vram_peak_mib != null &&
      isVramDiscrepancy(estimatedMib, stats.vram_peak_mib)
    ) {
      vramDiscrepancyWarning =
        `claimed offload ${offload.main.gpu_layers_loaded}/${offload.main.total_model_layers} layers to GPU ` +
        `(~${estimatedMib}MiB expected) but observed VRAM peaked at only ${stats.vram_peak_mib}MiB -- likely ` +
        `silently running from system RAM (a Windows GPU-memory oversubscription fallback, not CUDA-specific), not actual GPU offload`;
      const sampled = estimateResidentGpuLayers({
        modelSizeBytes,
        totalModelLayers: offload.main.total_model_layers,
        claimedNgl: offload.main.gpu_layers_loaded,
        observedPeakMib: stats.vram_peak_mib,
        baselineUsedMib:
          baseline.gpu_memory_total_mib != null && baseline.vram_free_before_mib != null
            ? Math.max(0, baseline.gpu_memory_total_mib - baseline.vram_free_before_mib)
            : null,
      });
      // The exact figure, when the layer lines exist, outranks the VRAM-sample
      // estimate even in this branch -- same ground truth as above.
      offloadDiscrepancy =
        mainResident.layers != null
          ? {
              estimatedMib,
              observedMib: stats.vram_peak_mib,
              residentEst: mainResident.layers,
              residentExact: mainResident.exact,
              source: "vram_sample",
            }
          : {
              estimatedMib,
              observedMib: stats.vram_peak_mib,
              residentEst: sampled,
              residentExact: false,
              source: "vram_sample",
            };
    }
  }
  const gpuBuffers = parseGpuBufferReport(bench.stderr);
  if (bench.code === 0 && bench.results.length > 0) {
    // A single sweep item with both n_prompt and n_gen set (and no -pg)
    // produces two rows -- a pp-only row and a tg-only row -- both kept here
    // (previously only bench.results[0] was, silently discarding whichever
    // of pp/tg came second). GPU-memory fields inherit whatever
    // captureFreeMemoryBaseline/MemorySampler already resolved -- both
    // already collapse to null/"unavailable" on the cpu backend via
    // vram.ts's own readGpuMemory short-circuit, so no separate check is
    // needed here.
    // M6's aggregates are derived exactly once per item, here, from the
    // sampler's own buffer -- the server stores them verbatim and never
    // re-derives (one writer per column).
    const results: IngestResultInput[] = bench.results.map((r) => ({
      ...r,
      // Every ingested row is stamped with the methodology that
      // produced it. Rows of different vintages are surfaced together but
      // never averaged together.
      method_version: r.method_version ?? METHOD_VERSION,
      n_depth: r.n_depth ?? item.n_depth ?? 0,
      concurrency: r.concurrency ?? item.concurrency ?? 1,
      gpu_temp_c_max: stats.gpu_temp_c_max,
      gpu_clock_mhz_min: stats.gpu_clock_mhz_min,
      gpu_clock_samples: stats.gpu_clock_samples,
      cpu_isa: cpuIsa,
      ram_peak_mib: stats.ram_peak_mib,
      vram_peak_mib: stats.vram_peak_mib,
      ram_avg_mib: stats.ram_avg_mib,
      vram_avg_mib: stats.vram_avg_mib,
      ram_free_before_mib: baseline.ram_free_before_mib,
      vram_free_before_mib: baseline.vram_free_before_mib,
      system_memory_total_mb: baseline.system_memory_total_mib,
      gpu_memory_total_mb: baseline.gpu_memory_total_mib,
      gpu_memory_total_accuracy: baseline.gpu_memory_total_accuracy,
      gpu_memory_total_source: baseline.gpu_memory_total_source,
      gpu_memory_free_start_accuracy: baseline.vram_free_before_accuracy,
      gpu_memory_free_start_source: baseline.vram_free_before_source,
      gpu_memory_model_avg_accuracy: stats.vram_avg_accuracy,
      gpu_memory_model_avg_source: stats.vram_avg_source,
      gpu_memory_model_peak_accuracy: stats.vram_peak_accuracy,
      gpu_memory_model_peak_source: stats.vram_peak_source,
      // Whole-adapter and per-process VRAM usage (avg+peak share one
      // accuracy/source pair per stream -- see sampler.ts's SampleStats) and
      // whole-system RAM usage. All optional on IngestResultInput, so an
      // always-set null just reads as "this stream couldn't be measured".
      gpu_memory_used_avg_mib: stats.vram_total_used_avg_mib,
      gpu_memory_used_peak_mib: stats.vram_total_used_peak_mib,
      gpu_memory_used_avg_accuracy: stats.vram_total_used_accuracy,
      gpu_memory_used_avg_source: stats.vram_total_used_source,
      gpu_memory_used_peak_accuracy: stats.vram_total_used_accuracy,
      gpu_memory_used_peak_source: stats.vram_total_used_source,
      gpu_memory_process_avg_mib: stats.vram_process_avg_mib,
      gpu_memory_process_peak_mib: stats.vram_process_peak_mib,
      gpu_memory_process_avg_accuracy: stats.vram_process_accuracy,
      gpu_memory_process_avg_source: stats.vram_process_source,
      gpu_memory_process_peak_accuracy: stats.vram_process_accuracy,
      gpu_memory_process_peak_source: stats.vram_process_source,
      ram_total_used_avg_mib: stats.ram_total_avg_mib,
      ram_total_used_peak_mib: stats.ram_total_peak_mib,
      gpu_memory_shared_peak_mib: stats.vram_process_shared_peak_mib,
      gpu_memory_host_pinned_mib: gpuBuffers?.hostPinnedMib ?? null,
      gpu_memory_cpu_mapped_mib: gpuBuffers?.cpuMappedMib ?? null,
      gpu_layers_loaded: offload.main?.gpu_layers_loaded ?? null,
      total_model_layers: offload.main?.total_model_layers ?? null,
      gpu_layers_loaded_draft: offload.draft?.gpu_layers_loaded ?? null,
      total_model_layers_draft: offload.draft?.total_model_layers ?? null,
      // Always set (not only when the discrepancy check fired) -- see
      // shared/types.ts's ResultRow.gpu_layers_resident_est. The UI renders
      // this as the actual-resident figure, yellow-highlighted whenever it
      // disagrees with the claimed gpu_layers_loaded above. Now carries the
      // EXACT per-layer count whenever llama.cpp printed its assignment lines.
      gpu_layers_resident_est: mainResident.layers,
      gpu_layers_resident_est_draft: draftResident.layers,
    }));
    // One structured block per test, covering everything TestDetail.tsx's
    // results table shows for this row (params, actual offload, pp/tg
    // avg+stddev, TTFT estimate, ram/vram free/avg/peak, MTP acceptance rate)
    // plus which engine produced it -- see the format* helpers in benchOutput.ts. This
    // replaces the previous single-line "done: pp=...tok/s ram_peak=..."
    // summary, which dropped most of that detail on the floor.
    const summaryLines = [
      `${label}: TEST SUMMARY -- engine=${processName} status=done`,
      `  params: ${formatItemParams(item)}`,
      `  ${formatOffloadLine(offload, mainResident, draftResident, offloadDiscrepancy)}`,
      `  results: ${formatResultsLine(results)}`,
    ];
    const ttftLine = formatTtftLine(results);
    if (ttftLine) summaryLines.push(`  ${ttftLine}`);
    for (const line of formatMemoryLines(stats, baseline)) summaryLines.push(`  ${line}`);
    const specLine = formatSpecDecodeLine(results);
    if (specLine) summaryLines.push(`  ${specLine}`);
    log.info(summaryLines.join("\n"));
    // bench.warning (previously only ever set by the llama-server/MTP path,
    // e.g. a reading rejected as implausible) and vramDiscrepancyWarning
    // above (either path -- computed once, up front, from data both engines
    // already produce) are combined here into one string -- surfaced via the
    // same `error` field a failed item uses, since recordRunItemTerminal
    // stores it unconditionally regardless of status, and TestDetail.tsx
    // already prefers item.error over the normal detail text for any status.
    // Without this, a "done" item with a silently dropped tg reading (the
    // original MTP bug report) or a silently-not-really-offloaded model (the
    // sysmem-fallback bug report) both looked identical to a clean run.
    const combinedWarning = [bench.warning, vramDiscrepancyWarning].filter(Boolean).join(" | ") || undefined;
    if (combinedWarning) log.warn(`${label} completed with warnings: ${combinedWarning}`);
    // When the VRAM discrepancy fired, surface the root-cause evidence llama.cpp
    // itself printed (device enumeration, allocation failures, the claim line,
    // the per-backend buffer split) directly in the log at warn level, instead
    // of leaving the reader to reopen the raw JSON dump for it -- see bench.ts's
    // extractCudaDiagnosticLines. filterDiagnosticOutput keeps any pathologically
    // long line from dumping prompt/response content into the text log.
    if (vramDiscrepancyWarning) {
      const diagnostics = filterDiagnosticOutput(extractCudaDiagnosticLines(bench.stderr).join("\n"));
      if (diagnostics) {
        log.warn(`${label} llama.cpp stderr diagnostics for the VRAM discrepancy:\n${diagnostics}`);
      }
    }
    // Policy enforcement (shared/types.ts's VramDiscrepancyPolicy): only the
    // unambiguous hard signature -- llama.cpp's own post-allocation buffer
    // report showing ~0 bytes on the GPU (~0 layers resident) against a full
    // claim -- escalates past warn. retry_once deliberately returns BEFORE any
    // terminal report is posted: the caller re-invokes the item fresh and only
    // the final attempt's outcome is ever recorded server-side, so a healed
    // retry looks like a clean single run and a reproduced fallback carries
    // both attempts' context in its error text.
    const hardFallback = offloadDiscrepancy?.source === "llama_cpp_buffer" && offloadDiscrepancy.residentEst === 0;
    const decision = resolveVramDiscrepancyAction(
      worker.vramDiscrepancyPolicy(),
      hardFallback,
      attempt > 0,
      job.vramFallbackPersistent
    );
    if (decision.action === "retry_once") {
      // Exact layer figure when llama.cpp's own assignments say so -- this is
      // the message operators read first when diagnosing, so it should carry
      // the number they asked for, not a ratio.
      const layerFigure =
        offloadDiscrepancy?.residentExact && offloadDiscrepancy.residentEst != null
          ? `${offloadDiscrepancy.residentEst}/${offload.main?.gpu_layers_loaded} layers`
          : `~${offloadDiscrepancy?.observedMib}MiB`;
      log.warn(
        `${label}: claimed offload provably never landed on the GPU (${layerFigure} actually on the ` +
          `GPU) with a clean exit -- re-running this item once ` +
          `(vram_discrepancy_policy=retry_once_then_fail). Nothing recorded from this attempt.`
      );
      return { status: "failed", retryForVramFallback: true };
    }
    if (decision.action === "fail_item") {
      const policyNote =
        `item marked failed without recording results (vram_discrepancy_policy=${worker.vramDiscrepancyPolicy()}` +
        `${attempt > 0 ? ", fallback reproduced on retry" : ""}` +
        `${job.vramFallbackPersistent ? ", persistent in this run" : ""})`;
      const failError = [combinedWarning, policyNote].filter(Boolean).join(" -- ");
      log.error(`${label} failed by VRAM-discrepancy policy: ${failError}`);
      if (attempt > 0 && !job.vramFallbackPersistent) {
        job.vramFallbackPersistent = true;
        log.warn(
          `${label}: VRAM fallback reproduced across a retry -- later items in this run will fail immediately instead of each paying their own retry`
        );
      }
      await worker.safeItemTerminal(runId, item.idx, {
        status: "failed",
        error: failError,
        ram_peak_mib: stats.ram_peak_mib,
        vram_peak_mib: stats.vram_peak_mib,
        ram_avg_mib: stats.ram_avg_mib,
        vram_avg_mib: stats.vram_avg_mib,
      });
      return { status: "failed" };
    }
    await worker.safeItemTerminal(runId, item.idx, {
      status: "done",
      error: combinedWarning,
      ram_peak_mib: stats.ram_peak_mib,
      vram_peak_mib: stats.vram_peak_mib,
      ram_avg_mib: stats.ram_avg_mib,
      vram_avg_mib: stats.vram_avg_mib,
      results,
      // Tier-2 backend_device_name upgrade (see shared/types.ts's
      // Test.backend_device_name) -- undefined on the llama-server/MTP path,
      // which never sets bench.gpu_info (confirmed live: llama-server prints
      // no device-enumeration line at any verbosity), so this naturally
      // no-ops there without any extra branching. Only applied when this run
      // didn't pin a specific mainGpu: llama-bench's own gpu_info lists
      // *every* device this backend can see (confirmed live -- it's built
      // from the backend's full device enumeration, not what -sm none -mg
      // actually restricted compute to), which is the right thing to show
      // for an auto/split-across-all-GPUs run but would silently reintroduce
      // the "picked one GPU, display shows several" bug this run explicitly
      // avoided by pinning one -- the already-correct single-device Tier-1
      // name (see shared/types.ts's Test.backend_device_name) stays authoritative in that case.
      backend_device_name: mainGpu == null ? bench.gpu_info : undefined,
    });
    return { status: "done" };
  }
  // A user-requested stop kills this exact process (SIGKILL, via the
  // heartbeat's cancel_job_ids control) -- report it as "cancelled", not a
  // genuine failure, so it doesn't read as something having gone wrong.
  const status: TerminalTestItemStatus = job.stopped ? "cancelled" : classifyFailure(bench);
  const errorMessage = job.stopped
    ? "cancelled by user"
    : bench.code === 0
      ? `${processName} exited cleanly but produced no parseable result`
      : bench.stderr || `${processName} exited with code ${bench.code}`;
  const failureLines = [
    `${label}: TEST SUMMARY -- engine=${processName} status=${status}`,
    `  params: ${formatItemParams(item)}`,
    `  ${formatOffloadLine(offload, mainResident, draftResident)}`,
    ...formatMemoryLines(stats, baseline).map((line) => `  ${line}`),
    `  error (code ${bench.code}, signal ${bench.signal ?? "none"}): ${errorMessage}`,
  ];
  // A watchdog timeout isn't a crash or a bad config -- it's the worker's own
  // idle budget running out, quite possibly on an item that was still making
  // fine progress (see bench.ts's classifyFailure). Logged at warn, not
  // error, so it doesn't read as something having gone wrong the way a real
  // failure does.
  if (status === "failed_timeout") {
    log.warn(failureLines.join("\n"));
  } else {
    log.error(failureLines.join("\n"));
  }
  await worker.safeItemTerminal(runId, item.idx, {
    status,
    error: errorMessage,
    ram_peak_mib: stats.ram_peak_mib,
    vram_peak_mib: stats.vram_peak_mib,
    ram_avg_mib: stats.ram_avg_mib,
    vram_avg_mib: stats.vram_avg_mib,
  });
  return { status };
}

// nvidia-smi's driver/CUDA-version banner (see vram.ts's readNvidiaDriverInfo),
// fetched once per worker process and reused for every item-start log line --
// the installed driver can't meaningfully change underneath a running worker,
// and re-spawning nvidia-smi per item would just repay its cold-start cost for
// an identical answer. Null (also cached, so a transient failure doesn't
// retry-spawn on every item) on a non-NVIDIA worker.
let nvidiaDriverInfoPromise: Promise<NvidiaDriverInfo | null> | null = null;

function getNvidiaDriverInfo(): Promise<NvidiaDriverInfo | null> {
  if (!nvidiaDriverInfoPromise) nvidiaDriverInfoPromise = readNvidiaDriverInfo();
  return nvidiaDriverInfoPromise;
}

// What runSweepItem/runSweepItemViaServer resolve to -- status as before,
// plus a retry signal that only ever appears when finalizeSweepItemResult
// decided (per vramDiscrepancyPolicy) that this item must be re-run ONCE and
// deliberately posted no terminal report yet. The caller re-invokes with
// attempt=1 and tallies whatever comes back.
interface SweepItemOutcome {
  status: TerminalTestItemStatus;
  retryForVramFallback?: true;
}

// Runs exactly one sweep combination as its own llama-bench process, reports
// its progress live, and always resolves (never throws) regardless of
// outcome -- so the caller's loop over every item in the sweep can continue
// unconditionally instead of one bad combination aborting the rest.
export async function runSweepItem(
  worker: WorkerServices,
  job: JobControl,
  input: TestSweepItemInput
): Promise<SweepItemOutcome> {
  const { runId, item, backend } = input;
  const label = `run ${runId} item ${item.idx}`;
  const itemStartedAt = Date.now();
  const attempt = input.attempt ?? 0;

  const testType = deriveTestType(item.n_prompt, item.n_gen);
  const benchmarkingPhase: TestItemTickInput["status"] =
    testType === "pp" ? "processing" : testType === "tg" ? "generating" : "benchmarking";

  log.info(
    `${label}: starting test -- engine=llama-bench params: ${formatItemParams(item)}` +
      (attempt > 0 ? ` [retry ${attempt}]` : "")
  );
  log.info(`${label}: device: ${formatDeviceSelection(worker.hardware, backend, input.mainGpu)}`);
  const baseline = await captureFreeMemoryBaseline(backend);
  log.info(
    `${label}: free memory before start: ram=${baseline.ram_free_before_mib}MiB` +
      (baseline.vram_free_before_mib != null ? ` vram=${baseline.vram_free_before_mib}MiB` : "")
  );
  if (backend === "cuda") {
    const drv = await getNvidiaDriverInfo();
    if (drv) log.info(`${label}: nvidia driver ${drv.driverVersion} (max CUDA ${drv.cudaVersion})`);
  }
  worker.sendTick(runId, item.idx, {
    status: "loading",
    ram_free_before_mib: baseline.ram_free_before_mib,
    vram_free_before_mib: baseline.vram_free_before_mib,
  });

  const sampler = new MemorySampler();
  let phase: TestItemTickInput["status"] = "loading";
  let detail: string | undefined;
  let lastStderrAt = Date.now();
  let sawStderr = false;
  let tickTimer: NodeJS.Timeout | null = null;
  // Once a real --progress marker line has been seen, the quiet-period
  // fallback below is disabled for the rest of this item -- a real signal
  // always wins over the heuristic that exists only to cover builds without
  // --progress support.
  let usedProgressMarkers = false;
  let liveTps: number | undefined;
  let lastRepMarker: { kind: "pp" | "tg"; rep: number; at: number } | null = null;
  // Logged once, live, the first time llama-bench's own "offloaded X/Y
  // layers to GPU" line streams by (see matchOffloadLine) -- right when
  // model loading finishes, well before the first benchmark repeat, so
  // offload is visible without waiting for the item's TEST SUMMARY at the
  // very end.
  let loggedLiveOffload = false;

  try {
    const load = await testLoadArgs({
      binaryPath: input.llamaBenchPath,
      modelPath: input.modelPath,
      item,
      ctx: item.n_prompt + item.n_gen + (item.n_depth ?? 0),
      backend,
      hardware: worker.hardware,
      before: baseline,
    });
    const measured = await runBench({
      modelPath: input.modelPath,
      item,
      repeats: input.repeats,
      llamaBenchPath: input.llamaBenchPath,
      backend,
      mainGpu: input.mainGpu,
      timeoutMs: input.timeoutMs,
      extraArgs: [...(input.extraArgs ?? []), ...load.args],
      onSpawn: (proc) => {
        job.attach(proc);
        sampler.start(proc.pid, backend, TICK_INTERVAL_MS);
        let tickCount = 0;
        tickTimer = setInterval(() => {
          if (!usedProgressMarkers && phase === "loading" && sawStderr && Date.now() - lastStderrAt > QUIET_PERIOD_MS) {
            phase = benchmarkingPhase;
            detail = undefined;
            log.debug(
              `${label}: stderr quiet for ${QUIET_PERIOD_MS}ms, moving to ${phase} (no --progress marker seen)`
            );
          }
          const current = sampler.current;
          tickCount++;
          // Only mirrored to the info log while still loading -- once
          // repeats start, each one already logs its own speed+memory line
          // below (see the PP_RUN_RE/TG_RUN_RE handling), so a heartbeat on
          // top of that would just repeat the same info every ~20s for the
          // rest of the item. Loading has no repeat markers at all, so this
          // remains the only visibility into a long model load.
          if (tickCount % HEARTBEAT_EVERY_N === 0 && phase === "loading") {
            const elapsedS = Math.round((Date.now() - itemStartedAt) / 1000);
            log.info(
              `${label}: loading${detail ? ` (${detail})` : ""} ram=${current.ram_mib ?? "?"}MiB` +
                `${current.vram_mib != null ? ` vram=${current.vram_mib}MiB` : ""} elapsed=${elapsedS}s`
            );
          }
          worker.sendTick(runId, item.idx, {
            status: phase,
            detail,
            ram_mib: current.ram_mib,
            vram_mib: current.vram_mib,
            live_tps: liveTps ?? null,
          });
        }, TICK_INTERVAL_MS);
      },
      onStderrLine: (line) => {
        sawStderr = true;
        lastStderrAt = Date.now();

        if (!loggedLiveOffload) {
          const offloadHit = matchOffloadLine(line);
          if (offloadHit) {
            loggedLiveOffload = true;
            // "(claimed)" -- llama.cpp's line reflects buffer assignment only,
            // never actual VRAM residency; whether that claim held is verified
            // against the sampler's telemetry and reported in this item's TEST
            // SUMMARY (see formatOffloadLine's discrepancy note there).
            log.info(
              `${label}: offload: main=${offloadHit.gpu_layers_loaded}/${offloadHit.total_model_layers} (claimed)`
            );
          }
        }

        const ppMatch = PP_RUN_RE.exec(line);
        const tgMatch = TG_RUN_RE.exec(line);
        if (ppMatch || tgMatch) {
          usedProgressMarkers = true;
          const kind: "pp" | "tg" = ppMatch ? "pp" : "tg";
          const match = (ppMatch ?? tgMatch)!;
          const rep = Number(match[1]);
          const reps = Number(match[2]);
          const now = Date.now();
          if (lastRepMarker && lastRepMarker.kind === kind) {
            const elapsedS = (now - lastRepMarker.at) / 1000;
            const tokens = kind === "pp" ? item.n_prompt : item.n_gen;
            if (elapsedS > 0 && tokens > 0) liveTps = tokens / elapsedS;
          } else {
            // Phase just changed (pp -> tg) or this is the very first marker
            // -- without this, the old phase's liveTps value would otherwise
            // keep being reported for a tick or two under the *new* phase's
            // label (a stale pp reading shown as if it were tg) until a
            // same-phase gap is actually measured again.
            liveTps = undefined;
          }
          lastRepMarker = { kind, rep, at: now };
          phase = kind === "pp" ? "processing" : "generating";
          sampler.pauseVramNow();
          detail = `run ${rep}/${reps}`;
          const tpsSuffix = liveTps != null ? ` (${liveTps.toFixed(1)} t/s measured last repeat)` : "";
          const current = sampler.current;
          const memSuffix = ` ram=${current.ram_mib}MiB${current.vram_mib != null ? ` vram=${current.vram_mib}MiB` : ""}`;
          log.info(`${label}: ${phase} run ${rep}/${reps}${tpsSuffix}${memSuffix}`);
          return;
        }

        if (WARMUP_RE.test(line) || STARTING_RE.test(line)) {
          usedProgressMarkers = true;
          const isWarmup = WARMUP_RE.test(line);
          phase = "loading";
          sampler.resumeVram();
          detail = isWarmup ? "warmup" : undefined;
          log.info(`${label}: ${isWarmup ? "warmup prompt run" : "starting"}`);
          return;
        }

        // Fallback for builds without --progress support: surface real
        // loading-phase detail (model size, tensor load progress, whatever
        // this build actually prints) verbatim while it's still available,
        // same idea as a model-loading progress readout in an LLM chat
        // client. Only used pre-marker -- once usedProgressMarkers flips on,
        // unrecognized lines are ignored rather than overwriting detail.
        if (phase === "loading" && !usedProgressMarkers) detail = line.slice(0, 200);
      },
      log,
    });
    const bench = { ...measured, warning: joinNotes(measured.warning, load.note) };
    if (tickTimer) clearInterval(tickTimer);
    job.detach();
    const stats = sampler.stop();
    const outcome = bench.code === 0 && bench.results.length > 0 ? "ok" : "failed";
    const rawJsonPath = writeRawJson(
      rawJsonSubdir(input.rawJsonDir, outcome),
      `${runId}-${item.idx}${attempt > 0 ? `-retry${attempt}` : ""}`,
      {
        stdout: bench.stdout,
        stderr: bench.stderr,
      }
    );
    logDiagnosticOutput(label, "llama-bench", bench.stderr);
    const result = await finalizeSweepItemResult(
      worker,
      job,
      runId,
      item,
      label,
      "llama-bench",
      bench,
      stats,
      baseline,
      input.mainGpu,
      input.modelSizeBytes,
      input.tensorBreakdown,
      attempt,
      input.repeats,
      input.cpuIsa
    );
    // Printed last (after the TEST SUMMARY block above, whatever this item's
    // outcome) so anyone reading the log -- including a stopped/cancelled
    // item, which still reaches this same path -- has the exact file with
    // this test's full raw stdout/stderr one line away, instead of having to
    // scroll back through the (now-collapsed, but still not everything)
    // console output above to reconstruct it.
    log.info(`${label}: debug log: ${rawJsonPath}`);
    return result;
  } catch (err) {
    if (tickTimer) clearInterval(tickTimer);
    job.detach();
    const stats = sampler.stop();
    const message = err instanceof Error ? err.message : String(err);
    const end = job.unfinished("failed", message);
    log.error(
      `${label}: TEST SUMMARY -- engine=llama-bench status=${end.status}\n  params: ${formatItemParams(item)}\n  error: ${message}`
    );
    await worker.safeItemTerminal(runId, item.idx, {
      ...end,
      ram_peak_mib: stats.ram_peak_mib,
      vram_peak_mib: stats.vram_peak_mib,
      ram_avg_mib: stats.ram_avg_mib,
      vram_avg_mib: stats.vram_avg_mib,
    });
    return { status: end.status };
  }
}

interface TestSweepItemViaServerInput {
  runId: string;
  item: SweepItem;
  repeats: number;
  /** The build's own instruction set (WorkerServices.readCpuIsa), recorded on the rows. */
  cpuIsa: string | null;
  modelPath: string;
  // See TestSweepItemInput.modelSizeBytes above -- same purpose.
  modelSizeBytes: number;
  // See TestSweepItemInput.tensorBreakdown above -- same purpose.
  tensorBreakdown: TensorLayerBreakdown | null;
  mtpModelPath: string | undefined;
  llamaServerPath: string;
  port: number;
  backend: Backend;
  // See shared/types.ts's TestConfig.main_gpu -- forwarded to serverBench/args.ts's
  // buildArgs unchanged.
  mainGpu?: number;
  timeoutMs: number | undefined;
  rawJsonDir: string;
  // See TestSweepItemInput.attempt above.
  attempt?: number;
}

// MTP-benchmarking sibling of runSweepItem above: same outer shape (baseline
// capture, memory sampling, raw output dump, shared finalization, always
// resolves rather than throwing), but drives llama-server over HTTP via
// app/worker/src/serverBench.ts instead of spawning llama-bench, since
// llama-bench has no MTP/speculative-decoding support at all. Progress
// reporting is simpler here: serverBench.ts drives its own repeat loop
// directly, so ticks come from a plain callback rather than regex-scraped
// subprocess stderr.
export async function runSweepItemViaServer(
  worker: WorkerServices,
  job: JobControl,
  input: TestSweepItemViaServerInput
): Promise<SweepItemOutcome> {
  const { runId, item, backend } = input;
  const label = `run ${runId} item ${item.idx} (mtp)`;
  const attempt = input.attempt ?? 0;

  log.info(
    `${label}: starting test -- engine=llama-server params: ${formatItemParams(item)}` +
      (attempt > 0 ? ` [retry ${attempt}]` : "")
  );
  log.info(`${label}: device: ${formatDeviceSelection(worker.hardware, backend, input.mainGpu)}`);
  const baseline = await captureFreeMemoryBaseline(backend);
  log.info(
    `${label}: free memory before start: ram=${baseline.ram_free_before_mib}MiB` +
      (baseline.vram_free_before_mib != null ? ` vram=${baseline.vram_free_before_mib}MiB` : "")
  );
  if (backend === "cuda") {
    const drv = await getNvidiaDriverInfo();
    if (drv) log.info(`${label}: nvidia driver ${drv.driverVersion} (max CUDA ${drv.cudaVersion})`);
  }
  worker.sendTick(runId, item.idx, {
    status: "loading",
    ram_free_before_mib: baseline.ram_free_before_mib,
    vram_free_before_mib: baseline.vram_free_before_mib,
  });

  const sampler = new MemorySampler();
  let sensorWindowOpen = false;
  try {
    const load = await testLoadArgs({
      binaryPath: input.llamaServerPath,
      modelPath: input.modelPath,
      item,
      ctx: item.n_prompt + item.n_gen,
      backend,
      hardware: worker.hardware,
      before: baseline,
    });
    const measured = await runServerBench({
      modelPath: input.modelPath,
      mtpModelPath: input.mtpModelPath,
      item,
      repeats: input.repeats,
      llamaServerPath: input.llamaServerPath,
      port: input.port,
      mainGpu: input.mainGpu,
      extraArgs: load.args,
      timeoutMs: input.timeoutMs,
      onSpawn: (proc) => {
        job.attach(proc);
        sampler.start(proc.pid, backend, TICK_INTERVAL_MS);
      },
      beforeStop: () => sampler.readAfterTimedWork(),
      onProgress: (phase, detail, liveTps) => {
        // M6's detection window is the TIMED work, not the spawn: a server
        // item brackets sampling from its first timed request onward, since
        // model-load idle clocks inside the sampled span would otherwise mask
        // or fabricate a sag. (llama-bench items approximate with the whole
        // item -- their repeats are binary-internal.)
        if (phase !== "loading" && !sensorWindowOpen) {
          sensorWindowOpen = true;
          sampler.pauseVramNow();
          sampler.openSensorWindow();
        }
        const current = sampler.current;
        const memSuffix = ` ram=${current.ram_mib}MiB${current.vram_mib != null ? ` vram=${current.vram_mib}MiB` : ""}`;
        log.info(`${label}: ${phase} (${detail})${liveTps != null ? ` (${liveTps.toFixed(1)} t/s)` : ""}${memSuffix}`);
        worker.sendTick(runId, item.idx, {
          status: phase,
          detail,
          ram_mib: current.ram_mib,
          vram_mib: current.vram_mib,
          live_tps: liveTps ?? null,
        });
      },
      log,
    });
    const bench = { ...measured, warning: joinNotes(measured.warning, load.note) };
    job.detach();
    const stats = sampler.stop();
    const outcome = bench.code === 0 && bench.results.length > 0 ? "ok" : "failed";
    const rawJsonPath = writeRawJson(
      rawJsonSubdir(input.rawJsonDir, outcome),
      `${runId}-${item.idx}${attempt > 0 ? `-retry${attempt}` : ""}`,
      {
        stdout: bench.stdout,
        stderr: bench.stderr,
      }
    );
    logDiagnosticOutput(label, "llama-server", bench.stderr);
    const result = await finalizeSweepItemResult(
      worker,
      job,
      runId,
      item,
      label,
      "llama-server",
      bench,
      stats,
      baseline,
      input.mainGpu,
      input.modelSizeBytes,
      input.tensorBreakdown,
      attempt,
      input.repeats,
      input.cpuIsa
    );
    // See runSweepItem's identical line above -- same reasoning, same
    // "always printed last, cancelled included" behavior.
    log.info(`${label}: debug log: ${rawJsonPath}`);
    return result;
  } catch (err) {
    job.detach();
    const stats = sampler.stop();
    const message = err instanceof Error ? err.message : String(err);
    const end = job.unfinished("failed", message);
    log.error(
      `${label}: TEST SUMMARY -- engine=llama-server status=${end.status}\n  params: ${formatItemParams(item)}\n  error: ${message}`
    );
    await worker.safeItemTerminal(runId, item.idx, {
      ...end,
      ram_peak_mib: stats.ram_peak_mib,
      vram_peak_mib: stats.vram_peak_mib,
      ram_avg_mib: stats.ram_avg_mib,
      vram_avg_mib: stats.vram_avg_mib,
    });
    return { status: end.status };
  }
}
