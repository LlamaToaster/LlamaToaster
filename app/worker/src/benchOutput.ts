import { join } from "node:path";
import type { SweepItem } from "../../../shared/sweep.js";
import {
  backendVisibleGpus,
  type Model,
  type IngestResultInput,
  type Backend,
  type TerminalTestItemStatus,
  type HardwareInfo,
} from "../../../shared/types.js";
import { estimateResidentGpuLayersFromBufferSizes } from "../../../shared/vramEstimate.js";
import type { OffloadResult, OffloadInfo, ModelBufferSizes } from "./bench.js";
import type { WorkerServices, ActiveBuild } from "./jobs/services.js";
import { getInstalledBuild } from "./llama-builds.js";
import { log } from "./log.js";
import type { SampleStats, FreeMemoryBaseline } from "./sampler.js";

// Exact-vs-estimated actual-residency figure for one model.
//   layers: how many of llama.cpp's claimed GPU layers are really on the GPU
//   exact:  true when `layers` was counted from llama.cpp's own per-layer
//           "assigned to device" lines (ground truth); false when it's the
//           proportional byte-ratio estimate from shared/vramEstimate.ts
export interface ResidentLayers {
  layers: number | null;
  exact: boolean;
}

// The always-on "how many of the claimed layers actually landed in a GPU
// buffer" figure for one model. Two tiers, best available first:
//   1. EXACT -- counted from llama.cpp's own per-layer "assigned to device"
//      DEBUG lines (bench.ts's parseModelBufferSizes now carries it as
//      gpu_layers_exact). llama-bench always emits these under its own -v;
//      both llama-server paths (serverBench.ts's MTP path and loadDriver.ts's
//      probe/{engine:"server"} path) now run at --verbosity 5 specifically to
//      get them too (see those files' buildArgs). This is where the
//      MX150-class "claimed 49/49, driver never saw a CUDA device" case
//      resolves to an exact 0 instead of a guess.
//   2. Byte-ratio estimate -- proportional split of the post-allocation
//      "model buffer size" lines (shared/vramEstimate.ts's
//      estimateResidentGpuLayersFromBufferSizes), for builds too old to print
//      layer assignments.
// Null layers when there's nothing to compute against: no claim at all
// (ngl=0 / cpu backend), or no buffer report captured.
export function computeResidentLayers(
  info: OffloadInfo | null | undefined,
  buffers: ModelBufferSizes | null,
  // The N2 probe's own "resident" column (ProbeAttempts.tsx) dropped the
  // byte-ratio tier entirely -- a coarse guess sitting next to real measured
  // columns (VRAM peak, shared) read as a fact, and every probe load now runs
  // at verbosity 5 anyway (see above), so tier 2 firing there would mean the
  // exact tier failed to parse rather than an old build being probed. true
  // makes that failure surface as "--" instead of a silently-approximate
  // number. The sweep path's own callers leave this false: an older/unusual
  // llama-bench build with no -v support is still worth an estimate there.
  exactOnly = false
): ResidentLayers {
  if (!info || info.gpu_layers_loaded <= 0 || !buffers) return { layers: null, exact: false };
  if (buffers.gpu_layers_exact != null) {
    // Defensive clamp -- the loader can't have put more layers on the GPU
    // than it claimed to offload in the first place.
    return { layers: Math.min(buffers.gpu_layers_exact, info.gpu_layers_loaded), exact: true };
  }
  if (exactOnly) return { layers: null, exact: false };
  return {
    layers: estimateResidentGpuLayersFromBufferSizes(
      info.gpu_layers_loaded,
      info.total_model_layers,
      buffers.gpuMib,
      buffers.cpuMib
    ),
    exact: false,
  };
}

// llama.cpp's own diagnostic stderr (device detection, model metadata,
// hundreds of per-tensor "loading tensor blk.N...." lines, timing breakdown)
// is always saved in full to the per-item raw JSON dump (vps-client.ts's writeRawJson)
// regardless of log level, so nothing is lost by keeping it out of the
// worker's own info-level text log -- confirmed live that mirroring it there
// unfiltered (the previous behavior) buried the structured
// params/offload/per-run/summary lines this file now logs for every test
// (see formatItemParams and friends above) under tens of thousands of
// characters of tensor-by-tensor noise for a single MTP item alone.
// logDiagnosticOutput below still mirrors it into the log file, just at
// debug level (see LOG_LEVEL) so it's there on demand for troubleshooting
// without being what a normal `pm2 logs`/daily-log read has to scroll past.
// Filtered defensively regardless of level: both llama-server paths (the MTP
// path in serverBench/args.ts's buildArgs, and the {engine:"server"} path in
// loadDriver.ts's buildServerArgs) now run at the max level 5 ("debug")
// rather than 4 ("trace"), specifically to also get the per-layer "assigned
// to device" lines bench/loadReport.ts's LAYER_DEVICE_LINE_RE reads for an exact
// resident-GPU-layer count -- a byte-ratio guess at level 4. The tradeoff
// is level 5's own per-token/per-draft-candidate trace, which bench.ts's
// appendBoundedOutput now caps at the live-capture stage so it can't grow
// the per-item raw JSON dump unbounded. That extra verbosity is also why a
// request/response body -- including this app's own synthetic filler-token
// prompts and the model's generated text -- could plausibly appear verbatim
// in a line at this level. Genuine llama.cpp diagnostic lines are short,
// structured, human-authored strings; a dumped prompt/response array or
// generated-text blob is not, so any line past a generous length threshold
// is elided rather than printed in full -- this trades away logging an
// unusually long *legitimate* diagnostic line (none observed live against
// either binary) for never printing raw prompt/reply content into the log.
const MAX_LOGGED_LINE_CHARS = 300;

export function filterDiagnosticOutput(stderr: string): string {
  return stderr
    .split("\n")
    .map((line) =>
      line.length > MAX_LOGGED_LINE_CHARS
        ? `${line.slice(0, MAX_LOGGED_LINE_CHARS)} ...[${
            line.length - MAX_LOGGED_LINE_CHARS
          } more chars elided -- see the raw JSON dump for the full line]`
        : line
    )
    .filter((line) => line.trim().length > 0)
    .join("\n");
}

// "model (4.0 GB)" / "model (1024 MB shared)" for a HardwareInfo.gpu entry --
// used only in log output (see the startup GPU: line and formatDeviceSelection
// below), never in backend_device_name itself, which stays just the plain
// name since that's what feeds TestDetail.tsx's "<name> (<backend>)" label.
export function formatGpuEntry(g: {
  model: string;
  vendor: string;
  vram_mb?: number | null;
  vram_dynamic?: boolean;
}): string {
  const name = g.model || g.vendor || "unknown";
  if (g.vram_mb == null) return name;
  const vram = g.vram_mb >= 1024 ? `${(g.vram_mb / 1024).toFixed(1)} GB` : `${g.vram_mb} MB`;
  return `${name} (${vram}${g.vram_dynamic ? " shared" : ""})`;
}

// Where writeRawJson (app/worker/src/vps-client.ts) actually lands a given raw
// dump -- bucketed by outcome so process/rawJson.ts's pruneRawJson can apply a different
// retention window to each without needing to ask the server "was this item
// a failure" after the fact (the worker keeps no local run history otherwise).
export function rawJsonSubdir(rawJsonDir: string, outcome: "ok" | "failed"): string {
  return join(rawJsonDir, outcome);
}

// One-time banner written to a run's own dedicated log file (see
// setRunLogFile/runLogFilePath) the moment it starts -- everything needed to
// make sense of the rest of that file without cross-referencing this
// worker's shared daily log: exactly which llama.cpp build/backend ran it,
// what hardware/OS it ran on, and how big the sweep is. Mirrors the
// OS/CPU/RAM/GPU lines this file already logs once at process startup (see
// detectedHardware there), just scoped to this one run instead of the
// worker's whole lifetime.
const RUN_LOG_RULE = "=".repeat(70);

export function formatRunLogHeader(
  machine: Pick<WorkerServices, "workerName" | "buildsDir" | "hardware">,
  runId: string,
  model: Model,
  mtpModel: Model | undefined,
  build: Pick<ActiveBuild, "tag">,
  runBackend: Backend,
  itemCount: number,
  repeats: number
): string {
  const installed = getInstalledBuild(machine.buildsDir, build.tag);
  const buildLine = installed ? `${build.tag} (${installed.asset_name})` : build.tag;
  const gpuLine =
    machine.hardware.gpu.length > 0 ? machine.hardware.gpu.map((g) => formatGpuEntry(g)).join(", ") : "none detected";
  const ramLine =
    machine.hardware.mem_total_bytes != null
      ? `${Math.round(machine.hardware.mem_total_bytes / (1024 * 1024))}MiB`
      : "unavailable";
  const lines = [
    RUN_LOG_RULE,
    " LlamaToaster run log",
    `  run:         ${runId}`,
    `  worker:      ${machine.workerName}`,
    `  started:     ${new Date().toISOString()}`,
    `  llama.cpp:   ${buildLine} (backend=${runBackend})`,
    `  os:          ${machine.hardware.platform} (${machine.hardware.arch})`,
    `  cpu:         ${machine.hardware.cpu.brand || machine.hardware.cpu.manufacturer || "unknown"}${
      machine.hardware.cpu.cores ? ` (${machine.hardware.cpu.cores} threads)` : ""
    }`,
    `  ram:         ${ramLine}`,
    `  gpu:         ${gpuLine}`,
    `  model:       ${model.filename}`,
    ...(mtpModel ? [`  mtp model:   ${mtpModel.filename}`] : []),
    `  tests:       ${itemCount} sweep combination(s)`,
    `  repeats:     ${repeats} per test`,
    `  total runs:  ${itemCount * repeats} (tests x repeats)`,
    RUN_LOG_RULE,
  ];
  return lines.join("\n");
}

// Closing block for a run's dedicated log file -- "tests" tallies each
// sweep combination's own outcome (the real unit of success/failure: a
// single llama-bench/llama-server process covers all of that test's
// repeats and either produces a usable result or doesn't), "runs" scales
// that up by the configured repeat count for a figure in the vocabulary the
// rest of this app uses for -r (see TestDetail.tsx's own "runs means
// repeats" comment) -- a done test's repeats all completed, a failed one's
// produced nothing usable, and a cancelled one's never started at all.
export function formatRunLogFooter(
  runId: string,
  itemCount: number,
  repeats: number,
  statusCounts: Partial<Record<TerminalTestItemStatus, number>>,
  stoppedEarly: boolean
): string {
  const done = statusCounts.done ?? 0;
  const failed = (statusCounts.failed ?? 0) + (statusCounts.failed_oom ?? 0);
  const cancelled = statusCounts.cancelled ?? 0;
  const endReason = stoppedEarly
    ? "stopped early -- cancelled by user before every test ran"
    : `performed all ${itemCount} test(s)`;
  const lines = [
    RUN_LOG_RULE,
    ` RUN SUMMARY -- run ${runId}`,
    `  finished:               ${new Date().toISOString()}`,
    `  tests:                  ${itemCount} total -- done=${done} failed=${failed} cancelled=${cancelled}`,
    `  runs (tests x repeats): completed=${done * repeats} failed=${failed * repeats} not run=${
      cancelled * repeats
    } (of ${itemCount * repeats} total)`,
    `  end reason:             ${endReason}`,
    RUN_LOG_RULE,
  ];
  return lines.join("\n");
}

// One line per sweep item's actual parameters, used both when a test starts
// (before anything is known about the run yet) and in its end-of-test
// summary -- the same string either way, so a log reader can match the two
// up at a glance. ngld is only meaningful for an "on" mtp item (see
// shared/sweep.ts's SweepItem doc comment), so it's omitted otherwise rather
// than printing a value nobody asked for and nothing used.
export function formatItemParams(item: SweepItem): string {
  const base =
    `n_prompt=${item.n_prompt} n_gen=${item.n_gen} threads=${item.threads} ngl=${item.n_gpu_layers} ` +
    `batch=${item.batch_size} ubatch=${item.ubatch_size} ctk=${item.cache_type_k} ctv=${item.cache_type_v} ` +
    `fa=${item.flash_attn} mtp=${item.mtp}`;
  return item.mtp === "on" ? `${base} ngld=${item.n_gpu_layers_draft}` : base;
}

// Logged once per item at test start (see runSweepItem/runSweepItemViaServer
// below) so which physical GPU a run is actually targeting is visible
// immediately, without waiting for llama-bench's own end-of-item JSON (Tier-2
// backend_device_name, only available on the llama-bench path anyway -- see
// bench.ts's gpu_info doc comment) or the client's display, which may itself
// still be showing the Tier-1 estimate. Flags an out-of-range mainGpu
// explicitly (rather than letting -mg fail silently downstream in
// llama-bench/llama-server) since that's exactly the failure mode a raw,
// unfiltered hardware.gpu index used to produce -- see shared/types.ts's
// backendVisibleGpus.
// backend is a parameter (not read from the module-level const) so a
// backend-override job (see executeBenchmarkJob's effectiveBackend) logs its
// actual one-off backend here, not this worker's unrelated persisted
// default.
export function formatDeviceSelection(hardware: HardwareInfo, backend: Backend, mainGpu: number | undefined): string {
  const visible = backendVisibleGpus(hardware.gpu, backend);
  if (mainGpu == null) {
    return visible.length > 0
      ? `auto -- split across all ${backend}-visible GPU(s): ${visible.map((g: { model: string; vendor: string; vram_mb?: number | null; vram_dynamic?: boolean }) => formatGpuEntry(g)).join(", ")}`
      : `auto (no ${backend}-visible GPU detected)`;
  }
  const picked = visible[mainGpu];
  return picked
    ? `${formatGpuEntry(picked)} (main_gpu=${mainGpu} of ${visible.length} ${backend}-visible GPU(s))`
    : `main_gpu=${mainGpu} is OUT OF RANGE -- only ${visible.length} ${backend}-visible GPU(s) detected`;
}

export interface OffloadDiscrepancy {
  estimatedMib: number;
  observedMib: number;
  residentEst: number | null;
  // True when residentEst came from llama.cpp's own per-layer "assigned to
  // device" lines (bench/loadReport.ts's LAYER_DEVICE_LINE_RE) -- an EXACT count, not a
  // byte-ratio approximation, so log lines can drop their "~" prefix.
  residentExact: boolean;
  // Which telemetry this was judged against -- llama_cpp_buffer means
  // finalizeSweepItemResult found llama.cpp's own "model buffer size" lines
  // (see bench.ts's parseModelBufferSizes) and trusted those as ground truth
  // over the external VRAM sample; vram_sample means that line was never
  // seen (old build, or the item failed before tensor loading finished) and
  // this fell back to the original vram_peak_mib-vs-estimate heuristic.
  // Purely cosmetic here -- only changes which noun this log line uses for
  // observedMib.
  source: "llama_cpp_buffer" | "vram_sample";
}

// The actual-residency figure for one model, as a suffix on the claimed
// "main=X/Y" text. Exact figures render as "[N/total layers on GPU]"; the
// older byte-ratio estimate keeps its "[~N/total resident]" form so nobody
// mistakes it for a measurement. Omitted when there's nothing to show (no
// claim, or no layer lines/buffer report to derive one from) and when the
// figure matches the claim -- the claimed "X/Y" already says it all in that
// case, same "only flag disagreement" convention the UI uses.
function formatResidentSuffix(info: OffloadInfo | null | undefined, resident: ResidentLayers): string {
  if (!info || resident.layers == null || resident.layers === info.gpu_layers_loaded) return "";
  return resident.exact
    ? `[${resident.layers}/${info.total_model_layers} layers on GPU]`
    : `[~${resident.layers}/${info.total_model_layers} resident]`;
}

export function formatOffloadLine(
  offload: OffloadResult,
  mainResident: ResidentLayers,
  draftResident: ResidentLayers,
  // Only ever passed on the success path, and only when finalizeSweepItem-
  // Result's VRAM-discrepancy check fired for this item -- i.e. llama.cpp's
  // own X/Y above was contradicted by other telemetry from the same run.
  // residentEst itself is null when there wasn't enough to attribute the
  // shortfall against (see benchOutput.ts's computeResidentLayers); the line then says
  // UNVERIFIED instead of inventing a layer count.
  discrepancy?: OffloadDiscrepancy
): string {
  if (!offload.main) return "offload: unknown (no offload line seen in output)";
  const main = `main=${offload.main.gpu_layers_loaded}/${offload.main.total_model_layers}${formatResidentSuffix(offload.main, mainResident)}`;
  const draft = offload.draft
    ? ` draft=${offload.draft.gpu_layers_loaded}/${offload.draft.total_model_layers}${formatResidentSuffix(offload.draft, draftResident)}`
    : "";
  let note = "";
  if (discrepancy && offload.main) {
    const observedLabel =
      discrepancy.source === "llama_cpp_buffer"
        ? `llama.cpp's own GPU buffer only ${discrepancy.observedMib}MiB`
        : `VRAM peaked ${discrepancy.observedMib}MiB`;
    const tilde = discrepancy.residentExact ? "" : "~";
    note =
      discrepancy.residentEst != null
        ? ` -- CLAIMED ONLY: ${tilde}${discrepancy.residentEst}/${offload.main.total_model_layers} actually resident` +
          ` (${observedLabel} vs ~${discrepancy.estimatedMib}MiB expected)`
        : ` -- UNVERIFIED: ${observedLabel} vs ~${discrepancy.estimatedMib}MiB expected`;
  }
  return `offload: ${main}${draft}${note}`;
}

// Mirrors the ram/vram columns TestDetail.tsx's results table shows (free,
// avg, max, total, plus the accuracy/source tag behind the little info icon
// next to each vram figure -- see AccuracyIcon in that file) so the same
// numbers a person would see in the UI are visible directly in this log.
// vram's accuracy/source also covers what a unified-memory system (Metal --
// see vram/darwin.ts's readDarwinGpuMemory) reports through this same field: there's
// no separate "unified memory" number to show, since on that backend vram
// *is* system RAM up to a dynamic ceiling -- the "unified_memory_estimate"
// source tag makes that explicit instead of silently labeling it as
// dedicated VRAM.
export function formatMemoryLines(stats: SampleStats, baseline: FreeMemoryBaseline): string[] {
  const ramParts = [
    `free_before=${baseline.ram_free_before_mib}MiB`,
    `proc_avg=${stats.ram_avg_mib}MiB`,
    `proc_peak=${stats.ram_peak_mib}MiB`,
  ];
  if (stats.ram_total_avg_mib != null) ramParts.push(`used_avg=${stats.ram_total_avg_mib}MiB`);
  if (stats.ram_total_peak_mib != null) ramParts.push(`used_peak=${stats.ram_total_peak_mib}MiB`);
  if (baseline.system_memory_total_mib != null) ramParts.push(`total=${baseline.system_memory_total_mib}MiB`);
  const ramLine = `ram: ${ramParts.join(" ")}`;

  const vramParts: string[] = [];
  if (baseline.gpu_memory_total_mib != null) vramParts.push(`total=${baseline.gpu_memory_total_mib}MiB`);
  if (baseline.vram_free_before_mib != null) vramParts.push(`free_before=${baseline.vram_free_before_mib}MiB`);
  if (stats.vram_total_used_avg_mib != null) vramParts.push(`used_avg=${stats.vram_total_used_avg_mib}MiB`);
  if (stats.vram_total_used_peak_mib != null) vramParts.push(`used_peak=${stats.vram_total_used_peak_mib}MiB`);
  if (stats.vram_process_avg_mib != null) vramParts.push(`proc_avg=${stats.vram_process_avg_mib}MiB`);
  if (stats.vram_process_peak_mib != null) vramParts.push(`proc_peak=${stats.vram_process_peak_mib}MiB`);
  if (stats.vram_total_shared_peak_mib != null)
    vramParts.push(`shared_used_peak=${stats.vram_total_shared_peak_mib}MiB`);
  if (stats.vram_process_shared_peak_mib != null)
    vramParts.push(`proc_shared_peak=${stats.vram_process_shared_peak_mib}MiB`);
  if (vramParts.length === 0) return [ramLine, "vram: unavailable"];
  const accuracy = stats.vram_peak_mib != null ? stats.vram_peak_accuracy : baseline.gpu_memory_total_accuracy;
  const source = stats.vram_peak_source ?? baseline.gpu_memory_total_source;
  const vramLine = `vram: ${vramParts.join(" ")} (${accuracy}${source ? `/${source}` : ""})`;
  return [ramLine, vramLine];
}

// pp/tg avg+stddev, same numbers TestDetail.tsx's "PP tok/s"/"TG tok/s"
// columns show once a test finishes (hover-for-stddev there, always-shown
// here). sample_count/suspect_count are only ever set by the llama-server/
// MTP path (see serverBench/summary.ts's buildPhaseSummary) -- undefined on the
// llama-bench path, so the "(n=...)" suffix is naturally omitted there.
export function formatResultsLine(results: IngestResultInput[]): string {
  return results
    .map((r) => {
      const suspect = r.suspect_count ? `, ${r.suspect_count} suspect` : "";
      const n = r.sample_count != null ? ` (n=${r.sample_count}${suspect})` : "";
      return `${r.test_type}=${r.avg_tps.toFixed(2)}tok/s +/-${r.stddev_tps.toFixed(2)}${n}`;
    })
    .join("  ");
}

// Same estimate TestDetail.tsx's TTFT column derives (n_prompt ÷ PP speed) --
// not a directly measured request latency, see that column's own tooltip.
export function formatTtftLine(results: IngestResultInput[]): string | null {
  const pp = results.find((r) => r.test_type === "pp" || r.test_type === "pg");
  if (!pp || pp.n_prompt <= 0 || pp.avg_tps <= 0) return null;
  const ttftMs = (pp.n_prompt / pp.avg_tps) * 1000;
  return `ttft: ~${ttftMs.toFixed(0)}ms (est. n_prompt/pp avg)`;
}

// Draft-model acceptance rate for an MTP item's tg row, same figure
// TestDetail.tsx's "mtp" column shows on hover (see serverBench.ts's
// checkSpecDecodeMetrics, which is what actually populates spec_drafted/
// spec_accepted). Absent on every non-MTP row, and on an MTP row whose
// /metrics call never confirmed anything at all (see that function's own
// warning path).
export function formatSpecDecodeLine(results: IngestResultInput[]): string | null {
  const tg = results.find((r) => r.test_type === "tg");
  if (!tg || tg.spec_drafted == null || tg.spec_accepted == null) return null;
  const rate = tg.spec_drafted > 0 ? (tg.spec_accepted / tg.spec_drafted) * 100 : 0;
  return `mtp accept: ${tg.spec_accepted}/${tg.spec_drafted} (${rate.toFixed(1)}%)`;
}

export function logDiagnosticOutput(label: string, processName: string, stderr: string): void {
  const filtered = filterDiagnosticOutput(stderr);
  if (!filtered) return;
  log.debug(`${label}: ${processName} raw output:\n${filtered}`);
}
