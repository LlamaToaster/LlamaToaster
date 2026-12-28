// What the cells of a test's result table show, and how its rows sort.

import { incompleteRepeatsNote } from "../../../../../shared/rowStats";
import { IconInfo } from "../icons";
import type { GpuMemoryAccuracyLevel, GpuMemoryMeasurementSource, ResultRow, TestItem } from "../../types";
import { TERMINAL_ITEM_STATUSES } from "./itemStatus";

// Mirrors shared/sweep.ts's deriveTestType -- kept as a tiny local inline
// rather than importing across the client/shared boundary for one 3-line
// cosmetic label (see app/client/src/types.ts's comment on why client files
// don't poke ../../../shared directly).
export function testTypeLabel(nPrompt: number, nGen: number): string {
  if (nGen === 0) return "pp";
  if (nPrompt === 0) return "tg";
  return "pg";
}

// Mirrors app/server/src/routes/results.ts's fmtSpecDecode (the CSV export's own
// formatting for this same pair of counters) -- kept as a tiny local inline
// for the same client/shared-boundary reason as testTypeLabel above.
// undefined means /metrics never confirmed anything (unreachable, or no
// counters at all); drafted: 0 renders as "0/0" with no percentage -- the
// draft head loaded but drafted nothing, a distinct, worse condition than a
// missing reading.
export function fmtSpecDecode(
  drafted: number | null | undefined,
  accepted: number | null | undefined
): string | undefined {
  if (drafted == null || accepted == null) return undefined;
  const rate = drafted > 0 ? ` (${((accepted / drafted) * 100).toFixed(1)}%)` : "";
  return `${accepted}/${drafted}${rate}`;
}

// suspect_count/suspect_samples are only ever populated by the llama-server/
// MTP path (app/worker/src/serverBench.ts) -- a nonzero count means at least one
// repeat's reading was computable but outside plausible bounds (see
// MAX_PLAUSIBLE_*_TOKENS_PER_SECOND there), most often the known
// llama-server MTP timing bug. Rather than silently averaging those out
// (the old behavior, which could make an entire test_type vanish if every
// repeat was suspect), the worker now always reports a real number here --
// this just makes sure it's visibly flagged rather than looking identical
// to a clean measurement.
function resultSuspectTitle(r: ResultRow): string | undefined {
  if (!r.suspect_count) return undefined;
  const raw = r.suspect_samples?.map((v) => v.toFixed(1)).join(", ") ?? "unknown";
  const total = r.sample_count ?? r.suspect_count;
  // Mirrors app/worker/src/serverBench/summary.ts's buildPhaseSummary, which only
  // excludes suspect readings from the average when at least one clean one
  // exists -- if every repeat came back suspect, there's nothing clean left
  // to average, so it falls back to averaging the flagged values anyway
  // rather than reporting no data at all. The old single-wording tooltip
  // claimed "excluded from this average" unconditionally, which was simply
  // false in that all-suspect case -- the shown avg_tps *is* those values.
  return r.suspect_count >= total
    ? `All ${total} repeat(s) reported an implausible speed -- no clean reading was available, so this average is ` +
        `derived from those flagged values and should not be trusted (raw: ${raw} tok/s) -- likely the known ` +
        `llama-server MTP timing bug`
    : `${r.suspect_count} of ${total} repeat(s) reported an implausible speed and were excluded from this average ` +
        `(raw flagged values: ${raw} tok/s) -- likely the known llama-server MTP timing bug`;
}

// The suspect wording above, plus a line
// when some requested repeats produced no reading at all -- an average over
// the survivors otherwise looks exactly like a complete measurement.
export function resultFlagTitle(r: ResultRow): string | undefined {
  const parts = [resultSuspectTitle(r), incompleteRepeatsNote(r)].filter((s): s is string => !!s);
  return parts.length > 0 ? parts.join(" -- ") : undefined;
}

export function resultFlagged(r: ResultRow): boolean {
  return !!r.suspect_count || r.repeats_complete === false;
}

// Keyed off measurement_source (never backend_type) so the UI is driven
// entirely by the API's own accuracy metadata rather than hardcoding
// per-backend rules -- the same value/source pair means the same tooltip
// regardless of which backend produced it. Returns undefined for "exact"
// (no tooltip needed) and whenever source is missing (nothing measured at
// all -- the cell itself already reads "n/a"/"—", a tooltip would be noise).
const ACCURACY_SOURCE_EXPLANATIONS: Record<GpuMemoryMeasurementSource, string> = {
  process_gpu_usage: "This value is based on direct process GPU memory reporting.",
  driver_reported_memory:
    "This value is a whole-GPU driver-reported reading (not isolated to this benchmark process) and may include memory used by other running programs.",
  backend_allocation_tracking:
    "This value is estimated from the backend's own internal allocation tracking, not a direct OS/driver measurement.",
  memory_budget_estimate:
    "This value is estimated using the backend's memory budget/heap information and may differ from actual process GPU memory usage.",
  unified_memory_estimate:
    "This value is estimated using unified memory allocation information and may not represent GPU-only memory usage.",
};

export function gpuMemoryAccuracyTitle(
  accuracy: GpuMemoryAccuracyLevel | undefined,
  source: GpuMemoryMeasurementSource | null | undefined
): string | undefined {
  if (!accuracy || accuracy === "exact" || !source) return undefined;
  return ACCURACY_SOURCE_EXPLANATIONS[source];
}

// Real SVG circle+"i" (see icons.tsx) in place of the old literal " ⓘ"
// Unicode glyph, which renders as a distorted/non-circular blob in several
// UI fonts. The tooltip lives on the wrapping <span>, not the <svg> itself --
// a bare `title` attribute on an inline SVG root isn't reliably honored as a
// hover tooltip across browsers the way it is on ordinary HTML elements.
export function AccuracyIcon({ title }: { title: string | undefined }) {
  if (!title) return null;
  return (
    <span title={title} className="inline-flex flex-none translate-y-[1px] text-muted/70">
      <IconInfo width={11} height={11} />
    </span>
  );
}

interface MemoryCells {
  ramFree: string;
  ramUsedAvg: string;
  ramUsedMax: string;
  ramProcAvg: string;
  ramProcMax: string;
  vramTotal: string;
  vramFree: string;
  vramUsedAvg: string;
  vramUsedMax: string;
  vramProcAvg: string;
  vramProcMax: string;
}

// Once an item is terminal, its `results` row (matched by idx) has the true
// final avg/peak/free-before figures. While still running, the ram/vram
// "proc avg" column shows the sampler's current live reading as a
// live-updating proxy instead -- ram/vram "max" isn't known until the item
// finishes. vram total has no run_items live-tick column at all (it's a
// static hardware fact, not something that needs sampling over time) -- it
// behaves like ram/vram "max" here (dash while running, real value once
// terminal), not like "free" (which run_items *does* track from the item's
// first tick). The whole-system "used avg"/"used max" columns likewise have
// no live-tick column -- dash while running, real value once terminal.
export function memoryCells(item: TestItem, result: ResultRow | undefined): MemoryCells {
  const terminal = TERMINAL_ITEM_STATUSES.has(item.status);
  const ramFree = result?.ram_free_before_mib ?? item.ram_free_before_mib;
  // The proc avg/max columns keep the legacy per-process RAM behavior
  // (result rows, live ticks) exactly as before.
  const ramProcAvg = terminal ? (result?.ram_avg_mib ?? item.ram_avg_mib) : item.ram_mib;
  const ramProcMax = result?.ram_peak_mib ?? item.ram_peak_mib;
  const ramUsedAvg = result?.ram_total_used_avg_mib;
  const ramUsedMax = result?.ram_total_used_peak_mib;
  const vramTotal = result?.gpu_memory_total_mb;
  const vramFree = result?.vram_free_before_mib ?? item.vram_free_before_mib;
  const vramUsedAvg = result?.gpu_memory_used_avg_mib;
  const vramUsedMax = result?.gpu_memory_used_peak_mib;
  // proc columns prefer the new explicit per-process fields; rows from older
  // workers only ever had the legacy best-available hybrid
  // (vram_avg/vram_peak), which is what the fallback shows them as.
  const vramProcAvg = result?.gpu_memory_process_avg_mib ?? result?.vram_avg_mib;
  const vramProcMax = result?.gpu_memory_process_peak_mib ?? result?.vram_peak_mib;

  const dash = (v: number | null | undefined) => (v == null ? "—" : String(v));
  // VRAM: once terminal, still-null means genuinely unmeasured on this box
  // ("n/a", same convention the old final Results table used) -- while
  // still running, null just means not sampled yet ("—").
  const vramCell = (v: number | null | undefined) => (v == null ? (terminal ? "n/a" : "—") : String(v));

  return {
    ramFree: dash(ramFree),
    ramUsedAvg: dash(ramUsedAvg),
    ramUsedMax: dash(ramUsedMax),
    ramProcAvg: dash(ramProcAvg),
    ramProcMax: dash(ramProcMax),
    vramTotal: vramCell(vramTotal),
    vramFree: vramCell(vramFree),
    vramUsedAvg: vramCell(vramUsedAvg),
    vramUsedMax: vramCell(vramUsedMax),
    vramProcAvg: vramCell(vramProcAvg),
    vramProcMax: vramCell(vramProcMax),
  };
}

// Mirrors memoryCells' terminal/live fallback logic but returns raw numbers
// (nullish -> -1, sorts to one end) instead of display strings, for the
// header-click sort below. `results` may hold up to two rows for one idx
// (a pp row and a tg row from the same llama-bench process, see
// app/worker/src/jobs/sweepItem.ts's runSweepItem) -- picked apart by test_type below.
export function mergedSortValue(item: TestItem, results: ResultRow[] | undefined, key: string): number | string {
  const anyResult = results?.[0];
  const ppResult = results?.find((r) => r.test_type === "pp");
  const tgResult = results?.find((r) => r.test_type === "tg");
  switch (key) {
    case "idx":
      return item.idx;
    case "test":
      return testTypeLabel(item.n_prompt, item.n_gen);
    case "n_prompt":
      return item.n_prompt;
    case "n_gen":
      return item.n_gen;
    case "threads":
      return item.n_threads;
    case "ngl":
      return item.n_gpu_layers;
    case "layers_loaded":
      return anyResult?.gpu_layers_loaded ?? -1;
    case "cpu_moe":
      return item.n_cpu_moe;
    case "batch":
      return item.batch_size;
    case "ubatch":
      return item.ubatch_size;
    case "ctk":
      return item.cache_type_k;
    case "ctv":
      return item.cache_type_v;
    case "fa":
      return item.flash_attn;
    case "mtp":
      return item.mtp;
    case "ngld":
      return item.n_gpu_layers_draft;
    case "layers_loaded_draft":
      return anyResult?.gpu_layers_loaded_draft ?? -1;
    case "pp_tps":
      return ppResult?.avg_tps ?? -1;
    case "tg_tps":
      return tgResult?.avg_tps ?? -1;
    case "ttft": {
      // Prefer the MEASURED streamed reading; fall back to the derived
      // estimate only where no request lifecycle existed.
      const measured = ppResult?.ttft_ms_p50 ?? tgResult?.ttft_ms_p50;
      if (measured != null) return measured / 1000;
      return ppResult && ppResult.n_prompt > 0 ? ppResult.n_prompt / ppResult.avg_tps : -1;
    }
    case "e2e":
      return (tgResult?.e2e_ms_mean ?? ppResult?.e2e_ms_mean ?? -1) as number;
    case "clock_min":
      return anyResult?.gpu_clock_mhz_min ?? -1;
    case "temp_max":
      return anyResult?.gpu_temp_c_max ?? -1;
    case "ram_free":
      return anyResult?.ram_free_before_mib ?? item.ram_free_before_mib ?? -1;
    case "ram_used_avg":
      return anyResult?.ram_total_used_avg_mib ?? -1;
    case "ram_used_max":
      return anyResult?.ram_total_used_peak_mib ?? -1;
    case "ram_avg":
      return anyResult?.ram_avg_mib ?? item.ram_avg_mib ?? item.ram_mib ?? -1;
    case "ram_max":
      return anyResult?.ram_peak_mib ?? item.ram_peak_mib ?? -1;
    case "vram_total":
      return anyResult?.gpu_memory_total_mb ?? -1;
    case "vram_free":
      return anyResult?.vram_free_before_mib ?? item.vram_free_before_mib ?? -1;
    case "vram_used_avg":
      return anyResult?.gpu_memory_used_avg_mib ?? -1;
    case "vram_used_max":
      return anyResult?.gpu_memory_used_peak_mib ?? -1;
    case "vram_proc_avg":
      return anyResult?.gpu_memory_process_avg_mib ?? anyResult?.vram_avg_mib ?? item.vram_mib ?? -1;
    case "vram_proc_max":
      return anyResult?.gpu_memory_process_peak_mib ?? anyResult?.vram_peak_mib ?? -1;
    default:
      return item.idx;
  }
}

// Every distinct reason any VRAM figure in this run is approximate rather
// than an exact per-process reading -- surfaced as a standing banner above
// the table rather than relying solely on each cell's hover
// tooltip, which is easy to miss entirely.
export function vramAccuracyNotesOf(results: ResultRow[]): Set<string> {
  const notes = new Set<string>();
  for (const r of results) {
    for (const t of [
      gpuMemoryAccuracyTitle(r.gpu_memory_total_accuracy, r.gpu_memory_total_source),
      gpuMemoryAccuracyTitle(r.gpu_memory_free_start_accuracy, r.gpu_memory_free_start_source),
      gpuMemoryAccuracyTitle(r.gpu_memory_model_avg_accuracy, r.gpu_memory_model_avg_source),
      gpuMemoryAccuracyTitle(r.gpu_memory_model_peak_accuracy, r.gpu_memory_model_peak_source),
      gpuMemoryAccuracyTitle(r.gpu_memory_used_avg_accuracy, r.gpu_memory_used_avg_source),
      gpuMemoryAccuracyTitle(r.gpu_memory_used_peak_accuracy, r.gpu_memory_used_peak_source),
      gpuMemoryAccuracyTitle(r.gpu_memory_process_avg_accuracy, r.gpu_memory_process_avg_source),
      gpuMemoryAccuracyTitle(r.gpu_memory_process_peak_accuracy, r.gpu_memory_process_peak_source),
    ]) {
      if (t) notes.add(t);
    }
  }
  return notes;
}
