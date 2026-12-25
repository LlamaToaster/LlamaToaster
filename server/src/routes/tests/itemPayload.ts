// Checks what a worker reports about one test item, and caps its free text.
import { isResultLabel } from "../../../../shared/exchange.js";
import { GPU_MEMORY_ACCURACY_LEVELS, GPU_MEMORY_MEASUREMENT_SOURCES } from "../../../../shared/types.js";
import type { TestItemUpdateInput } from "../../../../shared/types.js";

const TICK_STATUSES = new Set(["loading", "processing", "generating", "benchmarking"]);
const TERMINAL_STATUSES = new Set([
  "done",
  "failed",
  "failed_oom",
  "failed_unsupported",
  "failed_timeout",
  "cancelled",
  "skipped",
]);
const VALID_TEST_TYPES = new Set(["pp", "tg", "pg"]);
const NUMERIC_RESULT_FIELDS = [
  "n_prompt",
  "n_gen",
  "n_threads",
  "n_gpu_layers",
  "batch_size",
  "ubatch_size",
  "avg_tps",
  "stddev_tps",
  "ram_peak_mib",
  "ram_avg_mib",
] as const;
const STRING_RESULT_FIELDS = ["cache_type_k", "cache_type_v", "flash_attn", "mtp"] as const;
// Orders of magnitude above any machine, and low enough that the server's own
// mean and stddev over the samples can't overflow to Infinity or NaN (audit
// 2026-11-15 G4).
const MAX_TOKENS_PER_SECOND = 1e9;
const MAX_SAMPLES_PER_ROW = 1000;

function isTokensPerSecond(x: unknown): boolean {
  return typeof x === "number" && Number.isFinite(x) && x >= 0 && x <= MAX_TOKENS_PER_SECOND;
}

function validateIngestResult(value: unknown): string | null {
  if (!value || typeof value !== "object") return "must be an object";
  const row = value as Record<string, unknown>;
  if (!VALID_TEST_TYPES.has(row.test_type as string)) {
    return `test_type must be one of ${[...VALID_TEST_TYPES].join("/")}`;
  }
  for (const field of NUMERIC_RESULT_FIELDS) {
    if (typeof row[field] !== "number" || !Number.isFinite(row[field] as number)) {
      return `${field} must be a number`;
    }
  }
  for (const field of ["avg_tps", "stddev_tps"] as const) {
    if (!isTokensPerSecond(row[field])) return `${field} must be between 0 and ${MAX_TOKENS_PER_SECOND} tokens per second`;
  }
  for (const field of ["vram_peak_mib", "vram_avg_mib", "ram_free_before_mib", "vram_free_before_mib"] as const) {
    if (row[field] !== null && (typeof row[field] !== "number" || !Number.isFinite(row[field] as number))) {
      return `${field} must be a number or null`;
    }
  }
  // Bounded to a short label's shape rather than a closed list, so a worker on
  // a newer llama.cpp reporting a cache type this server doesn't know yet
  // doesn't lose the item's results. Rules out formulas and free text (audit
  // 2026-10-25 B3).
  for (const field of STRING_RESULT_FIELDS) {
    if (typeof row[field] !== "string" || !isResultLabel(row[field] as string)) {
      return `${field} must be a short label`;
    }
  }
  // Optional -- only ever populated by the llama-server/MTP path (see
  // shared/types.ts's ResultRow/IngestResultInput doc comments).
  for (const field of ["sample_count", "suspect_count", "spec_drafted", "spec_accepted"] as const) {
    if (row[field] !== undefined && (typeof row[field] !== "number" || !Number.isFinite(row[field] as number))) {
      return `${field} must be a number`;
    }
  }
  // Also optional (unlike the rest of NUMERIC_RESULT_FIELDS above): a worker
  // running a version that predates this column won't send it at all. A
  // whole item's real, already-computed results shouldn't be thrown away
  // just because one newer, defaultable field is missing -- see
  // shared/types.ts's IngestResultInput.n_gpu_layers_draft doc comment.
  if (
    row.n_gpu_layers_draft !== undefined &&
    (typeof row.n_gpu_layers_draft !== "number" || !Number.isFinite(row.n_gpu_layers_draft as number))
  ) {
    return "n_gpu_layers_draft must be a number";
  }
  // Same optional-field reasoning as n_gpu_layers_draft above.
  if (row.n_cpu_moe !== undefined && (typeof row.n_cpu_moe !== "number" || !Number.isFinite(row.n_cpu_moe as number))) {
    return "n_cpu_moe must be a number";
  }
  // Same optional-field reasoning as n_gpu_layers_draft/n_cpu_moe above --
  // plus nullable: a current worker sends a number on every row where an
  // actual-resident estimate was computable, null otherwise. See
  // shared/types.ts's ResultRow.gpu_layers_resident_est.
  if (
    row.gpu_layers_resident_est !== undefined &&
    row.gpu_layers_resident_est !== null &&
    (typeof row.gpu_layers_resident_est !== "number" || !Number.isFinite(row.gpu_layers_resident_est as number))
  ) {
    return "gpu_layers_resident_est must be a number or null";
  }
  // Same optional/nullable reasoning as gpu_layers_resident_est above -- the
  // MTP/draft companion's own estimate, see shared/types.ts's
  // ResultRow.gpu_layers_resident_est_draft.
  if (
    row.gpu_layers_resident_est_draft !== undefined &&
    row.gpu_layers_resident_est_draft !== null &&
    (typeof row.gpu_layers_resident_est_draft !== "number" ||
      !Number.isFinite(row.gpu_layers_resident_est_draft as number))
  ) {
    return "gpu_layers_resident_est_draft must be a number or null";
  }
  for (const field of ["suspect_samples", "repeat_samples", "clean_samples"] as const) {
    const v = row[field];
    if (v === undefined) continue;
    if (!Array.isArray(v) || !v.every((x) => typeof x === "number" && Number.isFinite(x))) {
      return `${field} must be an array of numbers`;
    }
    if (v.length > MAX_SAMPLES_PER_ROW) return `${field} may hold at most ${MAX_SAMPLES_PER_ROW} readings`;
    if (!v.every(isTokensPerSecond)) return `${field} readings must be between 0 and ${MAX_TOKENS_PER_SECOND} tokens per second`;
  }
  // Bounded like the sweep's own repeats: an unbounded count would let one
  // row claim completeness no other row can reach.
  if (
    row.repeats_requested !== undefined &&
    (typeof row.repeats_requested !== "number" ||
      !Number.isInteger(row.repeats_requested) ||
      row.repeats_requested < 1 ||
      row.repeats_requested > 1000)
  ) {
    return "repeats_requested must be an integer from 1 to 1000";
  }
  for (const field of [
    "system_memory_total_mb",
    "gpu_memory_total_mb",
    "gpu_layers_loaded",
    "total_model_layers",
  ] as const) {
    if (row[field] !== null && (typeof row[field] !== "number" || !Number.isFinite(row[field] as number))) {
      return `${field} must be a number or null`;
    }
  }
  // accuracy is always a concrete level, never null/absent -- "unavailable"
  // is itself the valid value for "couldn't be determined", see
  // shared/types.ts's GpuMemoryAccuracyLevel doc comment.
  for (const field of [
    "gpu_memory_total_accuracy",
    "gpu_memory_free_start_accuracy",
    "gpu_memory_model_avg_accuracy",
    "gpu_memory_model_peak_accuracy",
  ] as const) {
    if (!GPU_MEMORY_ACCURACY_LEVELS.includes(row[field] as (typeof GPU_MEMORY_ACCURACY_LEVELS)[number])) {
      return `${field} must be one of ${GPU_MEMORY_ACCURACY_LEVELS.join("/")}`;
    }
  }
  // source, unlike accuracy, is null exactly when its paired value is null
  // (accuracy "unavailable").
  for (const field of [
    "gpu_memory_total_source",
    "gpu_memory_free_start_source",
    "gpu_memory_model_avg_source",
    "gpu_memory_model_peak_source",
  ] as const) {
    if (
      row[field] !== null &&
      !GPU_MEMORY_MEASUREMENT_SOURCES.includes(row[field] as (typeof GPU_MEMORY_MEASUREMENT_SOURCES)[number])
    ) {
      return `${field} must be one of ${GPU_MEMORY_MEASUREMENT_SOURCES.join("/")} or null`;
    }
  }
  // Whole-adapter/per-process VRAM usage + whole-system RAM usage avg/peak
  // -- all optional (an older worker that predates these fields won't send
  // them) and nullable (a stream the backend couldn't measure), same
  // version-skew posture as n_gpu_layers_draft/n_cpu_moe above.
  for (const field of [
    "gpu_memory_used_avg_mib",
    "gpu_memory_used_peak_mib",
    "gpu_memory_process_avg_mib",
    "gpu_memory_process_peak_mib",
    "ram_total_used_avg_mib",
    "ram_total_used_peak_mib",
    "gpu_memory_shared_peak_mib",
    "gpu_memory_host_pinned_mib",
    "gpu_memory_cpu_mapped_mib",
  ] as const) {
    if (
      row[field] !== undefined &&
      row[field] !== null &&
      (typeof row[field] !== "number" || !Number.isFinite(row[field] as number))
    ) {
      return `${field} must be a number, null, or absent`;
    }
  }
  for (const field of [
    "gpu_memory_used_avg_accuracy",
    "gpu_memory_used_peak_accuracy",
    "gpu_memory_process_avg_accuracy",
    "gpu_memory_process_peak_accuracy",
  ] as const) {
    if (
      row[field] !== undefined &&
      !GPU_MEMORY_ACCURACY_LEVELS.includes(row[field] as (typeof GPU_MEMORY_ACCURACY_LEVELS)[number])
    ) {
      return `${field} must be one of ${GPU_MEMORY_ACCURACY_LEVELS.join("/")} or absent`;
    }
  }
  for (const field of [
    "gpu_memory_used_avg_source",
    "gpu_memory_used_peak_source",
    "gpu_memory_process_avg_source",
    "gpu_memory_process_peak_source",
  ] as const) {
    if (
      row[field] !== undefined &&
      row[field] !== null &&
      !GPU_MEMORY_MEASUREMENT_SOURCES.includes(row[field] as (typeof GPU_MEMORY_MEASUREMENT_SOURCES)[number])
    ) {
      return `${field} must be one of ${GPU_MEMORY_MEASUREMENT_SOURCES.join("/")}, null, or absent`;
    }
  }
  // --- BENCHMARKING_PLAN_V8.md §0 additions (all optional -- version-skew
  // tolerant, an older worker simply doesn't send them) ---
  if (
    row.n_depth !== undefined &&
    (typeof row.n_depth !== "number" || !Number.isInteger(row.n_depth) || (row.n_depth as number) < 0)
  ) {
    return "n_depth must be a non-negative integer";
  }
  if (row.method_version !== undefined && (typeof row.method_version !== "number" || !Number.isInteger(row.method_version))) {
    return "method_version must be an integer";
  }
  if (
    row.prompt_offset !== undefined &&
    row.prompt_offset !== null &&
    (typeof row.prompt_offset !== "number" || !Number.isInteger(row.prompt_offset))
  ) {
    return "prompt_offset must be an integer or null";
  }
  for (const field of ["spec_type", "cpu_isa"] as const) {
    if (row[field] !== undefined && row[field] !== null && typeof row[field] !== "string") {
      return `${field} must be a string or null`;
    }
  }
  for (const field of ["spec_n_max", "spec_n_min", "concurrency", "gpu_temp_c_max", "gpu_clock_mhz_min"] as const) {
    if (row[field] !== undefined && row[field] !== null && (typeof row[field] !== "number" || !Number.isFinite(row[field] as number))) {
      return `${field} must be a number or null`;
    }
  }
  if (row.wall_clock_fallback !== undefined && typeof row.wall_clock_fallback !== "boolean") {
    return "wall_clock_fallback must be a boolean";
  }
  if (row.gpu_clock_samples !== undefined && row.gpu_clock_samples !== null) {
    if (
      !Array.isArray(row.gpu_clock_samples) ||
      !row.gpu_clock_samples.every((x: unknown) => typeof x === "number" && Number.isFinite(x))
    ) {
      return "gpu_clock_samples must be an array of numbers or null";
    }
  }
  return null;
}

// Covers both tiers of worker->server item updates: best-effort ticks
// (loading/processing/generating/benchmarking) and the retried terminal
// outcome (done/failed/failed_oom). See shared/types.ts's
// TestItemTickInput/TestItemTerminalInput for the two shapes this discriminates.
export function validateRunItemUpdate(payload: unknown): string | null {
  if (!payload || typeof payload !== "object") return "payload must be an object";
  const p = payload as Record<string, unknown>;
  const status = p.status;
  if (typeof status !== "string" || !(TICK_STATUSES.has(status) || TERMINAL_STATUSES.has(status))) {
    return `status must be one of ${[...TICK_STATUSES, ...TERMINAL_STATUSES].join("/")}`;
  }
  if (p.detail !== undefined && typeof p.detail !== "string") return "detail must be a string";
  if (p.error !== undefined && typeof p.error !== "string") return "error must be a string";
  if (p.ram_mib !== undefined && (typeof p.ram_mib !== "number" || !Number.isFinite(p.ram_mib))) {
    return "ram_mib must be a number";
  }
  if (
    p.vram_mib !== undefined &&
    p.vram_mib !== null &&
    (typeof p.vram_mib !== "number" || !Number.isFinite(p.vram_mib))
  ) {
    return "vram_mib must be a number or null";
  }
  if (
    p.ram_peak_mib !== undefined &&
    (typeof p.ram_peak_mib !== "number" || !Number.isFinite(p.ram_peak_mib))
  ) {
    return "ram_peak_mib must be a number";
  }
  if (
    p.vram_peak_mib !== undefined &&
    p.vram_peak_mib !== null &&
    (typeof p.vram_peak_mib !== "number" || !Number.isFinite(p.vram_peak_mib))
  ) {
    return "vram_peak_mib must be a number or null";
  }
  if (p.ram_avg_mib !== undefined && (typeof p.ram_avg_mib !== "number" || !Number.isFinite(p.ram_avg_mib))) {
    return "ram_avg_mib must be a number";
  }
  for (const field of [
    "vram_avg_mib",
    "ram_free_before_mib",
    "vram_free_before_mib",
    "live_tps",
  ] as const) {
    if (p[field] !== undefined && p[field] !== null && (typeof p[field] !== "number" || !Number.isFinite(p[field] as number))) {
      return `${field} must be a number or null`;
    }
  }
  if (p.backend_device_name !== undefined && typeof p.backend_device_name !== "string") {
    return "backend_device_name must be a string";
  }
  if (status === "done" && p.results !== undefined) {
    if (!Array.isArray(p.results)) return "results must be an array";
    for (const [i, entry] of p.results.entries()) {
      const err = validateIngestResult(entry);
      if (err) return `results[${i}].${err}`;
    }
  }
  return null;
}

// What a report's free-text fields may store. A real stderr tail is well under
// these; the rest of a longer one is in the run's log.
const MAX_ITEM_DETAIL_CHARS = 2_000;
const MAX_ITEM_ERROR_CHARS = 8_000;

export function capItemText(body: TestItemUpdateInput): TestItemUpdateInput {
  const capped = { ...body } as TestItemUpdateInput & { detail?: unknown; error?: unknown };
  if (typeof capped.detail === "string") capped.detail = capped.detail.slice(0, MAX_ITEM_DETAIL_CHARS);
  if (typeof capped.error === "string") capped.error = capped.error.slice(0, MAX_ITEM_ERROR_CHARS);
  return capped;
}
