// Measured rows: writing a worker's result, reading it back, and pairing speedups with their baseline.

import { v4 as uuid } from "uuid";
import { getDb } from "../migrate.js";
import type {
  Backend,
  GpuMemoryAccuracyLevel,
  IngestResultInput,
  ResultRow,
  Test,
  TestConfig,
} from "../../../../shared/types.js";
import type { ConfigHashInput } from "../../../../shared/configHash.js";
import { reconcileRowStats } from "../../../../shared/rowStats.js";
import { log } from "../../log.js";
import { engineFromItem, type EngineKind } from "../../../../shared/engineSpec.js";
import { safeParseNumberArray } from "./json.js";

interface ResultRowRaw {
  id: string;
  run_id: string;
  idx: number | null;
  model_id: string;
  // Denormalized from the parent run via getResultsForTest's JOIN, not a
  // physical column on `results` itself -- see ResultRow's own doc comment.
  backend_type: string;
  backend_device_name: string | null;
  test_type: string;
  n_prompt: number;
  n_gen: number;
  n_threads: number;
  n_gpu_layers: number;
  batch_size: number;
  ubatch_size: number;
  cache_type_k: string;
  cache_type_v: string;
  flash_attn: string;
  mtp: string;
  n_gpu_layers_draft: number;
  n_cpu_moe: number;
  avg_tps: number;
  stddev_tps: number;
  ram_peak_mib: number;
  vram_peak_mib: number | null;
  ram_avg_mib: number;
  vram_avg_mib: number | null;
  ram_free_before_mib: number | null;
  vram_free_before_mib: number | null;
  // Raw storage is nullable regardless of shared/types.ts's ResultRow
  // typing accuracy fields as non-nullable strings: NULL here means this row
  // predates the migration that added these columns, not "unavailable" as a
  // deliberate measurement -- mapResult below coalesces that distinction
  // away for anything reading through the public type.
  system_memory_total_mib: number | null;
  gpu_memory_total_mib: number | null;
  gpu_memory_total_accuracy: string | null;
  gpu_memory_total_source: string | null;
  gpu_memory_free_start_accuracy: string | null;
  gpu_memory_free_start_source: string | null;
  gpu_memory_model_avg_accuracy: string | null;
  gpu_memory_model_avg_source: string | null;
  gpu_memory_model_peak_accuracy: string | null;
  gpu_memory_model_peak_source: string | null;
  // Whole-adapter/per-process VRAM usage + whole-system RAM usage avg/peak --
  // see shared/types.ts's ResultRow doc comments. Same raw-nullable storage
  // and pre-migration coalescing rules as the gpu_memory_* fields above.
  gpu_memory_used_avg_mib: number | null;
  gpu_memory_used_peak_mib: number | null;
  gpu_memory_used_avg_accuracy: string | null;
  gpu_memory_used_avg_source: string | null;
  gpu_memory_used_peak_accuracy: string | null;
  gpu_memory_used_peak_source: string | null;
  gpu_memory_process_avg_mib: number | null;
  gpu_memory_process_peak_mib: number | null;
  gpu_memory_process_avg_accuracy: string | null;
  gpu_memory_process_avg_source: string | null;
  gpu_memory_process_peak_accuracy: string | null;
  gpu_memory_process_peak_source: string | null;
  ram_total_used_avg_mib: number | null;
  ram_total_used_peak_mib: number | null;
  gpu_memory_shared_peak_mib: number | null;
  gpu_memory_host_pinned_mib: number | null;
  gpu_memory_cpu_mapped_mib: number | null;
  gpu_layers_loaded: number | null;
  total_model_layers: number | null;
  gpu_layers_loaded_draft: number | null;
  total_model_layers_draft: number | null;
  // See shared/types.ts's ResultRow.gpu_layers_resident_est -- worker-derived
  // residency estimate, written on every row where it was computable.
  gpu_layers_resident_est: number | null;
  // See shared/types.ts's ResultRow.gpu_layers_resident_est_draft -- the
  // MTP/draft companion's own residency estimate; NULL on every non-MTP row.
  gpu_layers_resident_est_draft: number | null;
  sample_count: number | null;
  suspect_count: number | null;
  suspect_samples: string | null;
  repeat_samples: string | null;
  clean_samples: string | null;
  repeats_requested: number | null;
  repeats_complete: number | null;
  stats_mismatch: number | null;
  worker_avg_tps: number | null;
  worker_stddev_tps: number | null;
  spec_drafted: number | null;
  spec_accepted: number | null;
  // BENCHMARKING_PLAN_V8.md §0 columns -- NULL on every row predating them.
  method_version: number | null;
  n_depth: number | null;
  config_hash: string | null;
  prompt_offset: number | null;
  spec_type: string | null;
  spec_n_max: number | null;
  spec_n_min: number | null;
  speedup: number | null;
  speedup_status: string | null;
  concurrency: number | null;
  gpu_temp_c_max: number | null;
  gpu_clock_mhz_min: number | null;
  gpu_clock_samples: string | null;
  cpu_isa: string | null;
  imported_bundle_id: string | null;
  import_opt_in: number | null;
  ttft_ms_p50: number | null;
  ttft_ms_p95: number | null;
  ttft_n: number | null;
  e2e_ms_mean: number | null;
  worker_id: string | null;
  llama_cpp_build: string | null;
  engine: string | null;
  raw_json_path: string | null;
  created_at: number;
}

// A raw DB NULL here means this row predates the migration that added these
// columns -- reads the same as a deliberate "unavailable" measurement to
// anything consuming the public ResultRow type, per shared/types.ts's
// GpuMemoryAccuracyLevel doc comment (accuracy is always a concrete level,
// never absent).
function coalesceAccuracy(raw: string | null): GpuMemoryAccuracyLevel {
  return (raw as GpuMemoryAccuracyLevel | null) ?? "unavailable";
}

function mapResult(row: ResultRowRaw): ResultRow {
  return {
    id: row.id,
    run_id: row.run_id,
    // -1 only for pre-run_items-era historical rows that backfillResultIdx
    // (migrate.ts) couldn't recover -- harmless, it just never matches a
    // real item.idx in the client's join.
    idx: row.idx ?? -1,
    model_id: row.model_id,
    test_type: row.test_type as ResultRow["test_type"],
    n_prompt: row.n_prompt,
    n_gen: row.n_gen,
    n_threads: row.n_threads,
    n_gpu_layers: row.n_gpu_layers,
    batch_size: row.batch_size,
    ubatch_size: row.ubatch_size,
    cache_type_k: row.cache_type_k,
    cache_type_v: row.cache_type_v,
    flash_attn: row.flash_attn,
    mtp: row.mtp,
    n_gpu_layers_draft: row.n_gpu_layers_draft,
    n_cpu_moe: row.n_cpu_moe,
    avg_tps: row.avg_tps,
    stddev_tps: row.stddev_tps,
    ram_peak_mib: row.ram_peak_mib,
    vram_peak_mib: row.vram_peak_mib,
    ram_avg_mib: row.ram_avg_mib,
    vram_avg_mib: row.vram_avg_mib,
    ram_free_before_mib: row.ram_free_before_mib,
    vram_free_before_mib: row.vram_free_before_mib,
    backend_type: row.backend_type,
    backend_device_name: row.backend_device_name,
    system_memory_total_mb: row.system_memory_total_mib,
    gpu_memory_total_mb: row.gpu_memory_total_mib,
    gpu_memory_total_accuracy: coalesceAccuracy(row.gpu_memory_total_accuracy),
    gpu_memory_total_source: row.gpu_memory_total_source as ResultRow["gpu_memory_total_source"],
    gpu_memory_free_start_accuracy: coalesceAccuracy(row.gpu_memory_free_start_accuracy),
    gpu_memory_free_start_source: row.gpu_memory_free_start_source as ResultRow["gpu_memory_free_start_source"],
    gpu_memory_model_avg_accuracy: coalesceAccuracy(row.gpu_memory_model_avg_accuracy),
    gpu_memory_model_avg_source: row.gpu_memory_model_avg_source as ResultRow["gpu_memory_model_avg_source"],
    gpu_memory_model_peak_accuracy: coalesceAccuracy(row.gpu_memory_model_peak_accuracy),
    gpu_memory_model_peak_source: row.gpu_memory_model_peak_source as ResultRow["gpu_memory_model_peak_source"],
    // Whole-adapter/per-process/whole-RAM streams are optional on the public
    // type (version-skew tolerance for old workers) -- mapped with ?? instead
    // of coalesceAccuracy so a pre-migration row reads as plain "absent"
    // (undefined), while a current row's null keeps its "unavailable"
    // accuracy pair as-is.
    gpu_memory_used_avg_mib: row.gpu_memory_used_avg_mib ?? undefined,
    gpu_memory_used_peak_mib: row.gpu_memory_used_peak_mib ?? undefined,
    gpu_memory_used_avg_accuracy: coalesceAccuracy(row.gpu_memory_used_avg_accuracy),
    gpu_memory_used_avg_source: row.gpu_memory_used_avg_source as ResultRow["gpu_memory_used_avg_source"],
    gpu_memory_used_peak_accuracy: coalesceAccuracy(row.gpu_memory_used_peak_accuracy),
    gpu_memory_used_peak_source: row.gpu_memory_used_peak_source as ResultRow["gpu_memory_used_peak_source"],
    gpu_memory_process_avg_mib: row.gpu_memory_process_avg_mib ?? undefined,
    gpu_memory_process_peak_mib: row.gpu_memory_process_peak_mib ?? undefined,
    gpu_memory_process_avg_accuracy: coalesceAccuracy(row.gpu_memory_process_avg_accuracy),
    gpu_memory_process_avg_source: row.gpu_memory_process_avg_source as ResultRow["gpu_memory_process_avg_source"],
    gpu_memory_process_peak_accuracy: coalesceAccuracy(row.gpu_memory_process_peak_accuracy),
    gpu_memory_process_peak_source: row.gpu_memory_process_peak_source as ResultRow["gpu_memory_process_peak_source"],
    ram_total_used_avg_mib: row.ram_total_used_avg_mib ?? undefined,
    ram_total_used_peak_mib: row.ram_total_used_peak_mib ?? undefined,
    gpu_memory_shared_peak_mib: row.gpu_memory_shared_peak_mib ?? undefined,
    gpu_memory_host_pinned_mib: row.gpu_memory_host_pinned_mib ?? undefined,
    gpu_memory_cpu_mapped_mib: row.gpu_memory_cpu_mapped_mib ?? undefined,
    gpu_layers_loaded: row.gpu_layers_loaded,
    total_model_layers: row.total_model_layers,
    gpu_layers_loaded_draft: row.gpu_layers_loaded_draft ?? undefined,
    total_model_layers_draft: row.total_model_layers_draft ?? undefined,
    gpu_layers_resident_est: row.gpu_layers_resident_est ?? undefined,
    gpu_layers_resident_est_draft: row.gpu_layers_resident_est_draft ?? undefined,
    sample_count: row.sample_count ?? undefined,
    suspect_count: row.suspect_count ?? undefined,
    // Stored as JSON text (SQLite has no array column type) -- tolerate a
    // corrupt/unexpected value by dropping it rather than throwing, since
    // this is diagnostic-only data, not load-bearing for the run itself.
    suspect_samples: row.suspect_samples ? safeParseNumberArray(row.suspect_samples) : undefined,
    repeat_samples: row.repeat_samples ? safeParseNumberArray(row.repeat_samples) : undefined,
    clean_samples: row.clean_samples ? safeParseNumberArray(row.clean_samples) : undefined,
    repeats_requested: row.repeats_requested ?? null,
    repeats_complete: row.repeats_complete == null ? null : row.repeats_complete === 1,
    stats_mismatch: row.stats_mismatch == null ? null : row.stats_mismatch === 1,
    worker_avg_tps: row.worker_avg_tps ?? null,
    worker_stddev_tps: row.worker_stddev_tps ?? null,
    spec_drafted: row.spec_drafted ?? undefined,
    spec_accepted: row.spec_accepted ?? undefined,
    method_version: row.method_version ?? null,
    n_depth: row.n_depth ?? 0,
    config_hash: row.config_hash,
    prompt_offset: row.prompt_offset,
    spec_type: row.spec_type,
    spec_n_max: row.spec_n_max,
    spec_n_min: row.spec_n_min,
    speedup: row.speedup,
    speedup_status: (row.speedup_status as ResultRow["speedup_status"]) ?? null,
    concurrency: row.concurrency,
    gpu_temp_c_max: row.gpu_temp_c_max,
    gpu_clock_mhz_min: row.gpu_clock_mhz_min,
    gpu_clock_samples: row.gpu_clock_samples ? safeParseNumberArray(row.gpu_clock_samples) ?? null : null,
    cpu_isa: row.cpu_isa,
    imported_bundle_id: row.imported_bundle_id,
    import_opt_in: row.import_opt_in === 1,
    ttft_ms_p50: row.ttft_ms_p50,
    ttft_ms_p95: row.ttft_ms_p95,
    ttft_n: row.ttft_n,
    e2e_ms_mean: row.e2e_ms_mean,
    worker_id: row.worker_id,
    llama_cpp_build: row.llama_cpp_build,
    engine: (row.engine as EngineKind | null) ?? null,
    raw_json_path: row.raw_json_path ?? undefined,
    created_at: row.created_at,
  };
}

// Builds the *physical-column* subset of ResultRow -- deliberately excludes
// backend_type/backend_device_name, which aren't physical columns on
// `results` at all (see ResultRow's own doc comment: they're a JOIN done in
// getResultsForTest, only known once a row is read back with its parent run,
// never at insert time here).
export function buildResultRow(
  runId: string,
  modelId: string,
  idx: number,
  r: IngestResultInput
): Omit<ResultRow, "backend_type" | "backend_device_name"> {
  // RESULT_PROVENANCE_PLAN.md Phase 3 -- one formula for every stored row's
  // statistics, whichever worker version computed them.
  const stats = reconcileRowStats(r);
  if (stats.stats_mismatch === 1) {
    log.warn(
      `result stats recomputed for run ${runId} item ${idx} ${r.test_type}: worker sent avg ${r.avg_tps} ± ${r.stddev_tps}, ` +
        `its own clean samples give ${stats.avg_tps} ± ${stats.stddev_tps}`
    );
  }
  return {
    id: uuid(),
    run_id: runId,
    idx,
    model_id: modelId,
    test_type: r.test_type,
    n_prompt: r.n_prompt,
    n_gen: r.n_gen,
    n_threads: r.n_threads,
    n_gpu_layers: r.n_gpu_layers,
    batch_size: r.batch_size,
    ubatch_size: r.ubatch_size,
    cache_type_k: r.cache_type_k,
    cache_type_v: r.cache_type_v,
    flash_attn: r.flash_attn,
    mtp: r.mtp,
    // Defaults to 0 for a version-skewed worker that predates this field --
    // see shared/types.ts's IngestResultInput.n_gpu_layers_draft and
    // schema.sql's matching column default.
    n_gpu_layers_draft: r.n_gpu_layers_draft ?? 0,
    // Same reasoning as n_gpu_layers_draft above.
    n_cpu_moe: r.n_cpu_moe ?? 0,
    avg_tps: stats.avg_tps,
    stddev_tps: stats.stddev_tps,
    ram_peak_mib: r.ram_peak_mib,
    vram_peak_mib: r.vram_peak_mib,
    ram_avg_mib: r.ram_avg_mib,
    vram_avg_mib: r.vram_avg_mib,
    ram_free_before_mib: r.ram_free_before_mib,
    vram_free_before_mib: r.vram_free_before_mib,
    system_memory_total_mb: r.system_memory_total_mb,
    gpu_memory_total_mb: r.gpu_memory_total_mb,
    gpu_memory_total_accuracy: r.gpu_memory_total_accuracy,
    gpu_memory_total_source: r.gpu_memory_total_source,
    gpu_memory_free_start_accuracy: r.gpu_memory_free_start_accuracy,
    gpu_memory_free_start_source: r.gpu_memory_free_start_source,
    gpu_memory_model_avg_accuracy: r.gpu_memory_model_avg_accuracy,
    gpu_memory_model_avg_source: r.gpu_memory_model_avg_source,
    gpu_memory_model_peak_accuracy: r.gpu_memory_model_peak_accuracy,
    gpu_memory_model_peak_source: r.gpu_memory_model_peak_source,
    // Version-skew tolerant like every optional IngestResultInput field --
    // absent on an older worker, null from a current one with nothing to
    // measure on that backend (e.g. no per-process reading on Metal).
    gpu_memory_used_avg_mib: r.gpu_memory_used_avg_mib ?? null,
    gpu_memory_used_peak_mib: r.gpu_memory_used_peak_mib ?? null,
    // accuracy is always a concrete level, never null -- "unavailable" is
    // itself the valid value for "nothing measured", matching every other
    // accuracy field on this row (see shared/types.ts's GpuMemoryAccuracyLevel).
    gpu_memory_used_avg_accuracy: r.gpu_memory_used_avg_accuracy ?? "unavailable",
    gpu_memory_used_avg_source: r.gpu_memory_used_avg_source ?? null,
    gpu_memory_used_peak_accuracy: r.gpu_memory_used_peak_accuracy ?? "unavailable",
    gpu_memory_used_peak_source: r.gpu_memory_used_peak_source ?? null,
    gpu_memory_process_avg_mib: r.gpu_memory_process_avg_mib ?? null,
    gpu_memory_process_peak_mib: r.gpu_memory_process_peak_mib ?? null,
    gpu_memory_process_avg_accuracy: r.gpu_memory_process_avg_accuracy ?? "unavailable",
    gpu_memory_process_avg_source: r.gpu_memory_process_avg_source ?? null,
    gpu_memory_process_peak_accuracy: r.gpu_memory_process_peak_accuracy ?? "unavailable",
    gpu_memory_process_peak_source: r.gpu_memory_process_peak_source ?? null,
    ram_total_used_avg_mib: r.ram_total_used_avg_mib ?? null,
    ram_total_used_peak_mib: r.ram_total_used_peak_mib ?? null,
    gpu_memory_shared_peak_mib: r.gpu_memory_shared_peak_mib ?? null,
    gpu_memory_host_pinned_mib: r.gpu_memory_host_pinned_mib ?? null,
    gpu_memory_cpu_mapped_mib: r.gpu_memory_cpu_mapped_mib ?? null,
    gpu_layers_loaded: r.gpu_layers_loaded,
    total_model_layers: r.total_model_layers,
    gpu_layers_loaded_draft: r.gpu_layers_loaded_draft ?? null,
    total_model_layers_draft: r.total_model_layers_draft ?? null,
    // Version-skew tolerant like every optional IngestResultInput field:
    // absent on an older worker, null from a current one with nothing to
    // estimate (no offload claim, or no buffer report to derive from).
    gpu_layers_resident_est: r.gpu_layers_resident_est ?? null,
    // Same version-skew tolerance -- the draft companion's own estimate,
    // null on every non-MTP row (no draft buffer lines to derive from).
    gpu_layers_resident_est_draft: r.gpu_layers_resident_est_draft ?? null,
    sample_count: stats.sample_count ?? undefined,
    suspect_count: stats.suspect_count ?? undefined,
    suspect_samples: r.suspect_samples,
    repeat_samples: r.repeat_samples,
    clean_samples: r.clean_samples,
    repeats_requested: r.repeats_requested ?? null,
    repeats_complete: stats.repeats_complete == null ? null : stats.repeats_complete === 1,
    stats_mismatch: stats.stats_mismatch == null ? null : stats.stats_mismatch === 1,
    worker_avg_tps: stats.worker_avg_tps,
    worker_stddev_tps: stats.worker_stddev_tps,
    spec_drafted: r.spec_drafted,
    spec_accepted: r.spec_accepted,
    method_version: r.method_version ?? null,
    n_depth: r.n_depth ?? 0,
    prompt_offset: r.prompt_offset ?? null,
    spec_type: r.spec_type ?? null,
    spec_n_max: r.spec_n_max ?? null,
    spec_n_min: r.spec_n_min ?? null,
    concurrency: r.concurrency ?? null,
    gpu_temp_c_max: r.gpu_temp_c_max ?? null,
    gpu_clock_mhz_min: r.gpu_clock_mhz_min ?? null,
    gpu_clock_samples: r.gpu_clock_samples ?? null,
    cpu_isa: r.cpu_isa ?? null,
    ttft_ms_p50: r.ttft_ms_p50 ?? null,
    ttft_ms_p95: r.ttft_ms_p95 ?? null,
    ttft_n: r.ttft_n ?? null,
    e2e_ms_mean: r.e2e_ms_mean ?? null,
    speedup: null,
    speedup_status: null,
    raw_json_path: undefined,
    created_at: Date.now(),
  };
}

export function configHashInputFromResult(
  row: Omit<ResultRow, "backend_type" | "backend_device_name">,
  r: IngestResultInput,
  engine: EngineKind
): ConfigHashInput {
  return {
    n_prompt: row.n_prompt,
    n_gen: row.n_gen,
    n_depth: row.n_depth ?? 0,
    threads: row.n_threads,
    n_gpu_layers: row.n_gpu_layers,
    batch_size: row.batch_size,
    ubatch_size: row.ubatch_size,
    cache_type_k: row.cache_type_k,
    cache_type_v: row.cache_type_v,
    flash_attn: row.flash_attn,
    n_gpu_layers_draft: row.n_gpu_layers_draft,
    n_cpu_moe: row.n_cpu_moe,
    engine,
    concurrency: row.concurrency ?? undefined,
  };
}

export function deriveEngineForResult(
  row: Pick<ResultRow, "mtp">,
  run: Test
): EngineKind {
  if (row.mtp === "on") return "server";
  // The optimization flow's thread sweep rides kind "runtime" but measures
  // with llama-bench.
  if (run.kind === "runtime" && (run.config as TestConfig | undefined)?.thread_sweep) return "bench";
  if (run.kind === "runtime" || run.kind === "probe") return "server";
  return engineFromItem({ mtp: row.mtp });
}

interface TwinCandidateRow {
  id: string;
  avg_tps: number | null;
  suspect_count: number | null;
  sample_count: number | null;
  spec_drafted: number | null;
  spec_accepted: number | null;
  prompt_offset: number | null;
  method_version: number | null;
  speedup_status: string | null;
  mtp: string;
}

// §0.8 twin join -- a speculative {server, spec} row pairs with its
// {server, off} baseline on (root_run_id, config_hash, test_type, n_depth),
// where config_hash excludes the spec fields. Both sides must also match on
// prompt_offset and method_version; any mismatch or unverifiable input makes
// the pair `unverified`, no counterpart at all is `unavailable`.
export function markSpeedupStatuses(
  database: ReturnType<typeof getDb>,
  insertedRowId: string,
  hash: string,
  engine: EngineKind,
  wallClockFallback: boolean
): void {
  const inserted = database
    .prepare(
      `SELECT id, run_id, test_type, COALESCE(n_depth, 0) AS n_depth, mtp, avg_tps,
              suspect_count, sample_count, spec_drafted, spec_accepted, prompt_offset, method_version, speedup_status
       FROM results WHERE id = ?`
    )
    .get(insertedRowId) as (TwinCandidateRow & { run_id: string; test_type: string; n_depth: number }) | undefined;
  if (!inserted) return;
  const rootId = (
    database.prepare(`SELECT COALESCE(root_run_id, id) AS root FROM runs WHERE id = ?`).get(inserted.run_id) as {
      root: string;
    }
  ).root;

  const insertedIsSpec = inserted.mtp === "on";
  const insertedIsServerBaseline = engine === "server" && inserted.mtp !== "on";
  if (!insertedIsSpec && !insertedIsServerBaseline) return;

  const update = database.prepare(`UPDATE results SET speedup = ?, speedup_status = ? WHERE id = ?`);

  const findTwin = (mtpFilter: string): TwinCandidateRow | undefined =>
    database
      .prepare(
        `SELECT r.id, r.avg_tps, r.suspect_count, r.sample_count, r.spec_drafted, r.spec_accepted,
                r.prompt_offset, r.method_version, r.speedup_status, r.mtp
         FROM results r JOIN runs ON runs.id = r.run_id
         WHERE COALESCE(runs.root_run_id, runs.id) = ?
           AND r.config_hash IS ? AND r.test_type = ? AND COALESCE(r.n_depth, 0) = ?
           AND r.mtp ${mtpFilter}
         ORDER BY r.created_at DESC LIMIT 1`
      )
      .get(rootId, hash, inserted.test_type, inserted.n_depth) as TwinCandidateRow | undefined;

  const spec = insertedIsSpec ? inserted : findTwin("= 'on'");
  const baseline = insertedIsSpec ? findTwin("!= 'on'") : inserted;
  if (!spec || !baseline) {
    if (wallClockFallback) update.run(null, "unverified", inserted.id);
    else if (inserted.speedup_status == null && insertedIsSpec) update.run(null, "unavailable", inserted.id);
    return;
  }

  let status: "ok" | "unverified" = "ok";
  const suspectOnly = (r: TwinCandidateRow): boolean =>
    r.sample_count != null && r.sample_count > 0 && (r.suspect_count ?? 0) >= (r.sample_count ?? 0);
  if (suspectOnly(spec) || suspectOnly(baseline)) status = "unverified";
  if ((spec.spec_drafted != null && spec.spec_drafted === 0) || (spec.spec_accepted != null && spec.spec_accepted === 0)) {
    status = "unverified";
  }
  if (spec.prompt_offset !== baseline.prompt_offset) status = "unverified";
  if ((spec.method_version ?? null) !== (baseline.method_version ?? null)) status = "unverified";
  if (spec.speedup_status === "unverified" || baseline.speedup_status === "unverified" || wallClockFallback) {
    status = "unverified";
  }

  const ratio =
    baseline.avg_tps != null && spec.avg_tps != null && baseline.avg_tps > 0 && spec.avg_tps > 0
      ? spec.avg_tps / baseline.avg_tps
      : null;
  for (const target of [spec.id, baseline.id]) {
    update.run(ratio, ratio == null ? "unavailable" : status, target);
  }
}

export const resultRepo = {
  // N1 curve read path -- a curve is a deterministic GROUPING over `results`,
  // not a table: rows sharing (model_id, worker_id, llama_cpp_build, engine,
  // method_version), ordered by effective context. idx_results_curve covers
  // exactly those five keys, so this stays an index range scan.
  // Serves the CALLER's own rows; other tenants' contributions only ever
  // surface through the consent-gated communityRepo aggregates, never here.
  listCurveRows(
    userId: string | undefined,
    modelId: string,
    filters: { workerId?: string; build?: string; engine?: string; methodVersion?: number | null }
  ): ResultRow[] {
    const rows = getDb()
      .prepare(
        `SELECT results.*, runs.llama_cpp_backend AS backend_type,
                runs.backend_device_name AS backend_device_name
         FROM results
         JOIN runs ON runs.id = results.run_id
         WHERE results.model_id = ?
           AND (? IS NULL OR results.user_id = ?)
           AND (? IS NULL OR results.worker_id = ?)
           AND (? IS NULL OR results.llama_cpp_build = ?)
           AND (? IS NULL OR results.engine = ?)
           AND (? IS NULL OR results.method_version = ?)
         ORDER BY results.created_at ASC, results.id ASC`
      )
      .all(
        modelId,
        userId ?? null,
        userId ?? null,
        filters.workerId ?? null,
        filters.workerId ?? null,
        filters.build ?? null,
        filters.build ?? null,
        filters.engine ?? null,
        filters.engine ?? null,
        filters.methodVersion ?? null,
        filters.methodVersion ?? null
      ) as (ResultRowRaw & { backend_type: Backend; backend_device_name: string | null })[];
    return rows.map((row) => ({
      ...mapResult(row),
      backend_type: row.backend_type,
      backend_device_name: row.backend_device_name,
    }));
  },

  // backend_type/backend_device_name are denormalized from the parent run
  // here, not physical columns on `results` itself -- see ResultRow's own
  // doc comment for why (backend can't vary between one run's own items,
  // so repeating an identical string on every row would be pure noise).
  // Mirrors worker_name's own existing JOIN in the CSV/MD export
  // (server/src/routes/results.ts).
  getResultsForTest(runId: string): ResultRow[] {
    const rows = getDb()
      .prepare(
        `SELECT r.*, runs.llama_cpp_backend AS backend_type, runs.backend_device_name AS backend_device_name
         FROM results r
         JOIN runs ON runs.id = r.run_id
         WHERE r.run_id = ?
         ORDER BY r.created_at ASC`
      )
      .all(runId) as ResultRowRaw[];
    return rows.map(mapResult);
  },
};
