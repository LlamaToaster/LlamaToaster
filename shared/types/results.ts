// Measured result rows, as stored and as reported by a worker.

import type { EngineKind } from "../engineSpec.js";
import type { Backend } from "./backends.js";
import type { GpuMemoryAccuracyLevel, GpuMemoryMeasurementSource } from "./measurement.js";

export const SPEEDUP_STATUSES = ["ok", "unverified", "unavailable"] as const;
export type SpeedupStatus = (typeof SPEEDUP_STATUSES)[number];

export type TestType = "pp" | "tg" | "pg";

export interface ResultRow {
  id: string;
  run_id: string;
  // Matches the run_item this result came from, so a merged live/final table
  // in the client can join a result back to its item without relying on
  // sweep-parameter matching (a degenerate sweep could contain duplicate
  // parameter tuples). Not part of IngestResultInput -- the server already
  // knows idx as a route/repo parameter, no need to round-trip it through
  // the worker payload.
  idx: number;
  model_id: string;
  // The backend/device that actually produced this result -- denormalized
  // from the parent run (runs.llama_cpp_backend/backend_device_name, see
  // Test's own doc comments) via a JOIN in server/src/db/repo.ts's
  // getResultsForRun, not stored per-row: a run's backend can't vary between
  // its own items. backend_device_name is null exactly when the run's
  // two-tier detection (see Test) hasn't captured one at all.
  backend_type: Backend;
  backend_device_name: string | null;
  test_type: TestType;
  n_prompt: number;
  n_gen: number;
  // KV-prefill depth (llama-bench -d) -- always 0 on server-engine rows
  // (§0.2's depth rule). NULL on rows predating the column; reads as 0.
  n_depth?: number | null;
  n_threads: number;
  // §0.1 -- stamped by the worker on every ingested row. NULL = pre-v8-core
  // methodology. Rows of different vintages are never averaged together in
  // scoring or curves.
  method_version?: number | null;
  // §0.8 -- the canonical configuration hash (§0.4), which excludes spec
  // fields; the exclusion is what makes twin joins work. Written by the
  // server wherever the twin join needs it (speculative + baseline pairs).
  config_hash?: string | null;
  prompt_offset?: number | null;
  spec_type?: string | null;
  spec_n_max?: number | null;
  spec_n_min?: number | null;
  speedup?: number | null;
  speedup_status?: SpeedupStatus | null;
  // N5 -- concurrent streaming slots this row measured (1 = solo). NULL on
  // ordinary rows.
  concurrency?: number | null;
  // M6 -- adapter peak temperature and lowest sampled sclk, plus the sample
  // series itself (~6s cadence, JSON number[]; prunable 30 days after
  // ingest -- detection already ran at ingest time, aggregates persist).
  gpu_temp_c_max?: number | null;
  gpu_clock_mhz_min?: number | null;
  gpu_clock_samples?: number[] | null;
  // N6 -- llama.cpp startup-banner ISA provenance for CPU-bound rows.
  cpu_isa?: string | null;
  // MEASURED streamed time-to-first-token, milliseconds. Null on llama-bench
  // rows (no request lifecycle) and on rows predating the streamed clock --
  // the UI falls back to the derived n_prompt/pp estimate there and says so.
  // ttft_n is the sample count: a choreographed curve point (N1) is
  // single-shot by construction and renders as such, never as a p50/p95.
  ttft_ms_p50?: number | null;
  ttft_ms_p95?: number | null;
  ttft_n?: number | null;
  e2e_ms_mean?: number | null;
  // N7 -- non-null on a row that arrived through an import. Such rows are
  // badged wherever they appear and never merge into local profile scoring
  // unless the importer opted in for that specific bundle.
  imported_bundle_id?: string | null;
  import_opt_in?: boolean;
  // Denormalized from the parent run at insert time so the curve read path
  // (N1) can be an index range scan over its exact grouping keys
  // (idx_results_curve) rather than a five-way JOIN. NULL on legacy rows.
  worker_id?: string | null;
  llama_cpp_build?: string | null;
  engine?: EngineKind | null;
  // The requested -ngl value for this combination -- already equivalent to
  // the spec's "gpu_layers_requested", so that's not a separate field. See
  // gpu_layers_loaded/total_model_layers below for what actually happened.
  n_gpu_layers: number;
  batch_size: number;
  ubatch_size: number;
  cache_type_k: string;
  cache_type_v: string;
  flash_attn: string;
  mtp: string;
  // See SweepConfig.n_gpu_layers_draft -- the requested value for this
  // combination's MTP/draft companion model, 0 on every row where it wasn't
  // applicable (mtp "off", a Qwen-style self-sufficient model, or a row
  // predating this column). Not narrowed further here since -- unlike
  // gpu_layers_loaded/total_model_layers below -- llama-server prints no
  // equivalent "draft offloaded X/Y" runtime line to confirm what actually
  // happened.
  n_gpu_layers_draft: number;
  // The requested --n-cpu-moe value -- see shared/sweep.ts's
  // SweepItem.n_cpu_moe. Request-only, like every other field on this row
  // except n_gpu_layers/n_gpu_layers_draft: llama.cpp prints no equivalent
  // confirmation line for how many layers' MoE experts actually landed on
  // CPU, only the "offloaded X/Y layers to GPU" line those two fields read.
  n_cpu_moe: number;
  avg_tps: number;
  stddev_tps: number;
  // Already equivalent to the spec's system_memory_model_peak_mb --
  // sampled RAM of the benchmark process, not renamed/duplicated since
  // that would touch 6+ files for zero functional gain.
  ram_peak_mib: number;
  // Already equivalent to the spec's gpu_memory_model_peak_mb, minus the
  // accuracy_level/measurement_source metadata -- see
  // gpu_memory_model_peak_accuracy/_source below for that.
  vram_peak_mib: number | null;
  // Already equivalent to the spec's system_memory_model_avg_mb.
  ram_avg_mib: number;
  // Already equivalent to the spec's gpu_memory_model_avg_mb -- see
  // gpu_memory_model_avg_accuracy/_source below for its metadata.
  vram_avg_mib: number | null;
  // Already equivalent to the spec's system_memory_free_start_mb.
  ram_free_before_mib: number | null;
  // Already equivalent to the spec's gpu_memory_free_start_mb -- see
  // gpu_memory_free_start_accuracy/_source below for its metadata.
  vram_free_before_mib: number | null;
  // Total system RAM (on Apple Silicon, total unified memory) -- a static
  // hardware fact, not sampled, so unlike the pairs above it has no
  // avg/peak/free_start variants and no accuracy/source metadata (the spec
  // scopes accuracy/provenance to GPU memory metrics only).
  system_memory_total_mb: number | null;
  // Total VRAM capacity (Metal: total unified memory, per the spec's
  // explicit "use total unified memory" instruction for that backend) --
  // see worker/src/vram.ts's per-backend readGpuMemory. Null + accuracy
  // "unavailable" on a cpu-backend run.
  gpu_memory_total_mb: number | null;
  // accuracy is always one of the 4 concrete levels, never absent -- it's
  // "unavailable" (not null) when the paired _mb value is null. Only source
  // (and the value itself) can genuinely be null.
  gpu_memory_total_accuracy: GpuMemoryAccuracyLevel;
  gpu_memory_total_source: GpuMemoryMeasurementSource | null;
  gpu_memory_free_start_accuracy: GpuMemoryAccuracyLevel;
  gpu_memory_free_start_source: GpuMemoryMeasurementSource | null;
  gpu_memory_model_avg_accuracy: GpuMemoryAccuracyLevel;
  gpu_memory_model_avg_source: GpuMemoryMeasurementSource | null;
  gpu_memory_model_peak_accuracy: GpuMemoryAccuracyLevel;
  gpu_memory_model_peak_source: GpuMemoryMeasurementSource | null;
  // Whole-adapter ("every process on the GPU combined") VRAM usage sampled
  // around the test -- avg and peak over the same interval that produced
  // vram_avg_mib/vram_peak_mib above. Always whole-GPU, never isolated to
  // the benchmark process; distinct from the gpu_memory_process_* pair
  // below, which is the benchmark process's own reading over that same
  // interval. All optional + undefined on rows from workers predating these
  // fields (older rows fall back to the vram_avg/vram_peak hybrid in the UI
  // and read "n/a" in the CSV) -- see the accuracy/source fields for the
  // honest labeling of what each stream actually measures.
  gpu_memory_used_avg_mib?: number | null;
  gpu_memory_used_peak_mib?: number | null;
  gpu_memory_used_avg_accuracy?: GpuMemoryAccuracyLevel;
  gpu_memory_used_avg_source?: GpuMemoryMeasurementSource | null;
  gpu_memory_used_peak_accuracy?: GpuMemoryAccuracyLevel;
  gpu_memory_used_peak_source?: GpuMemoryMeasurementSource | null;
  // The benchmark process's own VRAM usage (worker/src/vram.ts's per-backend
  // per-process readers: nvidia-smi --query-compute-apps, Windows' WDDM
  // "GPU Process Memory" counter, rocm-smi --showpids / amdgpu fdinfo).
  // Null + accuracy "unavailable" whenever the backend has no per-process
  // reading (Metal) or the driver never caught up to the process.
  gpu_memory_process_avg_mib?: number | null;
  gpu_memory_process_peak_mib?: number | null;
  gpu_memory_process_avg_accuracy?: GpuMemoryAccuracyLevel;
  gpu_memory_process_avg_source?: GpuMemoryMeasurementSource | null;
  gpu_memory_process_peak_accuracy?: GpuMemoryAccuracyLevel;
  gpu_memory_process_peak_source?: GpuMemoryMeasurementSource | null;
  // Whole-system RAM usage (every process combined, si.mem().active) sampled
  // over the same interval as ram_avg_mib/ram_peak_mib (which remain the
  // benchmark process's own figures). Plain numbers -- RAM has no
  // accuracy/source metadata, same as every other RAM figure on this row.
  ram_total_used_avg_mib?: number | null;
  ram_total_used_peak_mib?: number | null;
  // The benchmark process's peak system-RAM-backed GPU allocation (WDDM
  // "Shared Usage" / amdgpu GTT): what silently spilled out of VRAM.
  gpu_memory_shared_peak_mib?: number | null;
  // llama.cpp's *_Host buffers, which the shared figure includes by design, and
  // its CPU_Mapped model buffers, which it never sees.
  gpu_memory_host_pinned_mib?: number | null;
  gpu_memory_cpu_mapped_mib?: number | null;
  // Actual GPU layers loaded and the model's real total layer count, both
  // read from llama.cpp's own runtime output (worker/src/bench.ts's
  // parseOffloadLayers, scraping "load_tensors: offloaded X/Y layers to
  // GPU") -- never inferred/calculated. total_model_layers is deliberately
  // NOT sourced from models.metadata.n_layer: confirmed live that llama.cpp's
  // runtime Y equals the GGUF's real layer count + 1 (the output layer), a
  // different number under a different counting convention. Both null when
  // the model failed to load before this line was ever printed, or on a
  // build too old to support the verbosity flag this requires.
  gpu_layers_loaded: number | null;
  total_model_layers: number | null;
  // The MTP/draft companion model's OWN actual offload, read from its own
  // separate "load_tensors: offloaded X/Y layers to GPU" line -- llama-server
  // prints one such line per model it loads, and an MTP item loads two (the
  // base model and its --model-draft companion). Only ever populated by the
  // llama-server/MTP path (worker/src/serverBench.ts via
  // worker/src/bench.ts's parseOffloadLayers, which disambiguates the two
  // lines by total layer count -- a draft/companion model is always far
  // smaller than the base model it's paired with). Both undefined on every
  // non-MTP row (nothing to report) and on an MTP row where the draft
  // model's own line wasn't captured (e.g. a Qwen-style in-file MTP model
  // with no separate --model-draft load at all). gpu_layers_loaded/
  // total_model_layers above are always the *base* model's figures on an MTP
  // row, never the draft's -- these are the draft's own, so the two aren't
  // interchangeable.
  gpu_layers_loaded_draft?: number | null;
  total_model_layers_draft?: number | null;
  // Worker-derived ESTIMATE of how many of gpu_layers_loaded's layers were
  // actually VRAM-resident -- computed on EVERY run (not just suspicious
  // ones) whenever llama.cpp's own post-allocation buffer report is
  // available (see worker/src/bench.ts's parseModelBufferSizes), or from the
  // VRAM-discrepancy heuristic on a run where that report was missing and
  // the claim looked wrong. llama.cpp's own count above reflects buffer
  // *assignment*, never residency, and Windows can silently back those
  // assignments with system RAM instead of erroring on an oversubscribed
  // allocation -- confirmed on both NVIDIA/CUDA and AMD/Vulkan, so this isn't
  // a CUDA-specific quirk -- this is the "~" figure shown next to such a claim
  // so logs/UI/CSV can say
  // "claimed 33/33, ~=30 actually resident" instead of endorsing the claim.
  // Null whenever nothing was claimed (ngl=0 / cpu backend) or no buffer
  // report/baseline existed to derive a figure from. Base model only -- the
  // draft companion has its own gpu_layers_resident_est_draft.
  gpu_layers_resident_est?: number | null;
  // The MTP/draft companion model's own actually-resident estimate -- see
  // gpu_layers_resident_est above for the general meaning; this is the draft
  // model's own figure, derived only from its separately-attributed buffer
  // lines (the external VRAM sample can't split base vs draft). Optional +
  // undefined on every non-MTP row, same as gpu_layers_loaded_draft.
  gpu_layers_resident_est_draft?: number | null;
  // Only ever populated by the llama-server/MTP path (worker/src/serverBench.ts)
  // -- the llama-bench-CLI path (bench.ts) does its own internal repeat
  // averaging and never sees individual readings, so these stay undefined
  // there. sample_count is every repeat that produced a computable reading
  // for this test_type (clean + suspect); suspect_count is the subset of
  // those flagged implausible (see MAX_PLAUSIBLE_*_TOKENS_PER_SECOND in
  // serverBench.ts) and excluded from avg_tps/stddev_tps *unless* every
  // single reading was suspect, in which case avg_tps/stddev_tps falls back
  // to averaging the suspect readings anyway rather than silently omitting
  // this test_type's row entirely -- suspect_samples holds their raw values
  // either way, so a real number is always visible instead of vanishing.
  sample_count?: number;
  suspect_count?: number;
  suspect_samples?: number[];
  // Every individual repeat's computable reading (clean + suspect, in repeat
  // order) for this test_type -- only populated by the llama-server/MTP path,
  // same as sample_count/suspect_count/suspect_samples above. avg_tps/
  // stddev_tps are still the single number most call sites want; this is for
  // seeing per-run variance directly (e.g. in the CSV/JSON export) instead of
  // only the aggregate. suspect_samples is a subset of this array (the
  // flagged-implausible ones specifically); this array has no such flag per
  // element, just the raw per-repeat values in the order they were measured.
  repeat_samples?: number[];
  // RESULT_PROVENANCE_PLAN.md Phase 3 -- see shared/rowStats.ts. The clean
  // readings avg_tps/stddev_tps are computed from (the server recomputes
  // them at ingest); repeats_requested is how many repeats the item asked
  // for; repeats_complete is false when some repeats produced no reading at
  // all. stats_mismatch is true when the worker's own avg/stddev disagreed
  // with the recomputation, whose result is then the stored avg_tps/
  // stddev_tps, with the worker's figures kept in worker_avg_tps/
  // worker_stddev_tps. All undefined/null on rows predating them.
  clean_samples?: number[];
  repeats_requested?: number | null;
  repeats_complete?: boolean | null;
  stats_mismatch?: boolean | null;
  worker_avg_tps?: number | null;
  worker_stddev_tps?: number | null;
  // Only populated on the tg row of an MTP item (worker/src/serverBench.ts) --
  // llama-server's own /metrics speculative-decoding counters, the only
  // direct evidence the --spec-type draft-mtp draft head actually contributed
  // accepted tokens to this item's tg number rather than silently no-opping
  // (e.g. a bad/incompatible --model-draft file). Both undefined when
  // /metrics was unreachable or reported no counters at all -- a distinct,
  // worse condition than a present-but-zero spec_drafted, which means the
  // draft head loaded but never actually drafted anything.
  spec_drafted?: number;
  spec_accepted?: number;
  raw_json_path?: string;
  created_at: number;
}

export interface IngestResultInput {
  test_type: TestType;
  n_prompt: number;
  n_gen: number;
  // Optional (version-skew tolerant): KV-prefill depth, llama-bench only.
  n_depth?: number;
  n_threads: number;
  n_gpu_layers: number;
  batch_size: number;
  ubatch_size: number;
  cache_type_k: string;
  cache_type_v: string;
  flash_attn: string;
  mtp: string;
  // Optional (unlike every other field here): an older worker that predates
  // this column simply won't send it. Defaulted to 0 server-side (see
  // server/src/db/repo.ts's buildResultRow) rather than required, so a
  // version-skewed worker's real results still get saved instead of the
  // whole item being rejected over one missing/new metric.
  n_gpu_layers_draft?: number;
  // See ResultRow.n_cpu_moe above. Optional like n_gpu_layers_draft above --
  // an older worker that predates this column simply won't send it,
  // defaulted to 0 server-side (server/src/db/repo.ts's buildResultRow)
  // rather than required.
  n_cpu_moe?: number;
  avg_tps: number;
  stddev_tps: number;
  ram_peak_mib: number;
  vram_peak_mib: number | null;
  ram_avg_mib: number;
  vram_avg_mib: number | null;
  ram_free_before_mib: number | null;
  vram_free_before_mib: number | null;
  // See the matching fields on ResultRow above -- backend_type/
  // backend_device_name are deliberately NOT here, since the server derives
  // both from the parent run (a JOIN, see repo.ts's getResultsForRun) rather
  // than trusting a per-item copy the worker would have to keep in sync.
  system_memory_total_mb: number | null;
  gpu_memory_total_mb: number | null;
  gpu_memory_total_accuracy: GpuMemoryAccuracyLevel;
  gpu_memory_total_source: GpuMemoryMeasurementSource | null;
  gpu_memory_free_start_accuracy: GpuMemoryAccuracyLevel;
  gpu_memory_free_start_source: GpuMemoryMeasurementSource | null;
  gpu_memory_model_avg_accuracy: GpuMemoryAccuracyLevel;
  gpu_memory_model_avg_source: GpuMemoryMeasurementSource | null;
  gpu_memory_model_peak_accuracy: GpuMemoryAccuracyLevel;
  gpu_memory_model_peak_source: GpuMemoryMeasurementSource | null;
  // Whole-adapter and per-process VRAM usage avg/peak, plus whole-system RAM
  // usage avg/peak -- see the matching fields on ResultRow above. All
  // optional (an older worker that predates these fields simply won't send
  // them), and each value is nullable when the stream couldn't be measured
  // on that backend (e.g. no per-process reading on Metal).
  gpu_memory_used_avg_mib?: number | null;
  gpu_memory_used_peak_mib?: number | null;
  gpu_memory_used_avg_accuracy?: GpuMemoryAccuracyLevel;
  gpu_memory_used_avg_source?: GpuMemoryMeasurementSource | null;
  gpu_memory_used_peak_accuracy?: GpuMemoryAccuracyLevel;
  gpu_memory_used_peak_source?: GpuMemoryMeasurementSource | null;
  gpu_memory_process_avg_mib?: number | null;
  gpu_memory_process_peak_mib?: number | null;
  gpu_memory_process_avg_accuracy?: GpuMemoryAccuracyLevel;
  gpu_memory_process_avg_source?: GpuMemoryMeasurementSource | null;
  gpu_memory_process_peak_accuracy?: GpuMemoryAccuracyLevel;
  gpu_memory_process_peak_source?: GpuMemoryMeasurementSource | null;
  ram_total_used_avg_mib?: number | null;
  ram_total_used_peak_mib?: number | null;
  // The benchmark process's peak system-RAM-backed GPU allocation (WDDM
  // "Shared Usage" / amdgpu GTT): what silently spilled out of VRAM.
  gpu_memory_shared_peak_mib?: number | null;
  // llama.cpp's *_Host buffers, which the shared figure includes by design, and
  // its CPU_Mapped model buffers, which it never sees.
  gpu_memory_host_pinned_mib?: number | null;
  gpu_memory_cpu_mapped_mib?: number | null;
  gpu_layers_loaded: number | null;
  total_model_layers: number | null;
  // See the matching fields on ResultRow above -- the MTP/draft companion
  // model's own actual offload, distinct from gpu_layers_loaded/
  // total_model_layers above (always the base model's).
  gpu_layers_loaded_draft?: number | null;
  total_model_layers_draft?: number | null;
  // Optional (like n_gpu_layers_draft/n_cpu_moe above) so a version-skewed
  // worker that predates this field simply won't send it -- and null when a
  // current worker had nothing to estimate (no offload claim, or no buffer
  // report to derive the figure from). Sent on every ordinary row whenever
  // an actual-resident estimate was computable -- see
  // ResultRow.gpu_layers_resident_est and shared/vramEstimate.ts.
  gpu_layers_resident_est?: number | null;
  // See the matching fields on ResultRow above -- the draft companion's own
  // actually-resident estimate, sent only by the llama-server/MTP path and
  // only when the draft model's own buffer lines were captured. Optional
  // like gpu_layers_resident_est above (version-skew tolerant).
  gpu_layers_resident_est_draft?: number | null;
  sample_count?: number;
  suspect_count?: number;
  suspect_samples?: number[];
  repeat_samples?: number[];
  // RESULT_PROVENANCE_PLAN.md Phase 3 (shared/rowStats.ts): the readings
  // avg_tps/stddev_tps were computed from, suspect ones excluded, and how
  // many repeats the item asked for. Optional -- an older worker sends
  // neither and its row is stored as before.
  clean_samples?: number[];
  repeats_requested?: number;
  spec_drafted?: number;
  spec_accepted?: number;
  // §0.1 -- worker-stamped methodology version. Absent on an older worker;
  // the server stores NULL then (pre-v8-core methodology).
  method_version?: number;
  // §0.8 -- pinned prompt-content offset each server row records (the
  // working offset from serverBench's retry ladder). Both sides of a twin
  // join must match on it.
  prompt_offset?: number | null;
  // §0.8 -- speculative configuration actually in force for this row.
  spec_type?: string | null;
  spec_n_max?: number | null;
  spec_n_min?: number | null;
  // Set by the llama-server path when a tg reading was recovered through
  // the wall-clock fallback rather than the server's own timers -- any
  // wall-clock-fallback side makes its speedup `unverified` (§0.8).
  wall_clock_fallback?: boolean;
  // M6 -- worker-derived at item end from its own sample buffer; the server
  // stores these verbatim and never re-derives them (one writer per column).
  gpu_temp_c_max?: number | null;
  gpu_clock_mhz_min?: number | null;
  gpu_clock_samples?: number[] | null;
  // N6 -- llama.cpp startup-banner ISA provenance for CPU-bound rows.
  cpu_isa?: string | null;
  // N5 -- concurrent streaming slots this row measured.
  concurrency?: number;
  // Measured streamed TTFT / end-to-end latency (llama-server path only).
  ttft_ms_p50?: number | null;
  ttft_ms_p95?: number | null;
  ttft_n?: number | null;
  e2e_ms_mean?: number | null;
}
