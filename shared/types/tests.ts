// Tests and their items: configuration, status, live progress and the trigger request.

import type { ProbeGranularity, ProbeMode } from "../probeLadder.js";
import type { Backend } from "./backends.js";
import type { KneeSpec } from "./jobs.js";
import type { IngestResultInput } from "./results.js";

// N2 added 'probe'; N4's quality measurement gets its own kind too, for the
// same reason -- a single perplexity measurement is not a sweep, and folding
// it into the 'standalone' (NULL) bucket would make it collide with the
// duplicate-trigger guard against unrelated standalone runs on the same
// (user, model, worker) triple.
// "fit" is the optimization flow's llama-fit-params map (no model load).
export const TEST_KINDS = ["tuning", "refine", "sweep", "runtime", "probe", "quality", "fit"] as const;
export type TestKind = (typeof TEST_KINDS)[number];

// §0.5 budgets.
export const MAX_SWEEP_ITEMS = 20_000;
export const WARN_SWEEP_ITEMS = 4_096;
export const MAX_AXIS_VALUES = 64;
export const MIN_REPEATS = 1;
export const MAX_REPEATS = 25;
export const MAX_CHAIN_DEPTH = 3;
export const MAX_ACTIVE_ROOTS_PER_USER = 3;

export interface SweepConfig {
  model_id: string;
  n_prompt: number[];
  n_gen: number[];
  threads: number[];
  n_gpu_layers: number[];
  batch_size: number[];
  ubatch_size: number[];
  cache_type_k: string[];
  cache_type_v: string[];
  // Optional COUPLED (K,V) pairs, e.g. shared/goals.ts's KV_PRESET_PAIRS.
  // When present and non-empty, expandSweep iterates these pairs directly
  // instead of the full cross product of cache_type_k x cache_type_v --
  // needed because a curated preset list is deliberately NOT rectangular
  // (e.g. it can include q8_0/f16 without also including every other
  // K x V combination those two axes would otherwise imply). cache_type_k/
  // cache_type_v should still be set to the pairs' own K/V values for
  // callers that only read the plain axis arrays (e.g. display labels);
  // they no longer independently drive expansion once pairs are given.
  cache_type_pairs?: Array<readonly [string, string]>;
  flash_attn: string[];
  // "on"/"off" -- whether to run this combo's benchmark via llama-server
  // with --spec-type draft-mtp instead of the normal llama-bench path. See
  // worker/src/serverBench.ts; llama-bench itself has no MTP support at all.
  mtp: string[];
  // GPU layers offloaded for the MTP/draft companion model -- llama-server's
  // -ngld/--n-gpu-layers-draft, swept independently of the base model's own
  // -ngl. See shared/sweep.ts's SweepItem.n_gpu_layers_draft for why it's
  // still a required field even on combos where it's a no-op.
  n_gpu_layers_draft: number[];
  // llama.cpp's --n-cpu-moe N -- see shared/sweep.ts's SweepItem.n_cpu_moe.
  n_cpu_moe: number[];
  // KV-prefill depth (llama-bench's -d) -- llama-bench only; sweep validation
  // rejects n_depth > 0 for any server-engine pair (§0.2's depth rule).
  // Optional so legacy payloads keep validating; expandSweep defaults [0].
  n_depth?: number[];
  // N5 -- concurrent streaming slots (server engine only; llama-bench has no
  // request lifecycle). Optional so legacy payloads keep validating.
  concurrency?: number[];
  repeats: number;
}

export interface TestConfig {
  model_id: string;
  // Which registered model to pass as llama-server's --model-draft when any
  // sweep item has mtp "on" and the base model's own mtp_layers isn't set
  // (i.e. a Gemma-4-style base model that needs a separate companion file
  // rather than Qwen-style in-file MTP). A single fixed choice for the whole
  // run, not swept -- unlike flash_attn, "which draft model" isn't something
  // that makes sense to toggle per combination.
  mtp_model_id?: string;
  // Index into backendVisibleGpus(hardware.gpu, effectiveBackend) -- NOT a
  // raw index into HardwareInfo.gpu -- where effectiveBackend is
  // main_gpu_backend below when set, otherwise the worker's own default
  // backend. Restricts this run to that one GPU on a multi-GPU worker,
  // forwarded to llama-bench/llama-server as `-sm none -mg <index>` (see
  // worker/src/bench.ts and worker/src/serverBench.ts's buildArgs).
  // Undefined means "let llama.cpp use its own default" (split across every
  // visible GPU) -- same as before this field existed. Meaningless (ignored)
  // on a single-GPU or cpu-only worker.
  main_gpu?: number;
  // Set only when main_gpu names a GPU the worker's own default backend
  // can't see at all (e.g. an Intel iGPU on a worker whose default backend
  // is cuda) and the user confirmed switching for this run -- see
  // client/src/pages/NewRun.tsx's GPU picker and server/src/routes/runs.ts's
  // ensureBuildForBackend. Tells the worker to run this sweep against a
  // *different* installed build than whatever's currently its persisted
  // "active" one, without changing that persisted default -- see worker/
  // src/index.ts's /run handler, main_gpu_build_tag on the wire payload it
  // actually receives (this field alone isn't enough; the server resolves
  // and installs the specific tag before dispatch). Undefined means "use
  // the worker's own default backend," same as before this field existed.
  main_gpu_backend?: Backend;
  sweep: Omit<SweepConfig, "model_id">;
  // M2 -- the questionnaire's answers, stored verbatim so results stay
  // reproducible without reference to whatever the defaults were that day.
  // A skipped questionnaire leaves this undefined (byte-identical legacy
  // payload).
  goals?: import("../goals.js").GoalsConfig;
  // N6 -- steady-state option: discard the first M repeats at scoring time.
  // Recorded in configuration (never post-hoc trimming outside it); only
  // offered when repeats >= M + 3 so post-discard n still satisfies n >= 3.
  discard_first_repeats?: number;
  // N2 -- the probe spec this run verifies, stored verbatim so the ingestion
  // route derives the KV pair and placement from the RUN, never the payload.
  probe?: ProbeTriggerSpec;
  // N4 -- the quality spec this run measures, stored verbatim as a record of
  // intent (the ingestion route independently validates the worker's own
  // reported ctx/kv/dataset -- see QualityTriggerSpec's doc comment).
  quality?: QualityTriggerSpec;
  // N1 -- the context-curve point(s) this runtime run measures. One run
  // measures every uncovered ladder cell the "Measure missing points"
  // trigger priced together, so a click never fans out into N separate
  // runs that would collide with the §0.5 duplicate-trigger guard after
  // the first.
  curve_point?: CurvePointSpec;
  // N5 -- the concurrency ladder this runtime run walks.
  knee?: KneeSpec;
  // The context whose fill this sweep-stage run measures prefill along.
  fill_curve?: FillCurveSpec;
  // §0.5 -- chain depth of this run under its root (roots are depth 1).
  chain_depth?: number;
  // Optimization flow -- see TriggerPayload.
  fit_map?: import("../optimizeFlow.js").FitMapSpec;
  speed_run?: import("../speedRun.js").SpeedRunSpec;
  thread_sweep?: import("../speedRun.js").ThreadSweepSpec;
  flow_id?: string;
  flow_step?: FlowStep;
}

// "partial" -- some sweep items succeeded and some failed, distinct from a
// wholesale "failed" (nothing at all completed) or unstarted "running".
// "cancelled" -- the user stopped the run before every item finished,
// distinct from "failed" (which means something actually went wrong).
// "scheduled" -- triggered while its worker already had another run
// running (or queued) against it; sits in that worker's FIFO queue and
// flips to "running" on its own once the run ahead of it finalizes (see
// server/src/routes/runs.ts's dispatchScheduledRun).
export type TestStatus = "running" | "scheduled" | "done" | "partial" | "failed" | "cancelled";

export interface Test {
  id: string;
  // §0.5 -- denormalized at creation, immutable. Points at the run itself
  // for standalone runs; chain children point at their root. Chain-scoped
  // reads are indexed equality predicates (idx_runs_root).
  root_run_id?: string | null;
  // §0.5 -- 'tuning' | 'refine' | 'sweep' | 'runtime', NULL = standalone.
  // N2 adds 'probe'. Undefined on runs predating the column.
  kind?: TestKind | null;
  // N3 -- groups model-vs-model comparison members; null otherwise.
  comparison_id?: string | null;
  worker_name: string;
  // Which `workers` row dispatched this run -- see MULTIUSER_PLAN.md §1.2.
  // Undefined for runs predating the workers table, or whose worker was
  // later deleted (ON DELETE SET NULL). worker_name above stays the
  // point-in-time snapshot the export reads directly, independent of this.
  worker_id?: string;
  llama_cpp_build: string;
  llama_cpp_backend: Backend;
  // The specific GPU/CPU model llama.cpp itself reported (e.g. "AMD Radeon
  // RX 6600 XT", "NVIDIA RTX 4090", "Apple M4 Max", "CPU") -- distinct from
  // llama_cpp_backend above, which is only the backend *kind*. Two-tier: set
  // from the worker's own hardware detection as soon as the run starts
  // (always available), then upgraded once the first non-MTP item's
  // llama-bench JSON output reports its exact gpu_info string (see
  // worker/src/bench.ts) -- a run made entirely of MTP items never gets the
  // upgrade and keeps the first-tier value, since llama-server never prints
  // an equivalent device-enumeration line at any verbosity (confirmed live).
  // Undefined only for a run predating this field.
  backend_device_name?: string;
  model_id: string;
  model_filename?: string;
  config: TestConfig;
  status: TestStatus;
  error?: string;
  started_at: number;
  completed_at?: number;
  // Cheap aggregate counts over this run's run_items, for list views that
  // want a live "x/y done" chip without fetching the full item list.
  // items_total is 0 (not undefined) for runs predating run_items -- treat
  // 0 the same as "nothing to show a chip for".
  items_total?: number;
  items_done?: number;
  items_failed?: number;
  items_cancelled?: number;
}

// --- Per-item live progress (one llama-bench process per sweep combo) ---

export type TestItemStatus =
  | "queued"
  | "loading"
  | "processing"
  | "generating"
  | "benchmarking"
  | "done"
  | "failed"
  | "failed_oom"
  // Not a capacity/config failure -- llama-server rejected the model's own
  // generated output the same way at every placement tried (a
  // LlamaServerOutputError, see worker/src/runtimeBench.ts). Distinct from
  // failed/failed_oom so callers can tell "this model can't be tested at
  // all" apart from an ordinary too-slow/OOM outcome that a different
  // placement might still pass.
  | "failed_unsupported"
  // The worker's own idle-timeout watchdog killed the process (see
  // worker/src/bench.ts's runBench/classifyFailure) -- not a crash, not an
  // OOM, and not evidence the config doesn't work, just "this took longer
  // than the configured budget without making progress." Distinct from
  // failed/failed_oom so the UI can present it as informational (the item
  // may well have been about to finish) rather than as an error.
  | "failed_timeout"
  | "cancelled"
  // §0.7 -- an unsupported flag disables its axis (items become skipped with
  // a reason) rather than failing every item. Never measured; scoring's
  // eligibility gates treat skipped items as non-disqualifying.
  | "skipped";

const TERMINAL_TEST_ITEM_STATUSES = [
  "done",
  "failed",
  "failed_oom",
  "failed_unsupported",
  "failed_timeout",
  "cancelled",
  "skipped",
] as const;
export type TerminalTestItemStatus = (typeof TERMINAL_TEST_ITEM_STATUSES)[number];

export function isTerminalTestItemStatus(status: TestItemStatus): status is TerminalTestItemStatus {
  return (TERMINAL_TEST_ITEM_STATUSES as readonly string[]).includes(status);
}

export interface TestItem {
  id: string;
  run_id: string;
  idx: number;
  n_prompt: number;
  n_gen: number;
  n_depth: number;
  concurrency: number;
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
  status: TestItemStatus;
  detail?: string;
  ram_mib?: number | null;
  vram_mib?: number | null;
  ram_peak_mib?: number | null;
  vram_peak_mib?: number | null;
  ram_avg_mib?: number | null;
  vram_avg_mib?: number | null;
  ram_free_before_mib?: number | null;
  vram_free_before_mib?: number | null;
  // Measured per-repeat throughput from the most recently completed repeat
  // (see worker/src/jobs/sweepItem.ts's repeat-marker parsing) -- refined every
  // repeat, undefined until the first repeat of the current phase finishes.
  live_tps?: number | null;
  error?: string;
  started_at?: number;
  completed_at?: number;
}

// Fire-and-forget progress ticks -- worker sends these best-effort with a
// short timeout while an item is loading/running; losing one is harmless
// since the next tick or the terminal update below catches the DB up.
export interface TestItemTickInput {
  status: "loading" | "processing" | "generating" | "benchmarking";
  detail?: string;
  ram_mib?: number;
  vram_mib?: number | null;
  live_tps?: number | null;
  // Free-memory baseline, captured once right before the process spawns --
  // only meaningful on the very first tick for an item. The server persists
  // it with COALESCE-on-existing-value (same pattern as started_at) so later
  // ticks that omit it don't clobber it.
  ram_free_before_mib?: number;
  vram_free_before_mib?: number | null;
}

// Terminal per-item outcome -- worker sends these with retry-with-backoff
// (same posture as the old whole-run ingest they replace), since they're
// what permanently records history: a "done" result becomes a `results` row,
// a failure closes out that item with no result.
export interface TestItemTerminalInput {
  // "skipped" (§0.7): an unsupported flag disables its axis rather than
  // failing every item -- never measured, so scoring's eligibility gates
  // treat it as non-disqualifying.
  status: TerminalTestItemStatus;
  error?: string;
  // Tier-2 device-name upgrade (see Test.backend_device_name) -- only ever
  // sent alongside status "done" from the llama-bench path, when that item's
  // llama-bench JSON output included a gpu_info string (worker/src/jobs/sweepItem.ts's
  // runSweepItem). Absent on every other item; the server applies it as a
  // plain UPDATE onto the parent run, not per-item.
  backend_device_name?: string;
  // Peaks are worth recording even on a failure -- "climbed to 3.8GB then
  // died" is the whole story for an OOM. `results` (the tps metrics that
  // become `results` rows) only applies when status is "done" -- an array
  // since one llama-bench process can produce up to two rows for a single
  // sweep item (a pp row and a tg row) when both n_prompt and n_gen are set
  // without -pg, see worker/src/bench.ts's parseLlamaBench.
  ram_peak_mib?: number;
  vram_peak_mib?: number | null;
  ram_avg_mib?: number;
  vram_avg_mib?: number | null;
  results?: IngestResultInput[];
}

export type TestItemUpdateInput = TestItemTickInput | TestItemTerminalInput;

export function isTerminalTestItemInput(input: TestItemUpdateInput): input is TestItemTerminalInput {
  return isTerminalTestItemStatus(input.status);
}

export interface TriggerPayload {
  model_id: string;
  // The `workers.id` (UUID) to run against -- machines are identified by id,
  // not name, from Stage 1 onward (MULTIUSER_PLAN.md §1.16). A machine's
  // display name can be renamed without breaking anything that referenced it.
  worker_id: string;
  // See TestConfig.mtp_model_id -- same field, forwarded through the trigger
  // request rather than looked up server-side from anything else.
  mtp_model_id?: string;
  // See TestConfig.main_gpu -- same field, forwarded through unchanged.
  main_gpu?: number;
  // See TestConfig.main_gpu_backend -- same field, forwarded through
  // unchanged.
  main_gpu_backend?: Backend;
  sweep: Omit<SweepConfig, "model_id">;
  // M2 -- questionnaire answers, echoed on the created root run's config.
  goals?: import("../goals.js").GoalsConfig;
  // N6 -- steady-state discard, recorded in the stored configuration.
  discard_first_repeats?: number;
  // §0.5 -- run kind. Absent = standalone (NULL), byte-identical to legacy
  // payloads. 'probe' rides the `probe` block below; 'runtime' rides
  // `runtime_spec`.
  kind?: TestKind;
  // N2 -- probe-run trigger block (kind must be "probe"). Refused unless the
  // target worker advertises `probe-v1`.
  probe?: ProbeTriggerSpec;
  // N4 -- quality-run trigger block (kind must be "quality"). Refused unless
  // the target worker advertises `quality-v1`.
  quality?: QualityTriggerSpec;
  // N1 -- one context-curve point per runtime-kind run (kind must be
  // "runtime"). Refused unless the target worker advertises `curve-v1`.
  curve_point?: CurvePointSpec;
  // N5 -- the concurrency ladder (kind must be "runtime"). Rows land as
  // ordinary results with `concurrency` set; the knee is derived on read,
  // never a stored verdict.
  knee?: KneeSpec;
  // Prefill speed along one context's fill (kind must be "sweep") -- one
  // curve per sweep item. Refused unless the worker advertises `fill-curve-v1`.
  fill_curve?: FillCurveSpec;
  // N3 -- groups comparison members created through this same route; the
  // caller supplies a stable id shared by every member.
  comparison_id?: string;
  // §0.5 chains -- links this run into an existing root's chain (tune→refine
  // →sweep); the server resolves the parent's root and enforces depth ≤ 3.
  parent_run_id?: string;
  // N2 batching -- attaches this probe run as a sibling under an existing
  // probe root (kind must be "probe"; the target run must be kind "probe"
  // too), so several search modes fired from one "Run test" click collapse
  // into one row on the Runs list instead of each becoming its own root.
  // Deliberately separate from parent_run_id: a batch is a flat sibling
  // group, not a tuning->refine->sweep chain, so it carries none of that
  // path's chain_depth bookkeeping or its MAX_CHAIN_DEPTH limit -- a 5-mode
  // batch would otherwise hit that cap on its 4th member.
  probe_batch_root_id?: string;
  // Optimization flow (docs/plans/OPTIMIZATION_FLOW_REDESIGN.md). fit_map
  // rides kind "fit"; speed_run (steps 0/6) and thread_sweep (step T) ride
  // kind "runtime". flow_id ties the runs of one optimization session
  // together so the page can restore it from any device.
  fit_map?: import("../optimizeFlow.js").FitMapSpec;
  speed_run?: import("../speedRun.js").SpeedRunSpec;
  thread_sweep?: import("../speedRun.js").ThreadSweepSpec;
  flow_id?: string;
  flow_step?: FlowStep;
}

// Which step of the optimization flow a run is (docs/plans/OPTIMIZATION_FLOW_REDESIGN.md).
// kv_fit / kv_confirm / batch are the 7-step flow's KV and batch-size stages:
// the KV map rides kind "fit", the other two are speed runs.
export const FLOW_STEPS = ["baseline", "fit", "real_load", "threads", "confirm", "kv_fit", "kv_confirm", "batch"] as const;
export type FlowStep = (typeof FLOW_STEPS)[number];

export interface ProbeTriggerSpec {
  candidate_ctx: number;
  placement: { ngl: number; n_cpu_moe?: number; slots?: number };
  kv_pair: [string, string];
  // N2's search strategy -- see shared/probeLadder.ts. Both optional so an
  // older client keeps working: absent means the single-axis context search
  // over slider stops, which is what a probe did before modes existed.
  mode?: ProbeMode;
  granularity?: ProbeGranularity;
  // Optimization flow step 2 (frontier only). With ladder set the search
  // walks shared/moePlacement.ts's placement states and every rung's / stored
  // attempt's ngl is an INDEX into it; the worker loads that state's -ngl
  // and -ot. ctx_stops replaces the default 1k-doubling stops, seed opens
  // each stop at fit's answer and cap bounds it (both keyed by context).
  ladder?: import("../moePlacement.js").PlacementState[];
  ctx_stops?: number[];
  seed?: Record<string, number>;
  cap?: Record<string, number>;
  fa?: "on" | "off";
}

// N4 -- what a quality run was triggered to measure, echoed onto the run's
// own config the same way probe/curve_point/knee are (a record of intent for
// the UI/logs). The ingestion route (POST .../quality-result) still validates
// the worker's own reported ctx/kv/dataset independently -- see its own doc
// comment for why that's the §0.12-observable boundary, not this spec.
export interface QualityTriggerSpec {
  ctx_tokens: number;
  kv_pair: [string, string];
  dataset_hash: string;
  dataset_license?: string | null;
}

// What a curve point generates when the run it was launched from carries no
// usable n_gen of its own. A curve measures decode at a context, so zero is
// never a valid answer here -- see the trigger route's rejection.
export const CURVE_DEFAULT_N_GEN = 128;

export interface CurvePointSpec {
  // A single number for one point (kept for back-compat with stored
  // configs); an array measures every listed context within this ONE run,
  // one run_item per context, so pricing/enqueueing "missing points" never
  // has to split across runs.
  effective_ctx: number | number[];
  /**
   * Tokens each repeat generates. Optional on the wire for back-compat with
   * stored configs, but the trigger route rejects an effective value below 1
   * (a curve whose repeats generate nothing measures nothing), so callers
   * should send CURVE_DEFAULT_N_GEN rather than let a prompt-only grid's 0
   * through.
   */
  n_gen?: number;
  repeats?: number;
  placement?: { ngl: number; n_cpu_moe?: number };
  kv_pair?: [string, string];
}

// The Benchmark chain's sweep stage: one llama-server per sweep item started
// with -c = ctx, one prompt grown in `steps` slices up to fillTarget(ctx), and
// each slice's own prefill rate recorded against how full the context already
// was. See shared/fillCurve.ts.
export interface FillCurveSpec {
  ctx: number;
  steps?: number;
}
