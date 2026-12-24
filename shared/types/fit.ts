// Fit checks: will a model fit, and up to which context.

import type { Backend } from "./backends.js";
import type { Model } from "./models.js";

// Optimization flow steps 1 / 1' / 4 / 5 -- one llama-fit-params job.
export interface FitMapJobPayload {
  run_id: string;
  model: Model;
  llama_cpp_build: string;
  llama_cpp_backend: Backend;
  main_gpu?: number;
  spec: import("../optimizeFlow.js").FitMapSpec;
  /** KV support rows already known for this (machine, build, model). */
  kv_known?: import("../kvSupport.js").KvSupportRow[];
  /** System RAM the host side may use, MiB. */
  ram_budget_mib?: number | null;
}

// docs/plans/HEADER_FIT_PLAN.md: one llama-fit-params call per model at one
// context, for the model list's verdicts. A model not on the machine is sized
// from its GGUF header (worker/src/headerFit.ts).
export interface FitCheckJobPayload {
  ctx: number;
  margin_mib: number;
  llama_cpp_build: string;
  llama_cpp_backend: Backend;
  main_gpu?: number;
  /** System RAM the host side may use, MiB. */
  ram_budget_mib?: number | null;
  models: Model[];
  /** "Will it fit?" (docs/plans/MODEL_FIT_CHECK_PLAN.md): each model's key,
   * index for index. Present = answers go to /api/worker/model-fit with the
   * machine's memory attached. */
  target_keys?: string[];
}

export type FitCheckSource = "local" | "header";

/** One "Will it fit?" answer, as the worker posts it. */
export interface ModelFitReport {
  target_key: string;
  /** The context asked for: the answer's key. point.ctx is what was sized, lower
   * for a model trained on less. */
  ctx: number;
  margin_mib: number;
  llama_cpp_build: string;
  backend: Backend;
  source: FitCheckSource | null;
  memory: import("../fitLevel.js").FitMemory;
  point: import("../fitParams.js").FitPoint | null;
  error: string | null;
  fetched_bytes?: number;
  /** A second look at the model's maximum context, shown in the details of a
   * check (the bread grades no longer depend on it). Absent from older workers
   * and when the first answer already did not fit. */
  ceiling?: FitCeiling | null;
}

/** What a second look at the model's maximum context found. */
export interface FitCeiling {
  /** The model's maximum context: the header's <arch>.context_length. Not
   * necessarily what it was trained on -- RoPE-scaled models (YaRN, Llama 4's
   * 10M) advertise far more than their training length. */
  trained_ctx: number;
  /** Fits as fully at the maximum context as at the context asked. */
  fits_at_trained: boolean;
  /** The longest context that keeps every layer on the GPU when the maximum
   * one does not (fit shrinks the context before it moves layers). Null when
   * unknown or under fit's 4096 floor. */
  max_full_ctx: number | null;
}

export interface ModelFitResult extends ModelFitReport {
  /** shared/fitLevel.ts; null when the check itself failed. */
  level: import("../fitLevel.js").FitLevel | null;
  created_at: number;
}

/** One thing to size: a file on Hugging Face, catalogued or not, or a
 * catalogued model with no Hugging Face source. */
export type ModelFitTarget = { hf_repo: string; hf_file: string; size_bytes?: number } | { model_id: string };

/** What the Models page's dialog shows before anything starts. */
export interface ModelFitPlan {
  online: boolean;
  /** The worker build answers "Will it fit?" at all. */
  capable: boolean;
  busy: boolean;
  /** What this machine's hardware calls for, whatever is installed. */
  detected_backend: Backend | null;
  /** Null when nothing is installed and nothing could be found to install. */
  build: { tag: string; asset_name: string; backend: Backend; installed: boolean; size_bytes?: number } | null;
  /** Why no build could be found. */
  build_error?: string;
  /** Margin fit keeps free on each GPU, MiB. */
  margin_mib: number;
  ctx: number;
}

export interface FitCheckResult {
  model_id: string;
  ctx: number;
  margin_mib: number;
  llama_cpp_build: string;
  /** "local": the file on the machine; "header": a header placeholder. */
  source: FitCheckSource | null;
  /** Free VRAM fit sized against (all devices), MiB. */
  vram_free_mib: number | null;
  point: import("../fitParams.js").FitPoint | null;
  error: string | null;
  /** Bytes fetched from Hugging Face for a header placeholder. */
  fetched_bytes?: number;
  created_at?: number;
}
