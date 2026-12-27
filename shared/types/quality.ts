// The quality test: its job, its result and the default dataset.

import type { Backend } from "./backends.js";
import type { Model } from "./models.js";

// N4's "bundled default corpus with a pinned hash" -- every worker
// provisions this file into its corpora/ directory at startup (see
// app/worker/assets/default-corpus.txt and app/worker/src/index.ts's
// ensureDefaultQualityCorpus), so a quality run never needs a manually
// placed dataset for the common case. Original composition written for this
// project, not derived from any existing work -- licensing is unambiguous.
export const DEFAULT_QUALITY_DATASET_HASH =
  "sha256:ca4eb3719b9edc2ada8fce839fc31ea8664ba06a025692b48fd2255dfdf2a232";
export const DEFAULT_QUALITY_DATASET_LABEL = "Bundled default corpus";
export const DEFAULT_QUALITY_DATASET_LICENSE = "Original composition for this project (public domain / CC0)";

// N4 -- one llama-perplexity measurement of quality as a labeled synthetic
// proxy. Never feeds ranking until the calibration gate passes.
export interface MeasureQualityJobPayload {
  run_id: string;
  model_id: string;
  // See TestProbeJobPayload.model -- same reason.
  model: Model;
  ctxTokens: number;
  kvPair: [string, string];
  datasetHash: string;
  datasetLicense?: string | null;
  llama_cpp_build: string;
  llama_cpp_backend: Backend;
  main_gpu?: number;
}

export interface QualityResultInput {
  ppl: number;
  kld_vs_baseline?: number | null;
  dataset_hash: string;
  ctx_tokens: number;
  cache_type_k: string;
  cache_type_v: string;
  method_version?: number;
}
