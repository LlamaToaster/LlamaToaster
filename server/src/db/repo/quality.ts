// Quality test results.

import { v4 as uuid } from "uuid";
import { getDb } from "../migrate.js";

// N4 storage shapes.
export interface QualityRowInput {
  root_run_id: string;
  model_id: string;
  worker_id: string;
  llama_cpp_build: string;
  ctx_tokens: number;
  cache_type_k: string;
  cache_type_v: string;
  ppl: number;
  kld_vs_baseline?: number | null;
  dataset_hash: string;
  method_version?: number | null;
}

export interface QualityRow {
  id: string;
  root_run_id: string;
  model_id: string;
  worker_id: string;
  llama_cpp_build: string;
  ctx_tokens: number;
  cache_type_k: string;
  cache_type_v: string;
  ppl: number | null;
  kld_vs_baseline: number | null;
  dataset_hash: string;
  method_version: number | null;
  created_at: number;
}

// N4 -- perplexity/KLD rows. Worker retries replace through the six-column
// UNIQUE key; without it the f16 baseline pairing would face an ambiguous
// "which one?".
export const qualityRepo = {
  upsert(input: QualityRowInput): QualityRow {
    const database = getDb();
    const now = Date.now();
    const tx = database.transaction(() => {
      // Baseline pairing (N4): KLD is measured against the f16-KV,
      // same-ctx, same-dataset row of the same model+build -- mirroring
      // §0.8's twin discipline. "No baseline row => ppl only" is an
      // ENFORCED invariant here, not merely a description of today's
      // worker behavior: a reported kld_vs_baseline is only ever stored
      // when a matching f16/f16 row genuinely exists, and an f16/f16 row
      // itself (nothing to diff against) always lands ppl-only. Scoped by
      // (model, build, ctx, dataset) like orphanDependents below, not by
      // this row's own root_run_id -- a baseline measured once is reused by
      // every later comparison against that model+build, not re-measured
      // per chain.
      //
      // The value itself is populated ONLY from what the measurement
      // reported. It is deliberately NOT derived from the two perplexity
      // numbers: a log-perplexity ratio is not a KL divergence, and filling
      // a column named kld_vs_baseline with something that isn't one is
      // exactly the silent substitution this plan forbids everywhere else.
      // Until llama-perplexity's KL output is wired through (the plan's own
      // open question), a row with a real baseline still lands ppl-only
      // unless the worker itself reports a value -- which is the stated
      // fallback.
      const isBaselineItself = input.cache_type_k === "f16" && input.cache_type_v === "f16";
      let kld: number | null = null;
      if (!isBaselineItself) {
        const baselineExists = database
          .prepare(
            `SELECT 1 FROM quality_results
             WHERE model_id = ? AND llama_cpp_build = ? AND ctx_tokens = ?
               AND cache_type_k = 'f16' AND cache_type_v = 'f16' AND dataset_hash = ?`
          )
          .get(input.model_id, input.llama_cpp_build, input.ctx_tokens, input.dataset_hash);
        if (baselineExists) kld = input.kld_vs_baseline ?? null;
      }

      database
        .prepare(
          `INSERT INTO quality_results
             (id, root_run_id, model_id, worker_id, llama_cpp_build, ctx_tokens,
              cache_type_k, cache_type_v, ppl, kld_vs_baseline, dataset_hash, method_version, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT(root_run_id, model_id, ctx_tokens, cache_type_k, cache_type_v, dataset_hash)
           DO UPDATE SET ppl = excluded.ppl,
                         kld_vs_baseline = excluded.kld_vs_baseline,
                         worker_id = excluded.worker_id,
                         llama_cpp_build = excluded.llama_cpp_build,
                         method_version = excluded.method_version,
                         created_at = excluded.created_at`
        )
        .run(
          uuid(),
          input.root_run_id,
          input.model_id,
          input.worker_id,
          input.llama_cpp_build,
          input.ctx_tokens,
          input.cache_type_k,
          input.cache_type_v,
          input.ppl,
          kld,
          input.dataset_hash,
          input.method_version ?? null,
          now
        );
    });
    tx();
    return database
      .prepare(
        `SELECT * FROM quality_results
         WHERE root_run_id = ? AND model_id = ? AND ctx_tokens = ? AND cache_type_k = ? AND cache_type_v = ? AND dataset_hash = ?`
      )
      .get(
        input.root_run_id,
        input.model_id,
        input.ctx_tokens,
        input.cache_type_k,
        input.cache_type_v,
        input.dataset_hash
      ) as QualityRow;
  },

  // One tenant's rows, joined through the run that produced them. A null
  // owner (single-tenant mode, or an owner-less legacy run) sees every row,
  // the same convention listTests uses (audit 2026-10-11 N8).
  listForModel(modelId: string, ownerId: string | null | undefined): QualityRow[] {
    return getDb()
      .prepare(
        `SELECT q.* FROM quality_results q
         JOIN runs r ON r.id = q.root_run_id
         WHERE q.model_id = ? AND (? IS NULL OR r.user_id = ?)
         ORDER BY q.created_at DESC`
      )
      .all(modelId, ownerId ?? null, ownerId ?? null) as QualityRow[];
  },

  listForRoot(rootRunId: string): QualityRow[] {
    return getDb()
      .prepare(`SELECT * FROM quality_results WHERE root_run_id = ? ORDER BY created_at DESC`)
      .all(rootRunId) as QualityRow[];
  },

  // Deleting a baseline marks dependent KLD rows orphaned rather than
  // silently re-baselining them (N4's honesty rule).
  orphanDependents(modelId: string, build: string, ctxTokens: number, datasetHash: string): number {
    const info = getDb()
      .prepare(
        `UPDATE quality_results SET kld_vs_baseline = NULL
         WHERE model_id = ? AND llama_cpp_build = ? AND ctx_tokens = ? AND dataset_hash = ?
           AND NOT (cache_type_k = 'f16' AND cache_type_v = 'f16')`
      )
      .run(modelId, build, ctxTokens, datasetHash);
    return info.changes;
  },
};
