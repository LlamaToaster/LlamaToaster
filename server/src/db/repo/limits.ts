// Context limits verified by real loads.

import { v4 as uuid } from "uuid";
import { getDb } from "../migrate.js";

// N2 storage shapes.
export interface VerifiedLimitInput {
  worker_id: string;
  model_id: string;
  llama_cpp_build: string;
  cache_type_k: string;
  cache_type_v: string;
  placement_hash: string;
  verified_ctx_tokens: number;
  /** Layers on GPU at the verified rung -- see ProbeResultInput.verified_ngl. */
  verified_ngl?: number | null;
  margin_observed_frac?: number | null;
  method_version?: number | null;
}

export interface VerifiedLimit {
  id: string;
  worker_id: string;
  model_id: string;
  llama_cpp_build: string;
  kv_type: string;
  placement_hash: string;
  verified_ctx_tokens: number;
  verified_ngl: number | null;
  margin_observed_frac: number | null;
  method_version: number | null;
  created_at: number;
}

// N2 -- largest-usable-config verification. Verification is per (machine,
// build, KV pair, placement): changing any of them invalidates it, which is
// exactly the UNIQUE key a re-probe replaces through.
export const limitsRepo = {
  upsert(input: VerifiedLimitInput): VerifiedLimit {
    const now = Date.now();
    const kvType = `${input.cache_type_k}/${input.cache_type_v}`;
    const database = getDb();
    // One idempotent transaction: a re-report replaces rather than
    // accumulating, so a worker retry can never leave two ceilings.
    const tx = database.transaction(() => {
      database
        .prepare(
          `INSERT INTO model_machine_limits
             (id, worker_id, model_id, llama_cpp_build, kv_type, placement_hash,
              verified_ctx_tokens, verified_ngl, margin_observed_frac, method_version, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT(worker_id, model_id, llama_cpp_build, kv_type, placement_hash)
           DO UPDATE SET verified_ctx_tokens = excluded.verified_ctx_tokens,
                         verified_ngl = excluded.verified_ngl,
                         margin_observed_frac = excluded.margin_observed_frac,
                         method_version = excluded.method_version,
                         created_at = excluded.created_at`
        )
        .run(
          uuid(),
          input.worker_id,
          input.model_id,
          input.llama_cpp_build,
          kvType,
          input.placement_hash,
          input.verified_ctx_tokens,
          input.verified_ngl ?? null,
          input.margin_observed_frac ?? null,
          input.method_version ?? null,
          now
        );
    });
    tx();
    return database
      .prepare(
        `SELECT * FROM model_machine_limits
         WHERE worker_id = ? AND model_id = ? AND llama_cpp_build = ? AND kv_type = ? AND placement_hash = ?`
      )
      .get(input.worker_id, input.model_id, input.llama_cpp_build, kvType, input.placement_hash) as VerifiedLimit;
  },

  listForModelAndWorker(modelId: string, workerId: string): VerifiedLimit[] {
    return getDb()
      .prepare(
        `SELECT * FROM model_machine_limits WHERE model_id = ? AND worker_id = ? ORDER BY created_at DESC`
      )
      .all(modelId, workerId) as VerifiedLimit[];
  },

  listForModel(modelId: string): VerifiedLimit[] {
    return getDb()
      .prepare(`SELECT * FROM model_machine_limits WHERE model_id = ? ORDER BY created_at DESC`)
      .all(modelId) as VerifiedLimit[];
  },

  getById(id: string): VerifiedLimit | undefined {
    return getDb().prepare(`SELECT * FROM model_machine_limits WHERE id = ?`).get(id) as VerifiedLimit | undefined;
  },

  // Forgets a stale ceiling so ProfileCards can offer "Verify with a probe"
  // again -- the row otherwise lives forever (a re-probe would overwrite it
  // through the UNIQUE key, but nothing forces a re-probe without this).
  deleteById(id: string): boolean {
    return getDb().prepare(`DELETE FROM model_machine_limits WHERE id = ?`).run(id).changes > 0;
  },
};
