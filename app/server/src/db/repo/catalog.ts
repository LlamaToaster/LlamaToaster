// How catalog rows get filled in: write budgets, GGUF header reports from workers and headers read from Hugging Face.

import { createHash } from "node:crypto";
import { getDb } from "../migrate.js";
import type { ModelMetadata } from "../../../../../shared/types.js";
import { safeParseJson } from "./json.js";

// Transient HF header-read failures are retried this many times, then left.
export const HF_HEADER_MAX_ATTEMPTS = 6;
// Version of the header reader whose output an ok model_hf_headers row holds.
// Bump it when the reader starts producing fields the fit calculator needs,
// and add the rows that need them to listModelsNeedingHfHeader.
//   1: per-block ffn_gate / ffn_up / ffn_down sums (MoE boundary split) and
//      Gemma 2 / Phi-3 sliding-window KV sizing.
export const HF_HEADER_READER = 1;

export const catalogRepo = {
  // M6 -- "the sample series is this plan's first bulky column (~2 KB per
  // item). It may be pruned 30 days after ingest -- detection already ran at
  // ingest time, and gpu_clock_mhz_min and gpu_temp_c_max persist
  // indefinitely." Nulls only the sample series; every other thermal column
  // is untouched. Called from reaper.ts's runMaintenanceSweep, same interval
  // as the other retention prunes.
  // Spends one unit of the hourly new-catalog-row budget for `scope` (and
  // the global ceiling) -- false when either is exhausted, in which case
  // nothing is spent. DB-backed so a restart doesn't reset it; per-user
  // rather than per-worker so enrolling more machines doesn't multiply it.
  takeCatalogRowBudget(scope: string, perScopeLimit: number, globalLimit: number): boolean {
    const database = getDb();
    const hour = Math.floor(Date.now() / 3600_000);
    return database.transaction(() => {
      const used = (s: string) =>
        (
          database.prepare(`SELECT count FROM catalog_row_budget WHERE scope = ? AND hour = ?`).get(s, hour) as
            { count: number } | undefined
        )?.count ?? 0;
      if (used(scope) >= perScopeLimit || used("global") >= globalLimit) return false;
      const bump = database.prepare(
        `INSERT INTO catalog_row_budget (scope, hour, count) VALUES (?, ?, 1)
         ON CONFLICT (scope, hour) DO UPDATE SET count = count + 1`
      );
      bump.run(scope, hour);
      bump.run("global", hour);
      return true;
    })();
  },

  // Spends `bytes` of `scope`'s current hour on the same table, under its own
  // key space -- false, spending nothing, when that would pass `limit`. See
  // app/server/src/ingest-budget.ts. A single request larger than the limit is
  // still refused, which no real report is.
  takeIngestBudget(scope: string, bytes: number, limit: number): boolean {
    const database = getDb();
    const key = `ingest:${scope}`;
    const hour = Math.floor(Date.now() / 3600_000);
    return database.transaction(() => {
      const used =
        (
          database.prepare(`SELECT count FROM catalog_row_budget WHERE scope = ? AND hour = ?`).get(key, hour) as
            { count: number } | undefined
        )?.count ?? 0;
      if (used + bytes > limit) return false;
      database
        .prepare(
          `INSERT INTO catalog_row_budget (scope, hour, count) VALUES (?, ?, ?)
           ON CONFLICT (scope, hour) DO UPDATE SET count = count + excluded.count`
        )
        .run(key, hour, bytes);
      return true;
    })();
  },

  // Records one reporter's GGUF header reading for a model (see
  // model_header_reports in schema.sql). reported_at only moves when the
  // reading actually changes, so "earliest report" stays stable across beats.
  recordHeaderReport(modelId: string, scope: string, fields: Partial<ModelMetadata>): void {
    if (Object.keys(fields).length === 0) return;
    const sorted = Object.fromEntries(Object.entries(fields).sort(([a], [b]) => a.localeCompare(b)));
    const json = JSON.stringify(sorted);
    const hash = createHash("sha256").update(json).digest("hex");
    getDb()
      .prepare(
        `INSERT INTO model_header_reports (model_id, scope, header_hash, fields_json, reported_at)
         VALUES (?, ?, ?, ?, ?)
         ON CONFLICT (model_id, scope) DO UPDATE SET
           header_hash = excluded.header_hash,
           fields_json = excluded.fields_json,
           reported_at = excluded.reported_at
         WHERE model_header_reports.header_hash != excluded.header_hash`
      )
      .run(modelId, scope, hash, json, Date.now());
  },

  // The header fields the SHARED catalog should carry: the server's own read
  // of the file from Hugging Face when it has one (hf-header.ts), otherwise
  // the earliest user report. No voting -- nobody else is steered by these
  // values anyway: jobs use the target machine's own reading
  // (getModelForWorker) and each user's pages their own (listModelsVisibleTo).
  // {} when nothing is known.
  resolveHeaderFields(modelId: string): Partial<ModelMetadata> {
    const hf = getDb()
      .prepare(`SELECT fields_json FROM model_hf_headers WHERE sha256 = ? AND status = 'ok'`)
      .get(modelId) as { fields_json: string } | undefined;
    if (hf) return safeParseJson(hf.fields_json, {});
    const first = getDb()
      .prepare(
        `SELECT fields_json FROM model_header_reports
         WHERE model_id = ? ORDER BY reported_at ASC, scope ASC LIMIT 1`
      )
      .get(modelId) as { fields_json: string } | undefined;
    return first ? safeParseJson(first.fields_json, {}) : {};
  },

  // Catalog files still lacking the server's own HF header read: never tried,
  // a transient failure now due for retry, or an ok read from before
  // kv_layout. Only real content-addressed
  // rows (64-hex id) with an HF identity; the revision comes from the index
  // row when there is one (hf-header.ts checks the served sha256 either way).
  listModelsNeedingHfHeader(
    limit: number,
    now: number
  ): { id: string; hf_repo: string; hf_file: string; revision: string | null }[] {
    return getDb()
      .prepare(
        `SELECT m.id, m.hf_repo, m.hf_file,
                (SELECT i.revision FROM hf_gguf_index i
                  WHERE i.sha256 = m.id AND i.repo_id = m.hf_repo AND i.filename = m.hf_file
                    AND i.deleted_at IS NULL LIMIT 1) AS revision
         FROM models m
         LEFT JOIN model_hf_headers h ON h.sha256 = m.id
         WHERE m.hf_repo IS NOT NULL AND m.hf_file IS NOT NULL
           AND length(m.id) = 64
           AND (h.sha256 IS NULL
                OR (h.status = 'failed' AND h.attempts < ? AND h.next_attempt_at <= ?)
                -- Read before kv_layout existed: once more with the current
                -- reader. Files that can't yield one (no KV geometry) never
                -- match; the rest are bounded by the same attempt cap.
                OR (h.status = 'ok' AND h.attempts < ?
                    AND json_extract(h.fields_json, '$.kv_layout') IS NULL
                    AND json_extract(h.fields_json, '$.n_head_kv') IS NOT NULL
                    AND (json_extract(h.fields_json, '$.head_dim_k') IS NOT NULL
                         OR json_extract(h.fields_json, '$.n_embd') IS NOT NULL))
                -- Read before the per-block cache kinds and tensor maxima
                -- (shared/fitSimulate.ts's partial-offload inputs) existed.
                OR (h.status = 'ok' AND h.attempts < ?
                    AND json_extract(h.fields_json, '$.kv_layout') IS NOT NULL
                    AND json_extract(h.fields_json, '$.kv_layout.kinds') IS NULL)
                -- Read by an older reader (HF_HEADER_READER), once, where the
                -- current one changes the answer: a MoE file without the
                -- per-block ffn sums, or any sliding-window file (Gemma 2's
                -- period and Phi-3's ignored window were sized wrong).
                OR (h.status = 'ok' AND h.attempts < ? AND h.reader < ?
                    AND ((json_extract(h.fields_json, '$.tensor_layer_bytes.ffn_gate') IS NULL
                          AND EXISTS (SELECT 1 FROM json_each(h.fields_json, '$.tensor_layer_bytes.moe') WHERE value > 0))
                         OR json_extract(h.fields_json, '$.kv_layout.window') > 0)))
         ORDER BY m.created_at DESC
         LIMIT ?`
      )
      .all(
        HF_HEADER_MAX_ATTEMPTS,
        now,
        HF_HEADER_MAX_ATTEMPTS,
        HF_HEADER_MAX_ATTEMPTS,
        HF_HEADER_MAX_ATTEMPTS,
        HF_HEADER_READER,
        limit
      ) as { id: string; hf_repo: string; hf_file: string; revision: string | null }[];
  },

  // Counts an HF header read as attempted BEFORE it runs, so a read that takes
  // the process down with it has still spent an attempt, and backed off, by the
  // time the server is back -- instead of the same file being picked again on
  // the first tick after every restart. A row already read ok keeps its header;
  // only its re-read budget is spent.
  markHfHeaderAttempt(sha256: string): void {
    const now = Date.now();
    const database = getDb();
    const prev = database.prepare(`SELECT attempts, status FROM model_hf_headers WHERE sha256 = ?`).get(sha256) as
      { attempts: number; status: string } | undefined;
    const attempts = (prev?.attempts ?? 0) + 1;
    const backoff = now + 10 * 60_000 * 2 ** (attempts - 1);
    if (!prev) {
      database
        .prepare(
          `INSERT INTO model_hf_headers (sha256, status, fields_json, reason, attempts, next_attempt_at, fetched_at)
           VALUES (?, 'failed', NULL, 'read did not finish', ?, ?, ?)`
        )
        .run(sha256, attempts, backoff, now);
    } else if (prev.status === "failed") {
      database
        .prepare(
          `UPDATE model_hf_headers SET attempts = ?, next_attempt_at = ?, reason = 'read did not finish' WHERE sha256 = ?`
        )
        .run(attempts, backoff, sha256);
    } else {
      database.prepare(`UPDATE model_hf_headers SET attempts = ? WHERE sha256 = ?`).run(attempts, sha256);
    }
  },

  // opts.attemptCounted: markHfHeaderAttempt already counted this read.
  recordHfHeader(
    sha256: string,
    outcome: { status: "ok"; fields: Partial<ModelMetadata> } | { status: "unavailable" | "failed"; reason: string },
    opts: { attemptCounted?: boolean } = {}
  ): void {
    const now = Date.now();
    const database = getDb();
    const prev = database.prepare(`SELECT attempts, status FROM model_hf_headers WHERE sha256 = ?`).get(sha256) as
      { attempts: number; status: string } | undefined;
    const attempts = opts.attemptCounted && prev ? prev.attempts : (prev?.attempts ?? 0) + 1;
    // A failed re-read of a file already read ok keeps the good header; it
    // only spends an attempt so the re-read stays bounded.
    if (prev?.status === "ok" && outcome.status !== "ok") {
      database.prepare(`UPDATE model_hf_headers SET attempts = ? WHERE sha256 = ?`).run(attempts, sha256);
      return;
    }
    // 10 min, 20, 40, 80, ... between transient retries.
    const nextAttemptAt = outcome.status === "failed" ? now + 10 * 60_000 * 2 ** (attempts - 1) : null;
    database
      .prepare(
        `INSERT INTO model_hf_headers (sha256, status, fields_json, reason, attempts, next_attempt_at, fetched_at, reader)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?)
         ON CONFLICT (sha256) DO UPDATE SET
           status = excluded.status, fields_json = excluded.fields_json, reason = excluded.reason,
           attempts = excluded.attempts, next_attempt_at = excluded.next_attempt_at, fetched_at = excluded.fetched_at,
           reader = excluded.reader`
      )
      .run(
        sha256,
        outcome.status,
        outcome.status === "ok" ? JSON.stringify(outcome.fields) : null,
        outcome.status === "ok" ? null : outcome.reason,
        attempts,
        nextAttemptAt,
        now,
        outcome.status === "ok" ? HF_HEADER_READER : 0
      );
  },

  // Budget scope for rows a worker adds: its owning user, else the worker.
  catalogBudgetScopeForWorker(workerId: string): string {
    const row = getDb().prepare(`SELECT user_id FROM workers WHERE id = ?`).get(workerId) as
      { user_id: string | null } | undefined;
    return row?.user_id ?? `worker:${workerId}`;
  },

  pruneOldCatalogRowBudget(): number {
    const hour = Math.floor(Date.now() / 3600_000);
    return getDb()
      .prepare(`DELETE FROM catalog_row_budget WHERE hour < ?`)
      .run(hour - 1).changes;
  },

  pruneOldGpuClockSamples(days: number): number {
    const cutoff = Date.now() - days * 24 * 3600 * 1000;
    return getDb()
      .prepare(`UPDATE results SET gpu_clock_samples = NULL WHERE gpu_clock_samples IS NOT NULL AND created_at < ?`)
      .run(cutoff).changes;
  },
};
