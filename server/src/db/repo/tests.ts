// Tests and their items: rows, creation and reads. Status changes are in testProgress.ts.

import { getDb } from "../migrate.js";
import type { ResultRow, Test, TestConfig, TestItem, TestKind, TestStatus } from "../../../../shared/types.js";
import { resultRepo } from "./results.js";

export interface TestRow {
  id: string;
  root_run_id?: string | null;
  kind?: string | null;
  comparison_id?: string | null;
  // Multi-user Stage 4/5: present on every real row (COLUMN_MIGRATIONS,
  // §4.1) but deliberately absent from the public Test type mapTest produces
  // (same "DB-internal only" posture as models.created_by) -- declared here
  // only because adminRepo.listTests (§5.1) is the one place that reads it
  // back out, for cross-tenant display.
  user_id?: string | null;
  worker_name: string;
  worker_id: string | null;
  llama_cpp_build: string;
  llama_cpp_backend: string;
  backend_device_name: string | null;
  model_id: string;
  config: string;
  status: string;
  error: string | null;
  started_at: number;
  completed_at: number | null;
  model_filename?: string | null;
  items_total?: number;
  items_done?: number;
  items_failed?: number;
  items_cancelled?: number;
}

interface TestItemRow {
  id: string;
  run_id: string;
  idx: number;
  n_prompt: number;
  n_gen: number;
  n_depth: number | null;
  concurrency: number | null;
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
  status: string;
  detail: string | null;
  ram_mib: number | null;
  vram_mib: number | null;
  ram_peak_mib: number | null;
  vram_peak_mib: number | null;
  ram_avg_mib: number | null;
  vram_avg_mib: number | null;
  ram_free_before_mib: number | null;
  vram_free_before_mib: number | null;
  live_tps: number | null;
  error: string | null;
  started_at: number | null;
  completed_at: number | null;
}

function mapTest(row: TestRow): Test {
  return {
    id: row.id,
    root_run_id: row.root_run_id ?? row.id,
    kind: (row.kind as TestKind | null) ?? null,
    comparison_id: row.comparison_id ?? null,
    worker_name: row.worker_name,
    worker_id: row.worker_id ?? undefined,
    llama_cpp_build: row.llama_cpp_build,
    llama_cpp_backend: row.llama_cpp_backend as Test["llama_cpp_backend"],
    backend_device_name: row.backend_device_name ?? undefined,
    model_id: row.model_id,
    model_filename: row.model_filename ?? undefined,
    config: JSON.parse(row.config),
    status: row.status as TestStatus,
    error: row.error ?? undefined,
    started_at: row.started_at,
    completed_at: row.completed_at ?? undefined,
    items_total: row.items_total ?? 0,
    items_done: row.items_done ?? 0,
    items_failed: row.items_failed ?? 0,
    items_cancelled: row.items_cancelled ?? 0,
  };
}

function mapTestItem(row: TestItemRow): TestItem {
  return {
    id: row.id,
    run_id: row.run_id,
    idx: row.idx,
    n_prompt: row.n_prompt,
    n_gen: row.n_gen,
    n_depth: row.n_depth ?? 0,
    concurrency: row.concurrency ?? 1,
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
    status: row.status as TestItem["status"],
    detail: row.detail ?? undefined,
    ram_mib: row.ram_mib,
    vram_mib: row.vram_mib,
    ram_peak_mib: row.ram_peak_mib,
    vram_peak_mib: row.vram_peak_mib,
    ram_avg_mib: row.ram_avg_mib,
    vram_avg_mib: row.vram_avg_mib,
    ram_free_before_mib: row.ram_free_before_mib,
    vram_free_before_mib: row.vram_free_before_mib,
    live_tps: row.live_tps,
    error: row.error ?? undefined,
    started_at: row.started_at ?? undefined,
    completed_at: row.completed_at ?? undefined,
  };
}

// The VPS has no filesystem access to the actual model file (it lives on the
// worker's machine), so it can't compute a real sha256 of the bytes. When the
// caller omits an id, derive a stable one from the identifying fields it did
// supply, so re-registering the same model doesn't create a duplicate row
// with a fresh random id each time.
// done/partial/failed/cancelled -- the same test the routes use inline.
export function isFinishedTest(test: Test): boolean {
  return test.status !== "running" && test.status !== "scheduled";
}

export const testRepo = {
  // Multi-user Stage 4 (MULTIUSER_PLAN.md §4.3): userId undefined means
  // "single-tenant mode" -- either AUTH_ENABLED is off (authMiddleware never
  // runs, so no route ever has a real req.user to pass) or the caller is
  // system code with no request/user context at all (the reaper, a worker's
  // own heartbeat-driven reconciliation). Both cases correctly mean "operate
  // on every row, not just one user's" -- the `? IS NULL OR ...` clause below
  // is what makes that a single query instead of two near-duplicate ones.
  // Once a real userId is passed, this is the actual enforcement: ownership
  // is checked in SQL, not layered on afterward.
  listTests(userId: string | undefined): Test[] {
    const rows = getDb()
      .prepare(
        `SELECT runs.*, m.filename AS model_filename,
                (SELECT COUNT(*) FROM run_items WHERE run_items.run_id = runs.id) AS items_total,
                (SELECT COUNT(*) FROM run_items WHERE run_items.run_id = runs.id AND status = 'done') AS items_done,
                (SELECT COUNT(*) FROM run_items WHERE run_items.run_id = runs.id AND status IN ('failed','failed_oom','failed_unsupported','failed_timeout')) AS items_failed,
                (SELECT COUNT(*) FROM run_items WHERE run_items.run_id = runs.id AND status = 'cancelled') AS items_cancelled
         FROM runs
         LEFT JOIN models m ON m.id = runs.model_id
         WHERE (? IS NULL OR runs.user_id = ?)
         ORDER BY runs.started_at DESC`
      )
      .all(userId ?? null, userId ?? null) as TestRow[];
    return rows.map(mapTest);
  },

  listTestIdsForUser(userId: string): string[] {
    return (getDb().prepare(`SELECT id FROM runs WHERE user_id = ?`).all(userId) as { id: string }[]).map((r) => r.id);
  },

  getTest(userId: string | undefined, id: string): Test | undefined {
    const row = getDb()
      .prepare(
        `SELECT runs.*, m.filename AS model_filename,
                (SELECT COUNT(*) FROM run_items WHERE run_items.run_id = runs.id) AS items_total,
                (SELECT COUNT(*) FROM run_items WHERE run_items.run_id = runs.id AND status = 'done') AS items_done,
                (SELECT COUNT(*) FROM run_items WHERE run_items.run_id = runs.id AND status IN ('failed','failed_oom','failed_unsupported','failed_timeout')) AS items_failed,
                (SELECT COUNT(*) FROM run_items WHERE run_items.run_id = runs.id AND status = 'cancelled') AS items_cancelled
         FROM runs
         LEFT JOIN models m ON m.id = runs.model_id
         WHERE runs.id = ? AND (? IS NULL OR runs.user_id = ?)`
      )
      .get(id, userId ?? null, userId ?? null) as TestRow | undefined;
    return row ? mapTest(row) : undefined;
  },

  getTestWithResults(userId: string | undefined, id: string): { run: Test; results: ResultRow[]; items: TestItem[] } | undefined {
    const run = this.getTest(userId, id);
    if (!run) return undefined;
    const results = resultRepo.getResultsForTest(id);
    const items = this.getTestItems(id);
    return { run, results, items };
  },

  // Every run under one chain root, whatever its kind -- the chain-scoped
  // read §0.5 makes an indexed equality predicate (idx_runs_root).
  listTestsUnderRoot(userId: string | undefined, rootRunId: string): Test[] {
    const rows = getDb()
      .prepare(
        `SELECT runs.*, m.filename AS model_filename,
                0 AS items_total, 0 AS items_done, 0 AS items_failed, 0 AS items_cancelled
         FROM runs
         LEFT JOIN models m ON m.id = runs.model_id
         WHERE COALESCE(runs.root_run_id, runs.id) = ?
           AND (? IS NULL OR runs.user_id = ?)
         ORDER BY runs.started_at ASC`
      )
      .all(rootRunId, userId ?? null, userId ?? null) as TestRow[];
    return rows.map(mapTest);
  },

  // §0.3 scoring universe for one chain: every run under the root whose kind
  // is 'sweep' (or NULL -- a standalone legacy run is its own sweep, so runs
  // that predate the kind column keep producing profiles), with N3's
  // comparison members excluded: trimmed comparison grids must not compete
  // with Test A's full-grid profiles.
  listChainScoringTests(userId: string | undefined, rootRunId: string): Test[] {
    const rows = getDb()
      .prepare(
        `SELECT runs.*, m.filename AS model_filename,
                0 AS items_total, 0 AS items_done, 0 AS items_failed, 0 AS items_cancelled
         FROM runs
         LEFT JOIN models m ON m.id = runs.model_id
         WHERE COALESCE(runs.root_run_id, runs.id) = ?
           AND (? IS NULL OR runs.user_id = ?)
           AND (runs.kind IS NULL OR runs.kind = 'sweep')
           AND runs.comparison_id IS NULL
         ORDER BY runs.started_at ASC`
      )
      .all(rootRunId, userId ?? null, userId ?? null) as TestRow[];
    return rows.map(mapTest);
  },

  // §0.5 duplicate-trigger guard -- a caller's NON-terminal run matching
  // (user_id, model_id, worker_id) with the same non-NULL kind blocks a new
  // trigger; roots only (root_run_id IS NULL OR root_run_id = id); NULL-kind
  // matches only NULL-kind. The 409 body names the active root and kind.
  findBlockingTest(
    userId: string | undefined,
    modelId: string,
    workerId: string,
    kind: string | null
  ): { id: string; kind: string | null } | undefined {
    return getDb()
      .prepare(
        `SELECT id, kind FROM runs
         WHERE (? IS NULL OR user_id = ?)
           AND model_id = ? AND worker_id = ?
           AND status IN ('running','scheduled')
           AND (root_run_id IS NULL OR root_run_id = id)
           AND ((kind IS NULL AND ? IS NULL) OR kind = ?)
         ORDER BY started_at DESC LIMIT 1`
      )
      .get(userId ?? null, userId ?? null, modelId, workerId, kind ?? null, kind ?? null) as
      | { id: string; kind: string | null }
      | undefined;
  },

  // §0.5 chain quotas -- ≤ 3 active roots per user; probes are exempt from
  // the active-roots quota (minutes-long by construction); a comparison
  // group counts once, not once per member.
  countActiveRoots(userId: string | undefined): number {
    const row = getDb()
      .prepare(
        `SELECT COUNT(DISTINCT COALESCE(comparison_id, id)) AS n FROM runs
         WHERE (? IS NULL OR user_id = ?)
           AND status IN ('running','scheduled')
           AND (root_run_id IS NULL OR root_run_id = id)
           AND (kind IS NULL OR kind <> 'probe')`
      )
      .get(userId ?? null, userId ?? null) as { n: number };
    return row.n;
  },

  // §0.5 -- chain depth of a prospective child whose parent resolves to this
  // root. Depth counts tuning→refine→sweep links; standalone roots are depth 0.
  getChainDepth(rootRunId: string): number {
    const rows = getDb()
      .prepare(
        `SELECT id, config FROM runs WHERE root_run_id = ? AND (root_run_id IS NOT NULL)`
      )
      .all(rootRunId) as { id: string; config: string }[];
    let maxDepth = 1;
    for (const row of rows) {
      try {
        const cfg = JSON.parse(row.config) as { chain_depth?: number };
        if (typeof cfg.chain_depth === "number") maxDepth = Math.max(maxDepth, cfg.chain_depth);
      } catch {
        /* legacy config without a depth marker contributes depth 1 */
      }
    }
    return maxDepth;
  },

  getTestOwnerId(runId: string): string | null | undefined {
    const row = getDb().prepare(`SELECT user_id FROM runs WHERE id = ?`).get(runId) as
      | { user_id: string | null }
      | undefined;
    return row?.user_id;
  },

  // N3 -- every member of one comparison group, oldest first (the first is
  // the fairness reference every later member is checked against).
  listComparisonMembers(comparisonId: string, userId?: string | undefined): Test[] {
    const rows = getDb()
      .prepare(
        `SELECT runs.*, m.filename AS model_filename,
                (SELECT COUNT(*) FROM run_items WHERE run_items.run_id = runs.id) AS items_total,
                (SELECT COUNT(*) FROM run_items WHERE run_items.run_id = runs.id AND status = 'done') AS items_done,
                (SELECT COUNT(*) FROM run_items WHERE run_items.run_id = runs.id AND status IN ('failed','failed_oom','failed_unsupported','failed_timeout')) AS items_failed,
                (SELECT COUNT(*) FROM run_items WHERE run_items.run_id = runs.id AND status = 'cancelled') AS items_cancelled
         FROM runs
         LEFT JOIN models m ON m.id = runs.model_id
         WHERE runs.comparison_id = ? AND (? IS NULL OR runs.user_id = ?)
         ORDER BY runs.started_at ASC`
      )
      .all(comparisonId, userId ?? null, userId ?? null) as TestRow[];
    return rows.map(mapTest);
  },

  listComparisonMemberRepeats(comparisonId: string): number[] {
    const rows = getDb()
      .prepare(`SELECT config FROM runs WHERE comparison_id = ?`)
      .all(comparisonId) as { config: string }[];
    const repeats: number[] = [];
    for (const row of rows) {
      try {
        const cfg = JSON.parse(row.config) as TestConfig;
        if (typeof cfg.sweep?.repeats === "number") repeats.push(cfg.sweep.repeats);
      } catch {
        /* unparseable legacy config -- skip */
      }
    }
    return repeats;
  },

  countComparisonMembers(comparisonId: string): Promise<number> | number {
    return (
      getDb().prepare(`SELECT COUNT(*) AS n FROM runs WHERE comparison_id = ?`).get(comparisonId) as { n: number }
    ).n;
  },

  // Scoped to one owner: comparison ids are client-chosen, so without this
  // another tenant's id would lift the caller's active-run limit (audit
  // 2026-10-11 N15).
  hasActiveComparisonMember(comparisonId: string, userId: string | undefined): boolean {
    const row = getDb()
      .prepare(
        `SELECT COUNT(*) AS n FROM runs
         WHERE comparison_id = ? AND status IN ('running','scheduled') AND (? IS NULL OR user_id = ?)`
      )
      .get(comparisonId, userId ?? null, userId ?? null) as { n: number };
    return row.n > 0;
  },

  createTest(userId: string | undefined, run: Test): void {
    getDb()
      .prepare(
        `INSERT INTO runs (id, root_run_id, kind, comparison_id, user_id, worker_name, worker_id, llama_cpp_build, llama_cpp_backend, backend_device_name, model_id, config, status, error, started_at, completed_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
      )
      .run(
        run.id,
        run.root_run_id ?? run.id,
        run.kind ?? null,
        run.comparison_id ?? null,
        userId ?? null,
        run.worker_name,
        run.worker_id ?? null,
        run.llama_cpp_build,
        run.llama_cpp_backend,
        run.backend_device_name ?? null,
        run.model_id,
        JSON.stringify(run.config),
        run.status,
        run.error ?? null,
        run.started_at,
        run.completed_at ?? null
      );
  },

  hasTestItem(runId: string, idx: number): boolean {
    return !!getDb().prepare(`SELECT 1 FROM run_items WHERE run_id = ? AND idx = ?`).get(runId, idx);
  },

  getTestItems(runId: string): TestItem[] {
    const rows = getDb()
      .prepare("SELECT * FROM run_items WHERE run_id = ? ORDER BY idx ASC")
      .all(runId) as TestItemRow[];
    return rows.map(mapTestItem);
  },
};
