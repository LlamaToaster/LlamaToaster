// Cross-user reads for the admin site.

import { getDb } from "../migrate.js";
import { LOCAL_OWNER_ID } from "./users.js";
// Only the pure filename parser is used from here -- adminRepo.stats()'s
// quant card needs it and it must match what the client's model picker shows
// (app/client/src/modelGrouping.ts's extractQuant mirrors this same pattern).
import { parseQuant } from "../../hf.js";
import type {
  AdminStats,
  AdminTestFilters,
  AdminTestSummary,
  AdminUserSummary,
  ModelMetadata,
  TestConfig,
} from "../../../../../shared/types.js";
import type { TestRow } from "./tests.js";

// adminRepo's per-test summary row: a TestRow plus the owner/machine display
// names joined in. Shared by adminRepo.listTests and adminRepo.getTestSummary
// so the table and the per-test page header can never disagree about a test.
type AdminTestSummaryRow = TestRow & { user_display_name: string | null; worker_display_name: string | null };

// Everything up to (not including) the WHERE clause -- callers append their own.
const ADMIN_TEST_SUMMARY_SELECT = `SELECT runs.*, u.display_name AS user_display_name, w.display_name AS worker_display_name,
                  m.filename AS model_filename,
                  (SELECT COUNT(*) FROM run_items WHERE run_items.run_id = runs.id) AS items_total,
                  (SELECT COUNT(*) FROM run_items WHERE run_items.run_id = runs.id AND status = 'done') AS items_done,
                  (SELECT COUNT(*) FROM run_items WHERE run_items.run_id = runs.id AND status IN ('failed','failed_oom','failed_unsupported','failed_timeout')) AS items_failed
           FROM runs
           LEFT JOIN users u ON u.id = runs.user_id
           LEFT JOIN workers w ON w.id = runs.worker_id
           LEFT JOIN models m ON m.id = runs.model_id`;

function toAdminTestSummary(row: AdminTestSummaryRow): AdminTestSummary {
  return {
    id: row.id,
    userId: row.user_id ?? null,
    userDisplayName: row.user_display_name,
    workerId: row.worker_id,
    workerDisplayName: row.worker_display_name,
    modelId: row.model_id,
    modelFilename: row.model_filename ?? null,
    llamaCppBackend: row.llama_cpp_backend,
    status: row.status,
    error: row.error,
    startedAt: row.started_at,
    completedAt: row.completed_at,
    itemsTotal: row.items_total ?? 0,
    itemsDone: row.items_done ?? 0,
    itemsFailed: row.items_failed ?? 0,
  };
}

// --- Admin console ---
// Every function here is deliberately unscoped -- cross-tenant read is the
// whole point, gated at the ROUTE layer (routes/admin.ts's hostname +
// isSuperadmin hook), not here. Read-only in v1: no promote/demote/ban/edit.
export const adminRepo = {
  // Each card's definition lives in shared/types.ts's AdminStats doc
  // comment -- this query set mirrors it exactly. Deliberately NOT one big
  // COUNT(*)-per-table pass: "tested" and "performed" are filtered/distinct
  // subsets of the tables, not raw row counts.
  stats(): AdminStats {
    const db = getDb();
    const scalar = (sql: string): number => (db.prepare(sql).get() as { n: number }).n;

    // The local owner of machines approved without logins is not an account.
    const users = (db.prepare(`SELECT COUNT(*) AS n FROM users WHERE id != ?`).get(LOCAL_OWNER_ID) as { n: number }).n;
    // "Ever connected" per the AdminStats doc comment -- a worker row
    // created by enrolment but never heartbeated (abandoned before
    // approval, or approved but never actually started) must not inflate
    // this, same as app/client/src/pages/Dashboard.tsx's own
    // machinesEverConnected filter.
    const machines = scalar(`SELECT COUNT(DISTINCT machine_id) AS n FROM workers WHERE last_heartbeat_at IS NOT NULL`);

    // Individual physical executions (items x repeats), not run/job rows --
    // this app's own "runs" vocabulary, see Dashboard.tsx's own totalRuns
    // and its header comment ("'Runs' ... means repeats (-r), not sweep
    // combinations or job rows"). A raw COUNT(*) FROM runs would count Test
    // entities instead, which is a different number entirely once anyone
    // uses sweep repeats > 1.
    const runRows = db
      .prepare(
        `SELECT runs.config AS config,
                (SELECT COUNT(*) FROM run_items WHERE run_items.run_id = runs.id) AS items_total
         FROM runs`
      )
      .all() as { config: string; items_total: number }[];
    let runs = 0;
    for (const row of runRows) {
      let repeats = 1;
      try {
        const cfg = JSON.parse(row.config) as TestConfig;
        if (typeof cfg.sweep?.repeats === "number") repeats = cfg.sweep.repeats;
      } catch {
        // corrupt config blob -- fall back to repeats=1, same as a run with
        // no sweep config at all
      }
      runs += row.items_total * repeats;
    }

    // Models tested + quants tested share the same tested-model universe:
    // distinct models referenced by at least one run (GROUP BY m.id collapses
    // the join's per-run duplicates before quant parsing).
    const modelsTested = scalar(`SELECT COUNT(DISTINCT model_id) AS n FROM runs`);
    const testedModelRows = db
      .prepare(
        `SELECT m.filename AS filename, m.hf_file AS hf_file, m.metadata AS metadata
         FROM runs r JOIN models m ON m.id = r.model_id
         GROUP BY m.id`
      )
      .all() as { filename: string | null; hf_file: string | null; metadata: string }[];
    const quants = new Set<string>();
    for (const row of testedModelRows) {
      let meta: ModelMetadata | undefined;
      try {
        meta = JSON.parse(row.metadata || "{}") as ModelMetadata;
      } catch {
        // corrupt metadata blob -- fall through to the filename parse below
      }
      const quant =
        typeof meta?.quant === "string" && meta.quant.trim()
          ? meta.quant.trim().toUpperCase()
          : parseQuant(row.filename ?? row.hf_file ?? "");
      if (quant) quants.add(quant);
    }

    // Terminal outcomes only -- the same finished set countUnfinishedItems
    // defines ('done','failed','failed_oom','failed_unsupported','failed_timeout','cancelled');
    // still-'queued' or in-flight items haven't been performed yet.
    const tests = scalar(
      `SELECT COUNT(*) AS n FROM run_items WHERE status IN ('done','failed','failed_oom','failed_unsupported','failed_timeout','cancelled')`
    );

    return { users, machines, modelsTested, quants: quants.size, tests, runs };
  },

  // Filterable global runs table ("the filterable global runs
  // table" spec) -- User/Machine/Backend/Status filters, each optional.
  // Capped at 500 rows: this is an operator glancing at recent activity,
  // not a full-history export (that's GET /api/admin/results/export,
  // which has no such cap).
  listTests(filters: AdminTestFilters): AdminTestSummary[] {
    const rows = getDb()
      .prepare(
        `${ADMIN_TEST_SUMMARY_SELECT}
         WHERE (? IS NULL OR runs.user_id = ?)
           AND (? IS NULL OR runs.worker_id = ?)
           AND (? IS NULL OR runs.llama_cpp_backend = ?)
           AND (? IS NULL OR runs.status = ?)
         ORDER BY runs.started_at DESC
         LIMIT 500`
      )
      .all(
        filters.userId ?? null,
        filters.userId ?? null,
        filters.workerId ?? null,
        filters.workerId ?? null,
        filters.backend ?? null,
        filters.backend ?? null,
        filters.status ?? null,
        filters.status ?? null
      ) as AdminTestSummaryRow[];
    return rows.map(toAdminTestSummary);
  },

  // One row of the same shape, for the console's per-test page header
  // ("whose test is this, on which machine") -- undefined for an unknown id.
  getTestSummary(id: string): AdminTestSummary | undefined {
    const row = getDb().prepare(`${ADMIN_TEST_SUMMARY_SELECT} WHERE runs.id = ?`).get(id) as
      AdminTestSummaryRow | undefined;
    return row ? toAdminTestSummary(row) : undefined;
  },

  // Global user list -- id/display name/superadmin-relevant identity info
  // is intentionally NOT included (isSuperadmin is env-derived, not a DB
  // fact about a user row, see superadmin.ts); just enough to identify an
  // account in the admin UI. Leaves out the local owner, as stats() does.
  listUsers(): AdminUserSummary[] {
    const rows = getDb()
      .prepare(
        `SELECT id, display_name, avatar_url, created_at, last_login_at FROM users WHERE id != ? ORDER BY created_at ASC`
      )
      .all(LOCAL_OWNER_ID) as {
      id: string;
      display_name: string | null;
      avatar_url: string | null;
      created_at: number;
      last_login_at: number | null;
    }[];
    return rows.map((r) => ({
      id: r.id,
      displayName: r.display_name,
      avatarUrl: r.avatar_url,
      createdAt: r.created_at,
      lastLoginAt: r.last_login_at,
    }));
  },
};
