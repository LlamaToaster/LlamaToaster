// What is known about a repo being a duplicate of another, cached for good.

import { getDb } from "../db/migrate.js";

export interface RepoDuplicateFactRow {
  repo_id: string;
  duplicated_from: string | null;
  created_at: number | null;
  checked_at: number;
}

// Both fields are immutable once resolved (see schema.sql's own comment on
// hf_repo_duplicate_fact), so this is a permanent cache -- no staleness
// window, no re-check schedule. Exported for resolveDuplicateFactInBackground
// and for tests to seed a fact directly without going through a real HF call.
export function upsertRepoDuplicateFact(fact: {
  repo_id: string;
  duplicated_from: string | null;
  created_at: number | null;
  checked_at: number;
}): void {
  getDb()
    .prepare(
      `INSERT INTO hf_repo_duplicate_fact (repo_id, duplicated_from, created_at, checked_at)
       VALUES (?, ?, ?, ?)
       ON CONFLICT(repo_id) DO UPDATE SET
         duplicated_from = excluded.duplicated_from,
         created_at = excluded.created_at,
         checked_at = excluded.checked_at`
    )
    .run(fact.repo_id, fact.duplicated_from, fact.created_at, fact.checked_at);
}

export function getRepoDuplicateFacts(repoIds: string[]): Map<string, RepoDuplicateFactRow> {
  if (repoIds.length === 0) return new Map();
  const placeholders = repoIds.map(() => "?").join(",");
  const rows = getDb()
    .prepare(
      `SELECT repo_id, duplicated_from, created_at, checked_at
       FROM hf_repo_duplicate_fact
       WHERE repo_id IN (${placeholders})`
    )
    .all(...repoIds) as RepoDuplicateFactRow[];
  return new Map(rows.map((r) => [r.repo_id, r]));
}
