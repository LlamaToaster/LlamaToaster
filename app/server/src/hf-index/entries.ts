// Rows of the Hugging Face index: writing, soft-deleting and finding stale ones.

import { getDb } from "../db/migrate.js";
import type { HfGgufIndexEntry } from "../../../../shared/types.js";

// Upsert a single entry into the hf_gguf_index table.
// Composite PK (sha256, repo_id, filename) so mirrored content keeps distinct rows.
// deleted_at (and replaced_by_sha256, see markSupersededEntries) are always
// cleared on upsert -- content that reappears (a false 404, a genuinely
// republished repo/file, or a revert to a prior exact version) automatically
// heals out of any prior soft-delete/supersede. Neither field is read from
// `entry` -- both are fully self-managed by this function (clears) and
// markSupersededEntries (sets, on *other* rows for the same repo/filename).
export function upsertHfGgufEntry(entry: HfGgufIndexEntry): void {
  getDb()
    .prepare(
      `INSERT INTO hf_gguf_index (sha256, repo_id, filename, revision, file_size, last_seen, deleted_at, replaced_by_sha256)
       VALUES (?, ?, ?, ?, ?, ?, NULL, NULL)
       ON CONFLICT(sha256, repo_id, filename) DO UPDATE SET
          revision = excluded.revision,
          file_size = excluded.file_size,
          last_seen = excluded.last_seen,
          deleted_at = NULL,
          replaced_by_sha256 = NULL,
          renamed_to = NULL`
    )
    .run(entry.sha256, entry.repo_id, entry.filename, entry.revision, entry.file_size, entry.last_seen);
}

export function markRepoRenamed(oldRepoId: string, newRepoId: string): void {
  getDb().prepare("UPDATE hf_gguf_index SET renamed_to = ? WHERE repo_id = ?").run(newRepoId, oldRepoId);
  // Same repository, so what was learned about it carries over to the new name.
  getDb()
    .prepare(
      `INSERT OR IGNORE INTO hf_repo_duplicate_fact (repo_id, duplicated_from, created_at, checked_at)
       SELECT ?, duplicated_from, created_at, checked_at FROM hf_repo_duplicate_fact WHERE repo_id = ?`
    )
    .run(newRepoId, oldRepoId);
}

// Soft-delete other live rows for the same (repo_id, filename) whose sha256
// differs from the one just indexed -- i.e. this path was re-uploaded with
// different content, not removed. Distinct from pruneRepoEntries (which
// only catches a filename disappearing from the tree entirely): this
// catches the filename staying present but its content changing.
// deleted_at IS NULL guard makes this idempotent across repeated scans (a
// row already-superseded keeps its original replaced_by_sha256 pointer --
// see HfGgufIndexEntry.replaced_by_sha256's doc comment on this being a
// single-hop pointer, not chased forward through later re-uploads) and
// matches the same guard markRepoDeleted/pruneRepoEntries already use.
export function markSupersededEntries(repoId: string, filename: string, currentSha256: string, now: number): number {
  return getDb()
    .prepare(
      `UPDATE hf_gguf_index SET deleted_at = ?, replaced_by_sha256 = ?
       WHERE repo_id = ? AND filename = ? AND sha256 != ? AND deleted_at IS NULL`
    )
    .run(now, currentSha256, repoId, filename, currentSha256).changes;
}

// Count total entries in the index (for admin/health display). Includes
// soft-deleted rows -- this is a raw row count, not a "live entries" count.
export function countHfGgufEntries(): number {
  const row = getDb().prepare("SELECT COUNT(*) AS c FROM hf_gguf_index").get() as { c: number };
  return row.c;
}

// Find repos whose last_seen is older than the given timestamp (i.e. due for
// an incremental refresh). Excludes repos already soft-deleted -- there's no
// value in a background loop repeatedly re-polling a confirmed-gone repo;
// re-discovery of a repo that reappears after deletion is handled lazily (or
// not at all -- see hf-index.ts's doc comment) rather than by this loop.
export function findStaleRepos(cutoffTs: number, limit: number): string[] {
  const rows = getDb()
    .prepare(
      `SELECT DISTINCT repo_id FROM hf_gguf_index
       WHERE last_seen < ? AND deleted_at IS NULL
       ORDER BY last_seen ASC
       LIMIT ?`
    )
    .all(cutoffTs, limit) as { repo_id: string }[];
  return rows.map((r) => r.repo_id);
}

// Soft-delete entries for a repo that no longer exists or has no GGUF files.
// Called after a repo's tree fetch returns empty or a confirmed 404. Rows are
// marked deleted_at, never hard-removed -- upsertHfGgufEntry clears it again
// if the content reappears, and the client can show a "removed from Hugging
// Face" note instead of the match just disappearing. Returns the number of
// rows newly marked (for the caller's `removed` count).
export function markRepoDeleted(repoId: string, now: number): number {
  return getDb()
    .prepare("UPDATE hf_gguf_index SET deleted_at = ? WHERE repo_id = ? AND deleted_at IS NULL")
    .run(now, repoId).changes;
}

// Soft-delete rows for a repo whose filename is no longer present in the
// repo's current tree (a file was renamed, replaced, or removed since the
// last scan). keepFilenames is the complete set of .gguf paths returned by
// listHfGgufFiles for this repo -- rows whose filename isn't in that set are
// stale and get marked deleted_at. Returns the number of rows newly marked.
//
// Stages keepFilenames in a temp table rather than binding them as `NOT IN
// (?,?,...)` query params: that list is capped by SQLite's ~999
// bound-parameter limit per statement, and a repo with more GGUF files than
// one chunk needs splitting across multiple statements -- but each chunk
// would only see ITS OWN filenames, wrongly marking rows deleted that are
// legitimately kept by a *different* chunk. A temp table + subquery evaluates
// the full keep-set in one comparison, with no size limit on how many
// filenames it can hold.
export function pruneRepoEntries(repoId: string, keepFilenames: string[]): number {
  if (keepFilenames.length === 0) {
    return markRepoDeleted(repoId, Date.now());
  }
  const db = getDb();
  db.exec(`CREATE TEMP TABLE IF NOT EXISTS _hf_index_keep_filenames (filename TEXT PRIMARY KEY)`);
  const tx = db.transaction((filenames: string[], now: number) => {
    db.exec(`DELETE FROM _hf_index_keep_filenames`);
    const insert = db.prepare(`INSERT OR IGNORE INTO _hf_index_keep_filenames (filename) VALUES (?)`);
    for (const f of filenames) insert.run(f);
    const result = db
      .prepare(
        `UPDATE hf_gguf_index SET deleted_at = ?
         WHERE repo_id = ? AND deleted_at IS NULL
           AND filename NOT IN (SELECT filename FROM _hf_index_keep_filenames)`
      )
      .run(now, repoId);
    db.exec(`DELETE FROM _hf_index_keep_filenames`);
    return result.changes;
  });
  return tx(keepFilenames, Date.now());
}

// Update last_seen for all entries belonging to a repo (called after a
// successful refresh, even if no files changed -- the repo itself was
// confirmed to still exist and be GGUF-capable).
export function touchRepoEntries(repoId: string, now: number): void {
  getDb().prepare("UPDATE hf_gguf_index SET last_seen = ? WHERE repo_id = ?").run(now, repoId);
}
