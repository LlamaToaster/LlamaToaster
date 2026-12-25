// How far each sweep of the Hugging Face index has got, kept in the meta table.

import { getDb } from "../db/migrate.js";

// Fresh key names, deliberately NOT reusing the pre-redesign keys
// (hf_index_discovery_cursor / hf_index_initial_complete / hf_index_last_
// modified_bookmark) -- those described progress through a downloads-sorted
// crawl. Feeding a downloads-sort cursor into a createdAt-sort query is
// meaningless (HF's opaque cursor tokens are query-specific), and an instance
// that had already finished its old downloads-sorted bootstrap would read
// "backlog complete" as true from day one under the new code, permanently
// skipping the createdAt backlog walk and getting stuck re-scanning the same
// top-N newest repos every tick with no bookmark ever seeded. Fresh keys mean
// every deployment -- fresh or upgraded -- cleanly (re)starts the backlog
// walk under the new ordering; the old keys are simply orphaned in the meta
// table.
const BACKLOG_CURSOR_KEY = "hf_index_backlog_cursor";
const RECENT_BOOKMARK_KEY = "hf_index_recent_bookmark";
const BACKLOG_COMPLETE_KEY = "hf_index_backlog_complete";
// State of a recent sweep that has not reached its bookmark yet: where it
// stopped, and the newest createdAt it saw, which becomes the bookmark once
// it gets there. Both are cleared when the sweep completes.
const RECENT_RESUME_CURSOR_KEY = "hf_index_recent_sweep_resume_cursor";
const RECENT_RESUME_NEWEST_KEY = "hf_index_recent_sweep_resume_newest";
// Deliberately distinct from the orphaned pre-redesign key
// "hf_index_last_modified_bookmark" mentioned above (same reasoning: that key
// tracked a downloads-sorted crawl's cursor, a different semantic from this
// sweep's "max lastModified already covered" bookmark).
const LASTMODIFIED_BOOKMARK_KEY = "hf_index_lastmodified_sweep_bookmark";
// Short-lived state for an in-progress (not-yet-complete) lastModified
// sweep: when a burst pushes more changed repos above the bookmark than one
// tick's batch can cover, these persist the HF pagination cursor and the
// running max lastModified seen so far, so the *next* tick continues
// forward from there instead of restarting at the top and re-covering the
// same slice. Both are cleared the moment a sweep completes. See
// scanLastModifiedRepos's doc comment for why resuming a cursor here (a
// single-tick gap) is safe in a way the multi-day backlog cursor above is
// not.
const LASTMODIFIED_RESUME_CURSOR_KEY = "hf_index_lastmodified_sweep_resume_cursor";
const LASTMODIFIED_RESUME_NEWEST_KEY = "hf_index_lastmodified_sweep_resume_newest";

// Empty string in the meta row (rather than deleting it) means "wrapped back
// to the start" -- same as never having a cursor at all.
export function getBacklogCursor(): string | undefined {
  const row = getDb().prepare(`SELECT value FROM meta WHERE key = ?`).get(BACKLOG_CURSOR_KEY) as
    | { value: string }
    | undefined;
  return row?.value || undefined;
}

export function setBacklogCursor(cursor: string | null): void {
  getDb()
    .prepare(
      `INSERT INTO meta (key, value) VALUES (?, ?)
        ON CONFLICT(key) DO UPDATE SET value = excluded.value`
    )
    .run(BACKLOG_CURSOR_KEY, cursor ?? "");
}

export function getRecentBookmark(): number | undefined {
  const row = getDb().prepare(`SELECT value FROM meta WHERE key = ?`).get(RECENT_BOOKMARK_KEY) as
    | { value: string }
    | undefined;
  if (!row?.value) return undefined;
  const n = Number(row.value);
  return Number.isFinite(n) && n > 0 ? n : undefined;
}

export function setRecentBookmark(ms: number): void {
  getDb()
    .prepare(
      `INSERT INTO meta (key, value) VALUES (?, ?)
        ON CONFLICT(key) DO UPDATE SET value = excluded.value`
    )
    .run(RECENT_BOOKMARK_KEY, String(ms));
}

export function getRecentResumeCursor(): string | undefined {
  const row = getDb().prepare(`SELECT value FROM meta WHERE key = ?`).get(RECENT_RESUME_CURSOR_KEY) as
    | { value: string }
    | undefined;
  return row?.value || undefined;
}

export function getRecentResumeNewest(): number | undefined {
  const row = getDb().prepare(`SELECT value FROM meta WHERE key = ?`).get(RECENT_RESUME_NEWEST_KEY) as
    | { value: string }
    | undefined;
  const n = Number(row?.value);
  return Number.isFinite(n) && n > 0 ? n : undefined;
}

export function setRecentResume(cursor: string | null, newestMs: number | null): void {
  const upsert = getDb().prepare(
    `INSERT INTO meta (key, value) VALUES (?, ?)
      ON CONFLICT(key) DO UPDATE SET value = excluded.value`
  );
  upsert.run(RECENT_RESUME_CURSOR_KEY, cursor ?? "");
  upsert.run(RECENT_RESUME_NEWEST_KEY, newestMs == null ? "" : String(newestMs));
}

export function getLastModifiedBookmark(): number | undefined {
  const row = getDb().prepare(`SELECT value FROM meta WHERE key = ?`).get(LASTMODIFIED_BOOKMARK_KEY) as
    | { value: string }
    | undefined;
  if (!row?.value) return undefined;
  const n = Number(row.value);
  return Number.isFinite(n) && n > 0 ? n : undefined;
}

export function setLastModifiedBookmark(ms: number): void {
  getDb()
    .prepare(
      `INSERT INTO meta (key, value) VALUES (?, ?)
        ON CONFLICT(key) DO UPDATE SET value = excluded.value`
    )
    .run(LASTMODIFIED_BOOKMARK_KEY, String(ms));
}

// Empty string means "no resume cursor pending" -- same convention as
// getBacklogCursor. Only meaningful while a lastModified sweep is mid-burst
// (see LASTMODIFIED_RESUME_CURSOR_KEY above); cleared once that sweep
// completes.
export function getLastModifiedResumeCursor(): string | undefined {
  const row = getDb().prepare(`SELECT value FROM meta WHERE key = ?`).get(LASTMODIFIED_RESUME_CURSOR_KEY) as
    | { value: string }
    | undefined;
  return row?.value || undefined;
}

export function setLastModifiedResumeCursor(cursor: string | null): void {
  getDb()
    .prepare(
      `INSERT INTO meta (key, value) VALUES (?, ?)
        ON CONFLICT(key) DO UPDATE SET value = excluded.value`
    )
    .run(LASTMODIFIED_RESUME_CURSOR_KEY, cursor ?? "");
}

export function getLastModifiedResumeNewest(): number | undefined {
  const row = getDb().prepare(`SELECT value FROM meta WHERE key = ?`).get(LASTMODIFIED_RESUME_NEWEST_KEY) as
    | { value: string }
    | undefined;
  if (!row?.value) return undefined;
  const n = Number(row.value);
  return Number.isFinite(n) && n > 0 ? n : undefined;
}

export function setLastModifiedResumeNewest(ms: number | null): void {
  getDb()
    .prepare(
      `INSERT INTO meta (key, value) VALUES (?, ?)
        ON CONFLICT(key) DO UPDATE SET value = excluded.value`
    )
    .run(LASTMODIFIED_RESUME_NEWEST_KEY, ms == null ? "" : String(ms));
}

export function isBacklogComplete(): boolean {
  const row = getDb().prepare(`SELECT value FROM meta WHERE key = ?`).get(BACKLOG_COMPLETE_KEY) as
    | { value: string }
    | undefined;
  return row?.value === "1";
}

export function setBacklogComplete(v: boolean): void {
  getDb()
    .prepare(
      `INSERT INTO meta (key, value) VALUES (?, ?)
        ON CONFLICT(key) DO UPDATE SET value = excluded.value`
    )
    .run(BACKLOG_COMPLETE_KEY, v ? "1" : "0");
}
