// The three walks over Hugging Face's listings that find repos to scan.

import { log } from "../log.js";
import { HF_INDEX_TIMEOUT_MS } from "./config.js";

// Discover up to `limit` repo ids via HF's search API, continuing from
// `startCursor` (undefined = start of the listing). Sorted by createdAt
// descending -- newest-created first, since recency matters more than
// lifetime downloads for this tool (see hf-index.ts's doc comment), and createdAt
// never changes after upload so HF's cursor pagination stays stable across a
// walk that can span days. Returns the cursor to resume from next time; null
// means the listing was exhausted (caller should wrap back to start).
// `complete` is true only when the listing was exhausted cleanly (a null
// nextCursor after a successful page) -- false on an error or a limit-filled
// page, so callers know a null nextCursor isn't a fake "wrapped" signal.
// `newestCreatedAtMs` is the max createdAt seen this call (null if none) --
// used to seed the recent-sweep bookmark from the backlog walk's first page.
export async function scanNewRepos(
  limit: number,
  startCursor?: string
): Promise<{ repoIds: string[]; nextCursor: string | null; complete: boolean; newestCreatedAtMs: number | null }> {
  const { searchHfGgufModels } = await import("../hf.js");
  const found: string[] = [];
  let cursor: string | null = startCursor ?? null;
  let scanned = 0;
  let complete = false;
  let newestCreatedAtMs: number | null = null;

  while (scanned < limit) {
    try {
      const page = await searchHfGgufModels("", HF_INDEX_TIMEOUT_MS, "backlog-walk", {
        sort: "createdAt",
        direction: -1,
        limit: Math.min(50, limit - scanned),
        cursor: cursor ?? undefined,
      });
      if (page.items.length === 0) {
        // Empty page: nothing more to scan. Stop regardless of nextCursor to
        // avoid an infinite loop if HF ever returns a non-null cursor with an
        // empty page. complete only if the listing truly ended.
        complete = page.nextCursor == null;
        break;
      }
      for (const item of page.items) {
        found.push(item.id);
        if (item.created_at) {
          const ts = Date.parse(item.created_at);
          if (Number.isFinite(ts) && (newestCreatedAtMs == null || ts > newestCreatedAtMs)) {
            newestCreatedAtMs = ts;
          }
        }
      }
      scanned += page.items.length;
      cursor = page.nextCursor;
      if (!cursor) {
        complete = true;
        break;
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      log.warn(`[hf-index] scanNewRepos discovery error: ${msg}`);
      break;
    }
  }

  return { repoIds: found, nextCursor: cursor, complete, newestCreatedAtMs };
}

// Incremental "what's new" sweep: sort by createdAt descending, keep a
// bookmark of the newest timestamp already indexed, and stop paging as soon
// as we hit a repo older than that bookmark. That's a handful of requests per
// tick instead of walking the whole catalog. `complete` is true only when the
// sweep actually reached the bookmark (or exhausted the listing) -- an error
// or a limit-filled page returns complete=false, and the caller must NOT
// advance the bookmark in that case (advancing past an unreached boundary
// would skip every repo between the last page and the old bookmark, since the
// new bookmark would already be past them). Instead it passes `resumeCursor`
// back in as `startCursor` next tick: restarting at the top would re-read the
// same newest `limit` repos forever once the gap is wider than that.
// createdAt is immutable, so the cursor stays good however long that takes.
export async function scanRecentRepos(
  limit: number,
  bookmarkMs?: number,
  startCursor?: string
): Promise<{
  repoIds: string[];
  newestSeenMs: number | null;
  oldestSeenMs: number | null;
  complete: boolean;
  resumeCursor: string | null;
}> {
  const { searchHfGgufModels } = await import("../hf.js");
  const found: string[] = [];
  let cursor: string | null = startCursor ?? null;
  let newestSeenMs: number | null = null;
  let oldestSeenMs: number | null = null;
  let scanned = 0;
  let complete = false;

  while (scanned < limit) {
    let page;
    try {
      page = await searchHfGgufModels("", HF_INDEX_TIMEOUT_MS, "recent-sweep", {
        sort: "createdAt",
        direction: -1,
        limit: Math.min(50, limit - scanned),
        cursor: cursor ?? undefined,
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      log.warn(`[hf-index] scanRecentRepos sweep error: ${msg}`);
      break;
    }

    if (page.items.length === 0) {
      // Empty page: nothing more to scan. Stop regardless of nextCursor to
      // avoid an infinite loop if HF ever returns a non-null cursor with an
      // empty page. complete only if the listing truly ended.
      complete = page.nextCursor == null;
      break;
    }

    let hitBookmark = false;
    for (const item of page.items) {
      const ts = item.created_at ? Date.parse(item.created_at) : 0;
      if (Number.isFinite(ts) && ts > 0) {
        if (newestSeenMs == null || ts > newestSeenMs) newestSeenMs = ts;
      }
      // Stop when we reach a repo older than bookmark; keep == as overlap
      // so a same-ms update isn't missed (idempotent re-scan is fine).
      if (bookmarkMs != null && ts !== 0 && ts < bookmarkMs) {
        hitBookmark = true;
        break;
      }
      if (Number.isFinite(ts) && ts > 0 && (oldestSeenMs == null || ts < oldestSeenMs)) oldestSeenMs = ts;
      found.push(item.id);
      scanned++;
      if (scanned >= limit) break;
    }

    if (hitBookmark) {
      complete = true;
      break;
    }
    cursor = page.nextCursor;
    if (!cursor) {
      complete = true;
      break;
    }
    // bookmarkMs set and page had no overlap yet → continue paging
    // If bookmarkMs undefined (first run) we just fill up to limit.
  }

  return { repoIds: found, newestSeenMs, oldestSeenMs, complete, resumeCursor: complete ? null : cursor };
}

// Incremental "what changed" sweep: sort by lastModified descending, keep a
// bookmark of the newest lastModified already covered, and stop paging as
// soon as we hit a repo older than that bookmark. Structurally close to
// scanRecentRepos above, but on the mutable lastModified field instead of
// the immutable createdAt one -- this is what catches content changes
// (new/updated GGUF files, or a file removed) on repos already in the
// index, cheaply, instead of relying on the 24h-timer staleness refresh to
// eventually stumble onto them.
//
// In the steady-state case (bookmark from last tick is recent), this
// reaches the bookmark within the first page and `startCursor` is unused --
// there's no need to resume anything when the whole gap fits in one call.
// The resume cursor exists for the *burst* case: more repos changed since
// the bookmark than `limit` allows in one tick. Without it, every tick
// would restart at position #1 of the lastModified-desc listing and, since
// that ranking is roughly stable minus new arrivals, keep re-covering
// roughly the same top slice instead of making progress toward the older
// (but still-unindexed) end of the burst -- the bookmark would never
// advance until the burst rate dropped below `limit`/tick. Passing the
// cursor this call stopped at back in as `startCursor` next time fixes
// that: each tick reaches further into the burst instead of restarting.
//
// Resuming a cursor across this short a gap (one tick, ~60s, only while
// actively mid-burst) is safe in a way the multi-day backlog cursor in
// scanNewRepos is not: the only failure mode is a repo that gets touched
// again in that ~60s window and jumps back ahead of the stored cursor
// position -- not a real loss, since it'll simply be re-covered whenever a
// sweep finally completes and the bookmark advances past it. A multi-day
// resume under the same mutable sort key would see far more reshuffling
// and could plausibly skip things for good, which is why that walk uses
// immutable createdAt instead.
//
// `complete` is true only when the sweep actually reached the bookmark (or
// exhausted the listing) -- same contract as scanRecentRepos: the caller
// must NOT advance the bookmark on an incomplete sweep (error or
// limit-filled page), since that would skip every repo between the last
// page examined and the true old bookmark. `resumeCursor` is null exactly
// when complete is true (nothing left to resume); otherwise it's where this
// call stopped, for the caller to pass back in as `startCursor` next tick.
//
// Note: with `bookmarkMs` undefined (no bookmark set yet -- a fresh
// database), `complete` will practically never become true on its own,
// since there's no bookmark to hit and this walk would otherwise have to
// reach the literal end of the entire catalog first. That's fine -- it's
// the caller's job (runIndexTick) to special-case "no bookmark yet" as a
// one-time seed from whatever this first call sees, rather than waiting for
// `complete`. This function itself has no opinion on that; it just reports
// what it found.
export async function scanLastModifiedRepos(
  limit: number,
  bookmarkMs?: number,
  startCursor?: string
): Promise<{ repoIds: string[]; newestSeenMs: number | null; complete: boolean; resumeCursor: string | null }> {
  const { searchHfGgufModels } = await import("../hf.js");
  const found: string[] = [];
  let cursor: string | null = startCursor ?? null;
  let newestSeenMs: number | null = null;
  let scanned = 0;
  let complete = false;

  while (scanned < limit) {
    let page;
    try {
      page = await searchHfGgufModels("", HF_INDEX_TIMEOUT_MS, "lastmodified-sweep", {
        sort: "lastModified",
        direction: -1,
        limit: Math.min(50, limit - scanned),
        cursor: cursor ?? undefined,
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      log.warn(`[hf-index] scanLastModifiedRepos sweep error: ${msg}`);
      break;
    }

    if (page.items.length === 0) {
      // Empty page: nothing more to scan. Stop regardless of nextCursor to
      // avoid an infinite loop if HF ever returns a non-null cursor with an
      // empty page. complete only if the listing truly ended.
      complete = page.nextCursor == null;
      break;
    }

    let hitBookmark = false;
    for (const item of page.items) {
      const ts = item.last_modified ? Date.parse(item.last_modified) : 0;
      if (Number.isFinite(ts) && ts > 0) {
        if (newestSeenMs == null || ts > newestSeenMs) newestSeenMs = ts;
      }
      // Stop when we reach a repo older than bookmark; keep == as overlap
      // so a same-ms update isn't missed (idempotent re-scan is fine).
      if (bookmarkMs != null && ts !== 0 && ts < bookmarkMs) {
        hitBookmark = true;
        break;
      }
      found.push(item.id);
      scanned++;
      if (scanned >= limit) break;
    }

    if (hitBookmark) {
      complete = true;
      break;
    }
    cursor = page.nextCursor;
    if (!cursor) {
      complete = true;
      break;
    }
    // bookmarkMs set and page had no overlap yet → continue paging
    // If bookmarkMs undefined (first run) we just fill up to limit.
  }

  return { repoIds: found, newestSeenMs, complete, resumeCursor: complete ? null : cursor };
}
