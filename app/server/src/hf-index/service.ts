// The background service: one tick after another, and its status.

import { log } from "../log.js";
import { getRateLimitStatus, isHfTokenConfigured, takeAdmittedSummary } from "../hf-rate-limit.js";
import {
  getBacklogBatchSize,
  getLastModifiedBatchSize,
  getMaxReposPerTick,
  getRecentBatchSize,
  getStaleRefreshMode,
  HF_INDEX_REFRESH_INTERVAL_MS,
  HF_INDEX_TICK_INTERVAL_MS,
  HF_INDEX_TIMEOUT_MS,
} from "./config.js";
import { countHfGgufEntries, findStaleRepos } from "./entries.js";
import {
  getBacklogCursor,
  getLastModifiedBookmark,
  getLastModifiedResumeCursor,
  getLastModifiedResumeNewest,
  getRecentBookmark,
  getRecentResumeCursor,
  getRecentResumeNewest,
  isBacklogComplete,
  setBacklogComplete,
  setBacklogCursor,
  setLastModifiedBookmark,
  setLastModifiedResumeCursor,
  setLastModifiedResumeNewest,
  setRecentBookmark,
  setRecentResume,
} from "./markers.js";
import { scanHfRepo } from "./scanRepo.js";
import { scanLastModifiedRepos, scanNewRepos, scanRecentRepos } from "./sweeps.js";

// Background service state.
let refreshTimer: ReturnType<typeof setTimeout> | null = null;
let serviceStarted = false;
let isRunning = false;
let lastTickAt: number | null = null;
let totalIndexed = 0;

export function getHfIndexStatus(): {
  isRunning: boolean;
  lastTickAt: number | null;
  totalEntries: number;
  totalIndexed: number;
  hfTokenConfigured: boolean;
  backlogBatchSize: number;
  recentBatchSize: number;
  lastModifiedBatchSize: number;
  maxReposPerTick: number;
  rateLimits: ReturnType<typeof getRateLimitStatus>;
  backlogComplete: boolean;
  recentBookmark: number | null;
  lastModifiedBookmark: number | null;
  // True while the lastModified sweep is mid-burst (more repos changed since
  // the bookmark than one tick's batch could cover) and resuming forward
  // across ticks instead of having caught up. Healthy operation is this
  // being false almost always; frequently true means lastModifiedBatchSize
  // is undersized for real HF activity.
  lastModifiedSweepCatchingUp: boolean;
  staleRefreshMode: "background" | "on-demand";
} {
  return {
    isRunning,
    lastTickAt,
    totalEntries: countHfGgufEntries(),
    totalIndexed,
    hfTokenConfigured: isHfTokenConfigured(),
    backlogBatchSize: getBacklogBatchSize(),
    recentBatchSize: getRecentBatchSize(),
    lastModifiedBatchSize: getLastModifiedBatchSize(),
    maxReposPerTick: getMaxReposPerTick(),
    rateLimits: getRateLimitStatus(),
    backlogComplete: isBacklogComplete(),
    recentBookmark: getRecentBookmark() ?? null,
    lastModifiedBookmark: getLastModifiedBookmark() ?? null,
    lastModifiedSweepCatchingUp: getLastModifiedResumeCursor() != null,
    staleRefreshMode: getStaleRefreshMode(),
  };
}

// Run one index tick: a one-time backlog walk (until it wraps once) plus a
// perpetual recent top-up and last-modified sweep, plus staleness refresh
// (unless HF_INDEX_STALENESS_REFRESH_MODE=on-demand, see getStaleRefreshMode).
// See hf-index.ts's doc comment for the full shape and why deletion isn't
// handled by a background crawl here.
export async function runIndexTick(): Promise<{ indexed: number; repos: number }> {
  if (isRunning) return { indexed: 0, repos: 0 };
  isRunning = true;
  let indexedTotal = 0;
  const now = Date.now();
  const backlogBatch = getBacklogBatchSize();
  const recentBatch = getRecentBatchSize();
  const lastModifiedBatch = getLastModifiedBatchSize();
  const maxStale = getMaxReposPerTick();

  const rl = getRateLimitStatus();
  const usage = `window api ${rl.api.usedInWindow}/${rl.api.limit} resolvers ${rl.resolvers.usedInWindow}/${rl.resolvers.limit}`;
  if (process.env.LOG_LEVEL === "debug") {
    log.debug(
      `[hf-index] tick start: token=${isHfTokenConfigured() ? "yes" : "no"} backlogBatch=${backlogBatch} recentBatch=${recentBatch} lastModifiedBatch=${lastModifiedBatch} staleCap=${maxStale} staleRefreshMode=${getStaleRefreshMode()} backlogComplete=${isBacklogComplete()} recentBookmark=${getRecentBookmark() ?? "none"} recentResume=${getRecentResumeCursor() != null ? "catching-up" : "none"} lastModifiedBookmark=${getLastModifiedBookmark() ?? "none"} lastModifiedResume=${getLastModifiedResumeCursor() != null ? "mid-burst" : "none"} ${usage}`
    );
  } else {
    log.info(`[hf-index] tick start: ${usage}`);
  }

  // Collect every repo we intend to scan this tick into a Set so the same
  // repo can't be re-scanned by the backlog walk, the recent sweep, and
  // staleness refresh in one tick (wastes API quota; the index is idempotent
  // so a duplicate scan has no other effect).
  const toScan = new Set<string>();

  // Progress-marker writes (backlog cursor, recent/lastModified bookmarks)
  // computed below but deferred until every repo discovered this tick has
  // actually been scanned -- see the flush after the scan loop for why.
  const pendingWrites: Array<() => void> = [];

  try {
    if (!isBacklogComplete()) {
      const startCursor = getBacklogCursor();
      const { repoIds, nextCursor, complete, newestCreatedAtMs } = await scanNewRepos(backlogBatch, startCursor);
      for (const repoId of repoIds) toScan.add(repoId);
      pendingWrites.push(() => setBacklogCursor(nextCursor));
      // Seed the top-up bookmark from the very first page, not just at wrap
      // -- lets the recency sweep start covering new uploads from tick 1
      // instead of waiting for the (multi-week) backlog walk to finish.
      if (getRecentBookmark() == null && newestCreatedAtMs != null) {
        pendingWrites.push(() => setRecentBookmark(newestCreatedAtMs));
      }
      if (complete && nextCursor === null) {
        pendingWrites.push(() => {
          setBacklogComplete(true);
          log.info(
            "[hf-index] backlog walk complete -- newest→oldest catalog fully covered, switching to recent-only top-up"
          );
        });
      }
    }

    // Runs every tick, from tick 1, independent of backlog progress.
    const bookmarkMs = getRecentBookmark();
    const resumeRecentNewestMs = getRecentResumeNewest();
    const recent = await scanRecentRepos(recentBatch, bookmarkMs, getRecentResumeCursor());
    const recentIds = recent.repoIds;
    for (const repoId of recentIds) toScan.add(repoId);
    // The newest repo of the whole catch-up is in its first leg, not this one.
    const newestRecentMs = Math.max(resumeRecentNewestMs ?? 0, recent.newestSeenMs ?? 0) || null;
    // Only advance the bookmark when the sweep actually reached it (or
    // exhausted the listing). Advancing after an error- or limit-truncated
    // sweep would jump the bookmark past repos that were never returned,
    // permanently skipping them.
    if (recent.complete) {
      pendingWrites.push(() => {
        setRecentResume(null, null);
        if (newestRecentMs != null && (bookmarkMs == null || newestRecentMs > bookmarkMs)) {
          setRecentBookmark(newestRecentMs);
        }
      });
    } else if (bookmarkMs != null && recent.resumeCursor != null) {
      pendingWrites.push(() => setRecentResume(recent.resumeCursor, newestRecentMs));
    }
    if (recentIds.length > 0) {
      const iso = (ms: number | null | undefined) => (ms ? new Date(ms).toISOString() : "none");
      const progress =
        recent.complete || bookmarkMs == null
          ? `bookmark ${iso(bookmarkMs)} → ${iso(newestRecentMs)}`
          : `catching up: reached ${iso(recent.oldestSeenMs)}, bookmark ${iso(bookmarkMs)}`;
      log.info(`[hf-index] recent sweep: ${recentIds.length} repos (${progress})`);
    }

    // Runs every tick, independent of backlog progress -- catches content
    // changes (new/updated/removed GGUF files) on repos already in the
    // index far more cheaply than the staleness refresh below, since it
    // only pages through what HF itself reports as recently touched instead
    // of blind-refetching every repo's file tree on a timer.
    const lastModifiedBookmarkMs = getLastModifiedBookmark();
    // Only set while a prior tick's sweep hit its batch cap before reaching
    // the bookmark (a burst) -- lets this tick continue forward from where
    // that one stopped instead of restarting at the top and re-covering the
    // same slice. See scanLastModifiedRepos's doc comment.
    const resumeCursor = getLastModifiedResumeCursor();
    const resumeNewestMs = getLastModifiedResumeNewest();
    const {
      repoIds: changedIds,
      newestSeenMs: newestModifiedMsThisCall,
      complete: lastModifiedComplete,
      resumeCursor: nextResumeCursor,
    } = await scanLastModifiedRepos(lastModifiedBatch, lastModifiedBookmarkMs, resumeCursor);
    for (const repoId of changedIds) toScan.add(repoId);
    // Combine with whatever a prior incomplete call already saw, so a
    // completing tick advances the bookmark to the true newest seen across
    // the whole multi-tick burst, not just this last leg of it.
    const newestModifiedMs =
      resumeNewestMs != null
        ? newestModifiedMsThisCall != null
          ? Math.max(resumeNewestMs, newestModifiedMsThisCall)
          : resumeNewestMs
        : newestModifiedMsThisCall;
    let lastModifiedOutcome: "seeded" | "complete" | "resuming";
    if (lastModifiedBookmarkMs == null) {
      // First run ever, no bookmark yet: don't try to walk backward through
      // the whole catalog to "complete" a sweep that has nothing real to
      // catch up on -- the createdAt backlog walk above is already
      // responsible for visiting every existing repo at least once. Just
      // take whatever this one call saw as the starting line and watch for
      // changes from here on -- the same shortcut scanRecentRepos gets for
      // free via its bookmark being seeded off the backlog walk's first
      // page. Without this, a fresh database would make this sweep crawl
      // the entire lastModified-sorted catalog once (its own full pass,
      // redundant with the backlog walk already doing that in a different
      // order) before it could ever settle into its normal cheap mode.
      lastModifiedOutcome = "seeded";
      pendingWrites.push(() => {
        setLastModifiedResumeCursor(null);
        setLastModifiedResumeNewest(null);
        if (newestModifiedMs != null) {
          setLastModifiedBookmark(newestModifiedMs);
        }
      });
    } else if (lastModifiedComplete) {
      // Caught up -- clear burst-resume state and advance the bookmark.
      // Same "only advance on a completed sweep" rule as the recent
      // bookmark above -- an error- or limit-truncated sweep must not jump
      // the bookmark past repos it never actually returned.
      lastModifiedOutcome = "complete";
      pendingWrites.push(() => {
        setLastModifiedResumeCursor(null);
        setLastModifiedResumeNewest(null);
        if (newestModifiedMs != null && newestModifiedMs > lastModifiedBookmarkMs) {
          setLastModifiedBookmark(newestModifiedMs);
        }
      });
    } else {
      // Still mid-burst: persist where this call stopped so the next tick
      // resumes forward instead of restarting at the top.
      lastModifiedOutcome = "resuming";
      pendingWrites.push(() => {
        setLastModifiedResumeCursor(nextResumeCursor);
        if (newestModifiedMs != null) setLastModifiedResumeNewest(newestModifiedMs);
      });
    }
    if (changedIds.length > 0 || lastModifiedOutcome === "seeded") {
      const suffix =
        lastModifiedOutcome === "seeded"
          ? " (first run -- bookmark seeded, not walking full history)"
          : lastModifiedOutcome === "resuming"
            ? " (mid-burst, resuming next tick)"
            : "";
      log.info(
        `[hf-index] lastModified sweep: ${changedIds.length} repos changed${suffix} (bookmark ${lastModifiedBookmarkMs ? new Date(lastModifiedBookmarkMs).toISOString() : "none"} → ${newestModifiedMs ? new Date(newestModifiedMs).toISOString() : "none"})`
      );
    }

    const staleRepos =
      getStaleRefreshMode() === "background" ? findStaleRepos(now - HF_INDEX_REFRESH_INTERVAL_MS, maxStale) : [];
    for (const repoId of staleRepos) toScan.add(repoId);

    // No fixed inter-repo delay here: acquireRateLimitSlot() (invoked by
    // every hfFetch() call inside scanHfRepo) already throttles precisely
    // against HF's real published quota via the RateLimit/RateLimit-Policy
    // headers. A flat sleep on top of that just wastes wall-clock time --
    // with hundreds of repos queued per tick it could push a tick well past
    // HF_INDEX_TICK_INTERVAL_MS. That used to mean the next scheduled tick
    // was silently skipped entirely (see startHfIndexService, which now
    // self-reschedules from actual completion time instead of a fixed
    // setInterval clock specifically to avoid that).
    for (const repoId of toScan) {
      // Tagged "index-scan" regardless of which of the sweeps above
      // originally surfaced this repoId -- toScan already merged and deduped
      // them, so by this point there's no cheap way to attribute a given
      // repo back to exactly one source (and a repo found by more than one
      // sweep in the same tick couldn't be attributed to just one anyway).
      // "index-scan" vs "on-demand-verify" (verifyRepoInBackground) is the
      // operationally useful distinction: background bulk indexing vs a real
      // worker's hash-lookup needing a specific repo re-checked right now.
      try {
        const result = await scanHfRepo(repoId, HF_INDEX_TIMEOUT_MS, "index-scan");
        indexedTotal += result.indexed;
      } catch (err) {
        // scanHfRepo already swallows HF-fetch errors internally and only
        // throws from its own DB writes (e.g. a transient SQLITE_BUSY) --
        // skip just this repo rather than aborting the rest of toScan, and
        // critically don't let it skip the pendingWrites flush below (an
        // uncaught throw here would leave this repo's cursor/bookmark
        // already-computed advance stuck in memory, silently discarded,
        // instead of retried next tick).
        const msg = err instanceof Error ? err.message : String(err);
        log.warn(`[hf-index] scanHfRepo threw for ${repoId}: ${msg} -- skipping, will retry if rediscovered`);
      }
    }

    // Only now -- after every repo discovered this tick has actually been
    // scanned (or explicitly skipped above) -- persist the cursor/bookmark
    // advances computed earlier. Writing them eagerly at discovery time (the
    // original design) let a mid-tick process crash or DB error silently and
    // permanently strand whatever was still in toScan: the marker would
    // already point past that batch, so no future tick would ever revisit
    // it. Deferring the writes means a crash here just leaves the markers
    // exactly where they were -- the next tick re-discovers (and
    // idempotently re-scans, via upsertHfGgufEntry's ON CONFLICT) the same
    // batch instead of losing it. Diagnosed 2026-09-02: this ordering was the
    // dominant cause of hf_gguf_index undercounting HF's real catalog by
    // ~2% (thousands of repos that were discovered but never actually
    // scanned before a restart).
    for (const write of pendingWrites) write();

    lastTickAt = now;
  } finally {
    isRunning = false;
  }

  return { indexed: indexedTotal, repos: toScan.size };
}

// Start the background refresh service. Runs a tick immediately
// (non-blocking), then self-reschedules the next tick HF_INDEX_TICK_INTERVAL_MS
// after each one *completes* (not on a fixed setInterval clock -- see below).
export function startHfIndexService(): void {
  if (serviceStarted) return; // already started -- guards against a second
  // concurrent scheduling chain; set synchronously so a second call made
  // before the first tick even finishes is still caught (unlike checking
  // refreshTimer, which isn't assigned until a tick completes below).
  serviceStarted = true;

  // Logged at info level (not gated behind LOG_LEVEL=debug) so a restart
  // makes it immediately visible whether HF_TOKEN (or its accepted aliases,
  // see hf-rate-limit.ts's getHfToken) was actually picked up by this
  // process's env -- the common failure mode is editing orchestrator.env /
  // .env without restarting the service, or editing the wrong file for how
  // this process was launched (see .env.example / orchestrator.env.example).
  const staleRefreshMode = getStaleRefreshMode();
  const staleDesc =
    staleRefreshMode === "background"
      ? `stale cap ${getMaxReposPerTick()}`
      : `stale refresh on-demand (HF_INDEX_STALENESS_REFRESH_MODE=on-demand -- background sweep disabled)`;
  if (isHfTokenConfigured()) {
    log.info(
      `[hf-index] HF_TOKEN loaded -- using authenticated quotas (backlog batch ${getBacklogBatchSize()}, ${staleDesc})`
    );
  } else {
    log.info(
      `[hf-index] HF_TOKEN not loaded -- using anonymous quotas (backlog batch ${getBacklogBatchSize()}, ${staleDesc})`
    );
  }

  // Previously a plain setInterval(runTick, HF_INDEX_TICK_INTERVAL_MS): once
  // a tick queued more repos than fit in one interval's worth of real HF
  // rate-limit budget (routine during the initial backlog-crawl period, now
  // more so with the lastModified sweep also queuing work every tick) and
  // ran long, the *next* scheduled setInterval firing hit runIndexTick's
  // isRunning guard and was silently thrown away -- a wasted invocation that
  // did nothing, working against this module's own stated goal of keeping
  // the rate-limit window continuously fed (see HF_INDEX_TICK_INTERVAL_MS's
  // comment). Self-rescheduling from each tick's actual completion time
  // instead means a long tick is simply followed immediately by the next
  // one -- still bounded by the real rate limiter, but no scheduled slot is
  // ever thrown away. A tick that finishes early still waits out the rest
  // of the interval, so steady-state cadence is unchanged.
  const scheduleNext = (delayMs: number) => {
    if (!serviceStarted) return; // stopHfIndexService() ran while we were mid-tick
    refreshTimer = setTimeout(runTick, delayMs);
    refreshTimer.unref();
  };

  const runTick = () => {
    const startedAt = Date.now();
    runIndexTick()
      .then((result) => {
        // Taken every tick so each summary covers its own tick only, not
        // every quiet tick since the last one that scanned something.
        const requests = takeAdmittedSummary();
        if (result.repos > 0) {
          log.info(
            `[hf-index] tick complete: ${result.indexed} files indexed from ${result.repos} repos; HF requests: ${requests}`
          );
        }
      })
      .catch((err) => {
        log.error(`[hf-index] tick failed (HF requests: ${takeAdmittedSummary()}):`, err);
      })
      .finally(() => {
        scheduleNext(Math.max(0, HF_INDEX_TICK_INTERVAL_MS - (Date.now() - startedAt)));
      });
  };

  runTick(); // fire immediately, don't block startup; self-reschedules from here
}

// Stop the background refresh service (called on app shutdown).
export function stopHfIndexService(): void {
  serviceStarted = false;
  if (refreshTimer) {
    clearTimeout(refreshTimer);
    refreshTimer = null;
  }
}
