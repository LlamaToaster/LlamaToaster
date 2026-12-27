// Hugging Face GGUF Index Service
//
// Background service that periodically scans Hugging Face repositories and
// builds a database of available GGUF files. One row per (sha256, repo_id,
// filename) combination in the hf_gguf_index table -- the composite primary
// key (schema.sql) keeps mirrored content across repos distinct; revision is
// stored per row but isn't part of the key.
//
// Each tick does up to four things:
//   1) Backlog walk (one-time), sorted by createdAt (immutable -- unlike
//      lastModified/downloads, a repo's position in a createdAt-sorted
//      listing never shifts after upload, so HF's cursor-based pagination
//      can't skip/duplicate items mid-walk): newest-created -> oldest,
//      covering the whole existing catalog. Runs every tick until it wraps
//      once, then never again (hf_index_backlog_complete flips permanently).
//      Newest-first because recency matters more than lifetime popularity
//      for this tool -- a hot model released yesterday has ~0 downloads and
//      would sit at the bottom of a downloads-sorted crawl for weeks
//      otherwise.
//   2) Recent top-up (perpetual), also createdAt-sorted: stop as soon as we
//      reach the bookmark (max createdAt already covered). Seeded from the
//      backlog walk's very first page (not just at wrap), so this starts
//      covering new uploads from tick 1 instead of waiting for the
//      multi-week backlog walk to finish. Catches brand-new repos; see (3)
//      for content changes to repos already in the index. When more repos are
//      new than one tick's batch covers, a resume cursor carries the sweep
//      down to the bookmark over the following ticks.
//   3) Last-modified sweep (perpetual): sorted by lastModified descending,
//      stop as soon as we reach a bookmark (max lastModified already
//      covered this way). Unlike createdAt, lastModified is NOT immutable --
//      any touch (new file, retag, README edit) bumps a repo back to the top
//      of this sort. In the normal case (steady stream of changes, nothing
//      backed up) this reaches the bookmark within the first page, same as
//      restarting from the top every tick. Only when a burst pushes more
//      changed repos above the bookmark than one tick's batch can cover
//      does it fall back to resuming a short-lived cursor across ticks
//      (hf_index_lastmodified_sweep_resume_cursor) instead of re-covering
//      the same top slice forever -- safe across a ~1-minute gap in a way a
//      stored cursor spanning the multi-day backlog walk in (1) would not
//      be (see scanLastModifiedRepos's doc comment). On a fresh database
//      with no bookmark yet, it seeds one immediately from whatever it sees
//      on tick 1 instead of trying to walk the entire catalog to "complete"
//      -- (1) already owns discovering every existing repo; this sweep only
//      needs to track changes from here forward. This is what lets content
//      changes on repos already in the index get picked up cheaply (a
//      handful of search requests) instead of relying on (4) blindly
//      re-fetching every repo's full file tree on a timer.
//   4) Staleness refresh (mode-gated -- see getStaleRefreshMode): repos whose
//      last_seen is older than HF_INDEX_REFRESH_INTERVAL_MS get re-checked
//      (excludes rows already soft-deleted -- see below, no point
//      background-polling a confirmed-gone repo). With (3) now covering
//      content changes, this is mostly a backstop for the one case neither
//      (3) nor on-demand verification (see below) can see: a repo that's
//      indexed, gets deleted, and that no worker currently references and HF
//      never resurfaces as "modified". Unlike (1)-(3), which page through
//      HF's search API (one request covers up to 50 repos), this sweep costs
//      one full tree-fetch API call PER repo -- by far the most expensive of
//      the four per repo scanned. Disabled by default (on-demand mode) and
//      relies solely on routes/models.ts's hash-lookup already re-verifying
//      a matched-but-stale row the moment a worker actually reports that
//      file's hash (see verifyRepoInBackground) -- i.e. only repos someone's
//      local model directory currently references get re-checked, and only
//      when that happens. Tradeoff: a repo nobody's hash-lookup ever touches
//      again keeps its last known last_seen (and deleted_at) forever.
//      HF_INDEX_STALENESS_REFRESH_MODE=background opts back into the blind
//      timer-based sweep.
//
// Deletion is handled lazily, not by a background reconciliation crawl: rows
// are soft-deleted (deleted_at set, never hard-removed) by scanHfRepo when it
// directly observes a repo/file is gone, and separately, POST
// /api/models/hash-lookup triggers a one-off verifyRepoInBackground() for any
// matched-but-stale row -- verification is driven by actual demand (a worker
// depending on that row) instead of continuously re-walking ~200k repos hoping
// to notice the rare deletion. Tradeoff: a repo nobody looks up can stay
// wrongly-live in the index indefinitely, and a soft-deleted repo that gets
// republished on HF isn't automatically rediscovered (accepted for v1 --
// the backlog walk already passed it once and won't revisit).
//
// The index is used by POST /api/models/hash-lookup: workers send SHA-256
// hashes of local files, and the server returns the matching HF metadata
// (repo_id, filename, revision, deleted_at) so the client can display "this is
// bartowski/gemma-3-27b-it-GGUF/gemma-3-27b-it-Q4_K_M.gguf" (or a "removed
// from Hugging Face" note once deleted_at is set).
//
// Rate limits -- see https://huggingface.co/docs/hub/rate-limits :
//   HF enforces per-bucket 5-minute FIXED windows (RateLimit / RateLimit-Policy
//   headers with r=remaining, t=secondsUntilReset, q=quota, w=300). This module
//   tracks usage via app/server/src/hf-rate-limit.ts's sliding-window limiter and
//   honors 429's t= via parse429WaitSeconds, so callers never blind-sleep 30s.
//   Set HF_TOKEN (or HF_API_KEY / HUGGING_FACE_HUB_TOKEN) for higher quotas:
//     Anonymous: API 500,  Resolvers 3000 /5min
//     Free user: API 1000, Resolvers 5000
//     PRO:       API 2500, Resolvers 12000  (+Team/Enterprise higher)
//   When a token is configured this service automatically scales its per-tick
//   backlog batch size and uses hfFetch()'s limiter to stay within the current
//   5-minute window. See getBacklogBatchSize/getRecentBatchSize/
//   getLastModifiedBatchSize/getMaxReposPerTick.
//
// The code lives by topic in ./hf-index/; everything else imports it from here.

export {
  HF_INDEX_REFRESH_INTERVAL_MS,
  HF_INDEX_TIMEOUT_MS,
  HF_INDEX_MAX_REPOS_PER_TICK,
  HF_INDEX_BACKLOG_BATCH_SIZE,
  HF_INDEX_RECENT_BATCH_SIZE,
  HF_INDEX_LASTMODIFIED_BATCH_SIZE,
  getMaxReposPerTick,
  getBacklogBatchSize,
  getRecentBatchSize,
  getLastModifiedBatchSize,
  getStaleRefreshMode,
  HF_INDEX_TICK_INTERVAL_MS,
} from "./hf-index/config.js";
export { isBacklogComplete } from "./hf-index/markers.js";
export {
  upsertHfGgufEntry,
  markSupersededEntries,
  countHfGgufEntries,
  findStaleRepos,
  markRepoDeleted,
  pruneRepoEntries,
  touchRepoEntries,
} from "./hf-index/entries.js";
export { upsertRepoDuplicateFact } from "./hf-index/duplicateFacts.js";
export { lookupHfGgufHashes, triggerDuplicateFactResolutionForCollisions } from "./hf-index/lookup.js";
export { verifyRepoInBackground, resolveDuplicateFactInBackground } from "./hf-index/background.js";
export { type ScanOutcome, type ScanResult, scanHfRepo } from "./hf-index/scanRepo.js";
export { scanNewRepos, scanRecentRepos, scanLastModifiedRepos } from "./hf-index/sweeps.js";
export { getHfIndexStatus, runIndexTick, startHfIndexService, stopHfIndexService } from "./hf-index/service.js";
