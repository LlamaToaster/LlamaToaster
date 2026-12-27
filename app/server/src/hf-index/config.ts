// Settings of the Hugging Face index: intervals, batch sizes and the staleness mode.

import { isHfTokenConfigured } from "../hf-rate-limit.js";

export const HF_INDEX_REFRESH_INTERVAL_MS = 24 * 60 * 60 * 1000; // 24 hours
export const HF_INDEX_TIMEOUT_MS = 30_000; // per-repo timeout

// Per-tick caps -- kept as exported constants for tests that import them,
// but the live tick reads getMaxReposPerTick()/getBacklogBatchSize()/
// getRecentBatchSize() so HF_TOKEN + 5-min window state can scale throughput
// without code changes.
export const HF_INDEX_MAX_REPOS_PER_TICK = 125; // anon fallback; token → 250
export const HF_INDEX_BACKLOG_BATCH_SIZE = 250; // anon fallback; token → 500
export const HF_INDEX_RECENT_BATCH_SIZE = 50; // fixed -- real upload volume/5min is tiny
// Higher default than HF_INDEX_RECENT_BATCH_SIZE: any touch to any
// gguf-tagged repo (new quant, retag, README edit) bumps lastModified, so
// this sweep's real per-tick volume is expected to run well above pure
// new-repo creation. Env-overridable like the others if that assumption is
// wrong for the real catalog's activity level.
export const HF_INDEX_LASTMODIFIED_BATCH_SIZE = 100;

export function getMaxReposPerTick(): number {
  const env = process.env.HF_INDEX_MAX_REPOS_PER_TICK?.trim();
  if (env) {
    const n = Number(env);
    if (Number.isFinite(n) && n > 0) return Math.floor(n);
  }
  return isHfTokenConfigured() ? 250 : 125;
}

export function getBacklogBatchSize(): number {
  const env = process.env.HF_INDEX_BACKLOG_BATCH_SIZE?.trim();
  if (env) {
    const n = Number(env);
    if (Number.isFinite(n) && n > 0) return Math.floor(n);
  }
  return isHfTokenConfigured() ? 500 : 250;
}

export function getRecentBatchSize(): number {
  const env = process.env.HF_INDEX_RECENT_BATCH_SIZE?.trim();
  if (env) {
    const n = Number(env);
    if (Number.isFinite(n) && n > 0) return Math.floor(n);
  }
  return HF_INDEX_RECENT_BATCH_SIZE;
}

export function getLastModifiedBatchSize(): number {
  const env = process.env.HF_INDEX_LASTMODIFIED_BATCH_SIZE?.trim();
  if (env) {
    const n = Number(env);
    if (Number.isFinite(n) && n > 0) return Math.floor(n);
  }
  return HF_INDEX_LASTMODIFIED_BATCH_SIZE;
}

// "on-demand" (default): the background sweep (service.ts) is skipped entirely.
// Staleness is left to routes/models.ts's hash-lookup route, which already
// calls verifyRepoInBackground on a matched-but-stale row the moment a
// worker reports that file's hash -- i.e. a repo only gets re-checked when
// its model is actually in use somewhere, not on a blind timer.
// "background": runIndexTick's staleness sweep queries findStaleRepos()
// every tick and re-scans whatever it returns -- every indexed repo gets a
// full tree-fetch API call roughly once per HF_INDEX_REFRESH_INTERVAL_MS
// regardless of whether anyone still cares about it. This is the most
// expensive of the index's sweeps (one full API call per stale repo) and
// the usual cause of "api window full" / "429 backoff" log lines during
// steady-state use -- opt in only if you need the extra safety net. See
// hf-index.ts's doc comment, point (4) for the full tradeoff.
export function getStaleRefreshMode(): "background" | "on-demand" {
  const env = process.env.HF_INDEX_STALENESS_REFRESH_MODE?.trim().toLowerCase();
  return env === "background" ? "background" : "on-demand";
}

// How often a tick runs. HF's rate limit is a true sliding window tracked in
// hf-rate-limit.ts's module state (persists across ticks, not reset by tick
// boundaries), so a 5-minute cadence just leaves the window's throughput
// idle between ticks once a tick finishes early (which it now does --
// runIndexTick's per-repo loop no longer has an artificial delay, only the
// real rate-limit throttling). Default 1 minute (the floor this env also
// enforces) to keep feeding that window instead of bursting-then-idling.
// Overridable via HF_INDEX_TICK_INTERVAL_MS env (raw ms).
export const HF_INDEX_TICK_INTERVAL_MS = (() => {
  const env = process.env.HF_INDEX_TICK_INTERVAL_MS?.trim();
  if (env) {
    const n = Number(env);
    if (Number.isFinite(n) && n >= 60_000) return n;
  }
  return 60 * 1000; // 1 minute (floor) -- see comment above
})();
