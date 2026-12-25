// One-off checks of a single repo, started by a lookup and never waited for.

import { getDb } from "../db/migrate.js";
import { resolveHfRepoDuplicateFact } from "../hf.js";
import { log } from "../log.js";
import { HF_INDEX_TIMEOUT_MS } from "./config.js";
import { upsertRepoDuplicateFact } from "./duplicateFacts.js";
import { scanHfRepo } from "./scanRepo.js";

// In-flight guard for verifyRepoInBackground -- a burst of hash-lookup hits
// against the same stale repo (many workers, or one worker's whole model dir)
// would otherwise trigger duplicate concurrent HF calls for it.
const verifyingRepos = new Set<string>();
// Across every repo: each of these spends the instance-wide HF budget, and one
// hash lookup can name 500 stale files. A repo skipped here is simply
// re-checked by a later lookup (audit 2026-10-11 N12).
const MAX_BACKGROUND_SCANS = 8;

// Fire-and-forget verification of a single repo, triggered by
// POST /api/models/hash-lookup for a matched-but-stale row (see
// routes/models.ts) instead of a background reconciliation crawl. Never
// throws or blocks the caller -- the HTTP response has already been sent by
// the time this settles; any change (soft-delete, updated files) lands in the
// DB for the *next* lookup to see.
export function verifyRepoInBackground(repoId: string): void {
  if (verifyingRepos.has(repoId) || verifyingRepos.size >= MAX_BACKGROUND_SCANS) return;
  verifyingRepos.add(repoId);
  scanHfRepo(repoId, HF_INDEX_TIMEOUT_MS, "on-demand-verify")
    .catch((err) => {
      log.warn(`[hf-index] on-demand verify failed for ${repoId}: ${err instanceof Error ? err.message : String(err)}`);
    })
    .finally(() => {
      verifyingRepos.delete(repoId);
    });
}

// In-flight guard for resolveDuplicateFactInBackground -- same reasoning as
// verifyingRepos above (a burst of hash-lookup hits against the same
// colliding hash would otherwise trigger duplicate concurrent HF calls).
const resolvingDuplicateFacts = new Set<string>();

// Fire-and-forget resolution of a single repo's duplicate fact, triggered by
// lookupHfGgufHashes for a repo genuinely competing with another live repo
// for the same hash and not yet in hf_repo_duplicate_fact. Never throws or
// blocks the caller -- the current lookup has already answered with
// whatever isBetterMatch could determine without this; the resolved fact
// lands in the DB for the *next* lookup to see (and, per repo.registerModel/
// queue.ts's registerHashVerifiedModelFiles self-heal, corrects any
// mislabeled models.hf_repo within one worker heartbeat after that).
//
// Reuses whatever revision this repo is already indexed under (a non-"main"
// default branch -- see scanHfRepo) rather than assuming "main", since the
// commits endpoint 404s on a revision that isn't real.
export function resolveDuplicateFactInBackground(repoId: string): void {
  if (resolvingDuplicateFacts.has(repoId) || resolvingDuplicateFacts.size >= MAX_BACKGROUND_SCANS) return;
  resolvingDuplicateFacts.add(repoId);
  (async () => {
    const row = getDb()
      .prepare(`SELECT revision FROM hf_gguf_index WHERE repo_id = ? AND revision IS NOT NULL LIMIT 1`)
      .get(repoId) as { revision: string } | undefined;
    const revision = row?.revision || "main";
    const fact = await resolveHfRepoDuplicateFact(repoId, revision, HF_INDEX_TIMEOUT_MS, "duplicate-fact-resolve");
    // Both sub-fetches fail soft to null on ANY error (network, timeout,
    // non-2xx -- see resolveHfRepoDuplicateFact's doc comment), so
    // duplicated_from === null && created_at === null is overwhelmingly a
    // failed round trip, not a genuine "checked, found nothing": every real
    // repo has a creation date, so a null created_at essentially always means
    // that fetch didn't succeed. Since this table has no re-check/expiry
    // policy (immutable-once-known, per schema.sql), caching a failure here
    // would freeze the repo as "resolved" forever on one bad network blip --
    // skip the write so the next collision-triggering lookup retries it
    // instead (same lazy-retry posture as verifyRepoInBackground above, just
    // via "no row yet" instead of an explicit staleness window).
    if (fact.duplicated_from == null && fact.created_at == null) return;
    upsertRepoDuplicateFact({
      repo_id: repoId,
      duplicated_from: fact.duplicated_from,
      created_at: fact.created_at ? Date.parse(fact.created_at) || null : null,
      checked_at: Date.now(),
    });
  })()
    .catch((err) => {
      log.warn(`[hf-index] duplicate-fact resolve failed for ${repoId}: ${err instanceof Error ? err.message : String(err)}`);
    })
    .finally(() => {
      resolvingDuplicateFacts.delete(repoId);
    });
}
