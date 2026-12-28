// From a file's SHA-256 to the Hugging Face repo it most likely came from.

import { getDb } from "../db/migrate.js";
import type { HfGgufIndexEntry } from "../../../../shared/types.js";
import { resolveDuplicateFactInBackground } from "./background.js";
import { getRepoDuplicateFacts, type RepoDuplicateFactRow } from "./duplicateFacts.js";

interface HfIndexRow {
  sha256: string;
  repo_id: string;
  filename: string;
  revision: string;
  file_size: number;
  last_seen: number;
  deleted_at: number | null;
  replaced_by_sha256: string | null;
  renamed_to: string | null;
}

// Look up one or more SHA-256 hashes in the index. Returns at most one entry
// per hash that was found; missing hashes are simply absent from the result.
// Deliberately NOT filtered by deleted_at -- a soft-deleted row must still be
// returned (when it's the best available match) so the caller (routes/
// models.ts) can tell "matched, but since removed from HF" apart from "never
// matched at all", and surface that to the client instead of the match
// silently vanishing.
function fetchHfIndexRowsByHash(hashes: string[]): HfIndexRow[] {
  if (hashes.length === 0) return [];
  const placeholders = hashes.map(() => "?").join(",");
  return getDb()
    .prepare(
      `SELECT sha256, repo_id, filename, revision, file_size, last_seen, deleted_at, replaced_by_sha256, renamed_to
               FROM hf_gguf_index
               WHERE sha256 IN (${placeholders})`
    )
    .all(...hashes) as HfIndexRow[];
}

// Pure, synchronous, side-effect-free: reads whatever duplicate facts are
// ALREADY cached (a plain indexed SELECT, no network) and answers with
// today's best-available guess. Deliberately does not itself trigger
// resolution of a missing fact -- see
// triggerDuplicateFactResolutionForCollisions below for why that's a
// separate, route-only opt-in rather than baked in here.
export function lookupHfGgufHashes(hashes: string[]): HfGgufIndexEntry[] {
  const rows = fetchHfIndexRowsByHash(hashes);
  const collisionRepoIds = repoIdsWithLiveHashCollision(rows);
  const facts = getRepoDuplicateFacts(collisionRepoIds);
  return dedupeBestPerHash(rows, facts).map(mapHfIndexRow);
}

// Fires resolveDuplicateFactInBackground for any repo genuinely competing
// for one of `hashes` whose fact isn't cached yet. Called by
// POST /api/models/hash-lookup (routes/models.ts) right alongside that
// route's existing verifyRepoInBackground loop -- NOT from inside
// lookupHfGgufHashes itself, on purpose: that function is called directly by
// every test in hf-index.test.ts (and conceivably other server-internal code)
// with no network available and no wish to trigger a real outbound HF
// request as a side effect of a plain DB read. Keeping the two concerns
// separate mirrors verifyRepoInBackground's own placement -- it too lives
// only in the route, never inside lookupHfGgufHashes.
export function triggerDuplicateFactResolutionForCollisions(hashes: string[]): void {
  const rows = fetchHfIndexRowsByHash(hashes);
  const collisionRepoIds = repoIdsWithLiveHashCollision(rows);
  if (collisionRepoIds.length === 0) return;
  const facts = getRepoDuplicateFacts(collisionRepoIds);
  for (const repoId of collisionRepoIds) {
    if (!facts.has(repoId)) resolveDuplicateFactInBackground(repoId);
  }
}

// repo_ids that share a sha256 with at least one other *live* repo_id --
// exactly (and only) the set isBetterMatch might need a duplicate fact for.
// A hash with a single live row (plus any number of soft-deleted ones) never
// reaches the duplicate-fact tiebreak at all (isBetterMatch's live-beats-dead
// rule resolves it first), so those repos are deliberately excluded here --
// no point spending an HF round-trip resolving a fact nothing will consult.
function repoIdsWithLiveHashCollision(rows: HfIndexRow[]): string[] {
  const reposBySha = new Map<string, Set<string>>();
  for (const row of rows) {
    if (row.deleted_at != null) continue;
    let set = reposBySha.get(row.sha256);
    if (!set) {
      set = new Set();
      reposBySha.set(row.sha256, set);
    }
    set.add(row.repo_id);
  }
  const ids = new Set<string>();
  for (const set of reposBySha.values()) {
    if (set.size > 1) for (const id of set) ids.add(id);
  }
  return [...ids];
}

// Content-addressed matching means the same sha256 can legitimately have
// multiple rows -- e.g. two different repos hosting byte-identical GGUF
// files (a genuine mirror, or a spam/reupload account that copied a popular
// quant under its own name, or an HF-native "Duplicate this repository").
// Without this, lookupHfGgufHashes returned every row for a hash and callers
// (app/worker/src/model-scanner.ts's lookupHashes) picked whichever one happened
// to come back last from this unordered SQL scan -- a coin flip that could
// just as easily land on a since-deleted spam mirror as the real, still-live
// source (live-confirmed 2026-09-05: a "pleasen/model" mirror repo, already
// 404 on HF, was winning over the real "unsloth/..." repo for an identical
// file), or, after that fix, on a same-hash fork/mirror that was simply
// scanned more recently than the real source (live-confirmed 2026-09-27:
// "mingxianderen/Qwen3.8-27B-GGUF", an HF-native duplicate of
// "unsloth/Qwen3.8-27B-GGUF", was winning purely because it had a newer
// last_seen).
function dedupeBestPerHash(rows: HfIndexRow[], facts: Map<string, RepoDuplicateFactRow>): HfIndexRow[] {
  const bestBySha = new Map<string, HfIndexRow>();
  const live = new Set(rows.filter((r) => r.deleted_at == null).map((r) => `${r.sha256} ${r.repo_id}`));
  for (const row of rows) {
    // An old name steps aside while the new one holds the same file.
    if (row.renamed_to && live.has(`${row.sha256} ${row.renamed_to}`)) continue;
    const current = bestBySha.get(row.sha256);
    if (!current || isBetterMatch(row, current, facts)) {
      bestBySha.set(row.sha256, row);
    }
  }
  return [...bestBySha.values()];
}

// Picks, per sha256, in order:
//   1) a live (deleted_at IS NULL) row over a soft-deleted one -- unless
//      every row for that hash is deleted, in which case a deleted match is
//      still strictly better than none (see lookupHfGgufHashes' doc comment
//      on why deleted rows must still surface).
//   2) ground truth: if either row is known (via a cached
//      hf_repo_duplicate_fact) to be an HF-native duplicate of the other,
//      the non-duplicate wins outright, full stop -- this is a fact, not a
//      heuristic. Direct/pairwise only, not transitively resolved through a
//      chain: if C was duplicated from B which was duplicated from A (a
//      duplicate of a duplicate), comparing C against A finds no direct link
//      either way and falls through to (3)/(4) for that pair -- acceptable
//      since a chained duplicate is rare and (3) (createdAt) still almost
//      always orders it correctly (C exists after A), just without the
//      certainty (2) would otherwise give.
//   3) heuristic fallback, for the common case where neither side has (or
//      needs) a duplicate marker -- e.g. an independent manual re-upload HF
//      itself has no record linking to the original: whichever repo was
//      *created* first. A fork or re-upload is created after the original
//      it copies, so this is a far better guess than (4) below, though still
//      only a guess -- there's no ground truth for this case.
//   4) newer last_seen wins -- the ORIGINAL (buggy) rule, now demoted to a
//      last resort for when neither side's createdAt is known either
//      (nothing has triggered a fact resolution for this pair yet).
//   5) repo_id ascending -- final deterministic tiebreak.
function isBetterMatch(candidate: HfIndexRow, current: HfIndexRow, facts: Map<string, RepoDuplicateFactRow>): boolean {
  const candidateLive = candidate.deleted_at == null;
  const currentLive = current.deleted_at == null;
  if (candidateLive !== currentLive) return candidateLive;

  const candidateFact = facts.get(candidate.repo_id);
  const currentFact = facts.get(current.repo_id);
  if (candidateFact?.duplicated_from === current.repo_id) return false;
  if (currentFact?.duplicated_from === candidate.repo_id) return true;

  const candidateCreated = candidateFact?.created_at ?? null;
  const currentCreated = currentFact?.created_at ?? null;
  if (candidateCreated != null && currentCreated != null && candidateCreated !== currentCreated) {
    return candidateCreated < currentCreated;
  }

  if (candidate.last_seen !== current.last_seen) return candidate.last_seen > current.last_seen;
  return candidate.repo_id < current.repo_id;
}

function mapHfIndexRow(r: HfIndexRow): HfGgufIndexEntry {
  return {
    sha256: r.sha256,
    repo_id: r.repo_id,
    filename: r.filename,
    revision: r.revision,
    file_size: r.file_size,
    last_seen: r.last_seen,
    deleted_at: r.deleted_at,
    replaced_by_sha256: r.replaced_by_sha256,
  };
}
