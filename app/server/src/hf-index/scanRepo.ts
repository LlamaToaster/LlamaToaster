// Reads one repo's file tree and brings its index rows up to date.

import { getHfRepoDefaultRevision, type HfFileEntry, listHfGgufFiles } from "../hf.js";
import { log } from "../log.js";
import {
  markRepoDeleted,
  markRepoRenamed,
  markSupersededEntries,
  pruneRepoEntries,
  touchRepoEntries,
  upsertHfGgufEntry,
} from "./entries.js";

// How a scan ended -- "indexed 0" alone can't tell a repo with nothing to index
// from one that failed to scan, which the backfill script's report needs to.
export type ScanOutcome =
  | "indexed" // at least one file written
  | "no_gguf" // tree read, no .gguf file in it
  | "no_sha256" // has .gguf files, none with an LFS sha256
  | "gone" // tree and model info both 404/401: deleted, private or gated
  | "tree_not_found" // the repo exists but its tree answered not-found
  | "rate_limited"
  | "failed"; // timeout, 5xx, any other error

export interface ScanResult {
  indexed: number;
  removed: number;
  outcome: ScanOutcome;
  detail?: string; // the HTTP status or error behind a not-successful outcome
  movedTo?: string; // HF redirected the request to this name
}

// Scan a single repo: fetch its GGUF file tree (each entry already carries
// its SHA-256 -- the LFS oid -- from HF's recursive tree response) and
// upsert into the index. Returns the number of files indexed and rows
// soft-deleted.
// Only soft-deletes on a *confirmed* not-found of the repo itself (model-info
// endpoint agrees) or an empty tree; a tree/main not-found where the repo
// still exists but its default branch isn't named "main" (e.g. "master")
// gets resolved to the real default revision and indexed instead of deleted.
// Transient errors (timeout, 5xx, unresolved not-found) leave existing rows
// intact and just skip this call so the next refresh can retry.
//
// "Not found" means HTTP 404 OR 401: live-verified against real HF traffic
// (2026-08-28, unauthenticated) that both the tree and model-info endpoints
// return 401 "Invalid username or password" -- never 404 -- for a repo id
// that plain doesn't exist, for both a made-up namespace and a made-up repo
// under a real namespace. Treating only 404 as "gone" (the original
// assumption here) meant a deleted repo could never actually be detected
// without an HF_TOKEN: every check would fall through to the generic
// "transient failure" branch and leave the row live forever. This can't
// distinguish "genuinely deleted" from "made private/gated since indexing"
// (same 401 either way, anonymously) -- accepted, since either way an
// anonymous worker can no longer fetch the file from that repo, which is the
// thing hash-lookup actually promises callers.
export async function scanHfRepo(repoId: string, timeoutMs: number, reason: string): Promise<ScanResult> {
  let files: HfFileEntry[];
  let revision = "main";
  let movedTo: string | null = null;
  const onMoved = (id: string) => {
    movedTo = id;
  };
  try {
    files = await listHfGgufFiles(repoId, timeoutMs, reason, "main", onMoved);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    const isNotFound = /\b(404|401)\b/.test(msg);
    const isRateLimited = /429/.test(msg);
    if (isNotFound) {
      // tree/main not-found: either the repo is gone (or inaccessible) or its
      // default branch isn't "main". Resolve the repo's real default
      // revision before deleting anything -- a GGUF repo on a non-main
      // default branch is valid and must be indexed, not removed.
      try {
        const { revision: defaultRev, status } = await getHfRepoDefaultRevision(repoId, timeoutMs, reason);
        if (status === 404 || status === 401) {
          // Repo genuinely gone (or no longer accessible) -- soft-delete its rows.
          const removed = markRepoDeleted(repoId, Date.now());
          return { indexed: 0, removed, outcome: "gone", detail: `model info ${status}` };
        }
        if (defaultRev && defaultRev !== "main") {
          // Default branch isn't main -- retry the tree fetch on it.
          files = await listHfGgufFiles(repoId, timeoutMs, reason, defaultRev, onMoved);
          revision = defaultRev;
        } else {
          // Repo exists and defaults to main, yet tree/main was not-found --
          // a transient oddity; leave rows intact for the next tick.
          log.warn(`[hf-index] scanHfRepo not-found on tree/main but repo ${repoId} exists - leaving rows`);
          return status === 200
            ? { indexed: 0, removed: 0, outcome: "tree_not_found", detail: msg }
            : { indexed: 0, removed: 0, outcome: "failed", detail: `model info ${status}` };
        }
      } catch (err2) {
        // The default-revision probe itself failed (transient/network) -- we
        // can't confirm the repo is gone, so leave rows intact.
        const msg2 = err2 instanceof Error ? err2.message : String(err2);
        log.warn(
          `[hf-index] scanHfRepo not-found + default-revision probe failed for ${repoId}: ${msg2} - leaving rows`
        );
        return { indexed: 0, removed: 0, outcome: "failed", detail: msg2 };
      }
    } else if (isRateLimited) {
      // 429 is already retried once inside hfFetch via the RateLimit t= header;
      // this catch is the second 429 (or a non-header case) -- honor precise t
      // (now embedded in the error message by hf.ts's listHfGgufFiles).
      const tMatch = msg.match(/t\s*=\s*(\d+)/i);
      const waitSec = tMatch ? Number(tMatch[1]) : 30;
      const waitMs = Number.isFinite(waitSec) && waitSec > 0 && waitSec <= 300 ? waitSec * 1000 : 30000;
      log.warn(
        `[hf-index] scanHfRepo rate-limited for ${repoId}: ${msg} - backing off ${Math.ceil(waitMs / 1000)}s (from RateLimit t=)`
      );
      await sleep(waitMs);
      return { indexed: 0, removed: 0, outcome: "rate_limited", detail: msg };
    } else {
      log.warn(`[hf-index] scanHfRepo transient failure for ${repoId}: ${msg}`);
      return { indexed: 0, removed: 0, outcome: "failed", detail: msg };
    }
  }

  // The old name is kept exactly as before (catalog rows, downloads and
  // community data point at it, and HF still serves it); the new name is
  // indexed alongside.
  const result = indexRepoTree(repoId, files, revision);
  if (movedTo) {
    markRepoRenamed(repoId, movedTo);
    indexRepoTree(movedTo, files, revision);
    return { ...result, movedTo };
  }
  return result;
}

function indexRepoTree(repoId: string, files: HfFileEntry[], revision: string): ScanResult {
  if (files.length === 0) {
    const removed = markRepoDeleted(repoId, Date.now());
    return { indexed: 0, removed, outcome: "no_gguf" };
  }

  const now = Date.now();
  let indexed = 0;
  const keepFilenames: string[] = [];
  for (const f of files) {
    keepFilenames.push(f.path);
    // sha256 (LFS oid) comes straight off the recursive tree response --
    // no per-file request needed (that used to cost one extra HF API call
    // per GGUF file and was the main driver of 429 rate-limiting).
    if (!f.sha256) continue; // non-LFS or unhashable, skip
    upsertHfGgufEntry({
      sha256: f.sha256,
      repo_id: repoId,
      filename: f.path,
      revision,
      file_size: f.size_bytes,
      last_seen: now,
      deleted_at: null,
    });
    // This path may have hosted different content before (a re-upload) --
    // soft-delete whichever other live row(s) for this exact repo/filename
    // no longer match what's actually there now. See markSupersededEntries'
    // doc comment for why this is distinct from the filename-level pruning
    // below.
    markSupersededEntries(repoId, f.path, f.sha256, now);
    indexed++;
  }

  // Soft-delete rows whose filename is no longer in the repo's current tree
  // (renamed, replaced, or removed since the last scan). The tree fetch is
  // authoritative and complete (paginated inside listHfGgufFiles), so a file
  // absent from it is genuinely gone -- leaving its row live would hand stale
  // metadata to hash-lookup forever.
  const removed = pruneRepoEntries(repoId, keepFilenames);

  // Touch all entries for this repo (even ones we didn't re-index this
  // pass -- the repo itself was confirmed to exist and have GGUF files).
  // This prevents the repo from showing up as stale on the next tick
  // just because some of its files weren't re-hashed.
  touchRepoEntries(repoId, now);

  return { indexed, removed, outcome: indexed > 0 ? "indexed" : "no_sha256" };
}

function sleep(ms: number): Promise<void> {
  return new Promise((r) => setTimeout(r, ms));
}
