// One-time (but safely re-runnable) catch-up for hf_gguf_index repos that
// were discovered by a past runIndexTick but never actually scanned --
// diagnosed 2026-09-02: runIndexTick used to persist its backlog
// cursor/recent-bookmark/lastModified-bookmark to the DB the instant a batch
// of repo ids was *discovered*, before that batch was actually scanned. Any
// server restart in between (deploy, crash, OOM, pm2 autorestart) left the
// marker already pointing past the batch, silently and permanently dropping
// it -- see hf-index.ts's runIndexTick for the fix (deferred pendingWrites)
// that stops this from happening going forward.
//
// This script only closes the gap for repos ALREADY missing as of past
// restarts: it re-enumerates HF's real `filter=gguf` listing (the exact
// endpoint the crawler itself uses), diffs it against the DB's current
// repo_id set, and runs scanHfRepo() -- the same function the live service
// uses -- against just the missing ones. Not intended to run on a schedule;
// the runIndexTick fix is what prevents the gap from reopening. Re-run this
// manually if you ever want to double check parity again -- it's cheap
// (~200 requests to list, one tree-fetch per missing repo) and idempotent
// (upsertHfGgufEntry is ON CONFLICT DO UPDATE, so scanning an already-indexed
// repo a second time is a harmless no-op).
//
// Usage: npx tsx app/server/src/scripts/backfill-hf-index.ts
//
// Ends with a breakdown of why whatever is still missing couldn't be added, and
// writes every such repo with its reason to hf-backfill-still-missing.tsv in
// the current directory.
//
// Reads HF_TOKEN and DB_PATH from app/deploy/orchestrator.env (same file the
// real pm2-launched server reads via ecosystem.server.config.cjs) so this
// runs against the real production DB and quota by default -- override
// either by exporting the env var yourself before running, which takes
// precedence over the file.
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import type { ScanOutcome } from "../hf-index.js";

function loadOrchestratorEnv(): void {
  const __dirname = dirname(fileURLToPath(import.meta.url));
  const envPath = join(__dirname, "..", "..", "..", "deploy", "orchestrator.env");
  if (!existsSync(envPath)) return;
  for (const line of readFileSync(envPath, "utf8").split("\n")) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith("#")) continue;
    const eq = trimmed.indexOf("=");
    if (eq === -1) continue;
    const key = trimmed.slice(0, eq);
    const value = trimmed.slice(eq + 1);
    // Shell/CLI-provided env wins over the file, same precedence
    // ecosystem.server.config.cjs's own loader implicitly gets (pm2 sets
    // `env:` wholesale, but here we're layering on top of an already-live
    // process env, so an explicit override must not be clobbered).
    if (process.env[key] === undefined) process.env[key] = value;
  }
}

loadOrchestratorEnv();

// Imported only after loadOrchestratorEnv() runs -- getDb() (migrate.ts)
// reads process.env.DB_PATH the first time it's called (module-level
// singleton), and hf-rate-limit's getHfToken() reads process.env.HF_TOKEN
// per-call, so both need the file's values in place before first use, not
// necessarily before import. Sequencing the import after anyway keeps the
// dependency obvious to a reader.
const { getDb } = await import("../db/migrate.js");
const { scanHfRepo, HF_INDEX_TIMEOUT_MS } = await import("../hf-index.js");
const { searchHfGgufModels } = await import("../hf.js");
const { isHfTokenConfigured } = await import("../hf-rate-limit.js");

type Reason = ScanOutcome | "threw";

const REASON_LABELS: Record<Reason, string> = {
  no_gguf: "no .gguf file on the default branch",
  no_sha256: ".gguf files without an LFS sha256",
  gone: "deleted, private or gated",
  tree_not_found: "repo exists but its file tree answers not-found",
  rate_limited: "rate-limited (re-run)",
  failed: "request failed, see the errors below (a 403 will not clear on re-run)",
  threw: "scan threw, e.g. a DB write (re-run)",
  indexed: "indexed yet not in the DB (unexpected)",
};

interface Scan {
  reason: Reason;
  detail: string;
}

function reportStillMissing(stillMissing: string[], scans: Map<string, Scan>): void {
  const byReason = new Map<Reason, string[]>();
  for (const id of stillMissing) {
    const { reason } = scans.get(id)!;
    const ids = byReason.get(reason);
    if (ids) ids.push(id);
    else byReason.set(reason, [id]);
  }
  for (const [reason, ids] of [...byReason].sort((a, b) => b[1].length - a[1].length)) {
    const share = ((ids.length / stillMissing.length) * 100).toFixed(1);
    console.log(`[backfill]   ${reason}: ${ids.length} (${share}%) -- ${REASON_LABELS[reason]}`);
    console.log(`[backfill]     e.g. ${ids.slice(0, 5).join(", ")}`);
    const details = new Map<string, number>();
    for (const id of ids) {
      const { detail } = scans.get(id)!;
      if (detail) details.set(detail, (details.get(detail) ?? 0) + 1);
    }
    for (const [detail, count] of [...details].sort((a, b) => b[1] - a[1]).slice(0, 5)) {
      console.log(`[backfill]     ${count}x ${detail}`);
    }
  }

  const path = resolve("hf-backfill-still-missing.tsv");
  const lines = stillMissing.map((id) => {
    const { reason, detail } = scans.get(id)!;
    return `${id}\t${reason}\t${detail.replace(/\s+/g, " ")}`;
  });
  try {
    writeFileSync(path, ["repo_id\treason\tdetail", ...lines].join("\n") + "\n");
    console.log(`[backfill] full list: ${path}`);
  } catch (err) {
    console.warn(`[backfill] couldn't write ${path}: ${err instanceof Error ? err.message : String(err)}`);
  }
}

async function fetchAllHfRepoIds(): Promise<Set<string>> {
  const ids = new Set<string>();
  let cursor: string | undefined;
  let page = 0;
  while (true) {
    const result = await searchHfGgufModels("", HF_INDEX_TIMEOUT_MS, "backfill-enumerate", {
      limit: 1000,
      cursor,
    });
    for (const item of result.items) ids.add(item.id);
    page++;
    if (page % 20 === 0) console.log(`[backfill] enumerate: page ${page}, ${ids.size} ids so far`);
    if (!result.nextCursor) break;
    cursor = result.nextCursor;
  }
  console.log(`[backfill] enumerate done: ${ids.size} total ids across ${page} pages`);
  return ids;
}

function readDbRepoIds(): Set<string> {
  const rows = getDb().prepare("SELECT DISTINCT repo_id FROM hf_gguf_index").all() as { repo_id: string }[];
  return new Set(rows.map((r) => r.repo_id));
}

async function main(): Promise<void> {
  console.log(`[backfill] DB_PATH: ${process.env.DB_PATH ?? "(default -- likely wrong, check orchestrator.env)"}`);
  console.log(`[backfill] HF_TOKEN configured: ${isHfTokenConfigured() ? "yes" : "no"}`);

  console.log("[backfill] enumerating HF's real filter=gguf listing (a couple minutes)...");
  const hfIds = await fetchAllHfRepoIds();

  const dbIdsBefore = readDbRepoIds();
  console.log(`[backfill] DB has ${dbIdsBefore.size} distinct repo_id before backfill`);

  const missing = [...hfIds].filter((id) => !dbIdsBefore.has(id));
  console.log(
    `[backfill] missing from DB: ${missing.length} repos (${((missing.length / hfIds.size) * 100).toFixed(2)}%) -- scanning each now`
  );

  let indexed = 0;
  let scanned = 0;
  let errors = 0;
  const scans = new Map<string, Scan>();
  for (const repoId of missing) {
    try {
      const result = await scanHfRepo(repoId, HF_INDEX_TIMEOUT_MS, "backfill");
      indexed += result.indexed;
      scans.set(repoId, { reason: result.outcome, detail: result.detail ?? "" });
    } catch (err) {
      errors++;
      const msg = err instanceof Error ? err.message : String(err);
      scans.set(repoId, { reason: "threw", detail: msg });
      console.warn(`[backfill] scanHfRepo threw for ${repoId}: ${msg}`);
    }
    scanned++;
    if (scanned % 100 === 0) {
      console.log(
        `[backfill] progress: ${scanned}/${missing.length} scanned, ${indexed} files indexed so far, ${errors} errors`
      );
    }
  }

  const dbIdsAfter = readDbRepoIds();
  const stillMissing = missing.filter((id) => !dbIdsAfter.has(id));

  console.log(`[backfill] done: ${scanned} repos scanned, ${indexed} files indexed, ${errors} thrown errors`);
  console.log(`[backfill] DB has ${dbIdsAfter.size} distinct repo_id after backfill (was ${dbIdsBefore.size})`);
  console.log(`[backfill] still missing after this pass: ${stillMissing.length}`);
  // A repo can legitimately still be "missing" here without indicating a bug
  // (no_gguf, no_sha256, gone); the other reasons are worth another pass.
  if (stillMissing.length > 0) reportStillMissing(stillMissing, scans);
}

main()
  .then(() => process.exit(0))
  .catch((err) => {
    console.error("[backfill] FATAL:", err);
    process.exit(1);
  });
