// Remembers, per model, a filler prompt offset that llama-server's output parser accepts.

import { mkdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";
import type { BenchLogger } from "../bench.js";

// Rotates the filler prompt on each retry attempt (see ./request.ts's runCompletion)
// so a retry sends a genuinely different token sequence rather than replaying
// the exact request that just failed -- see RETRYABLE_SERVER_PARSE_FAILURE in ../serverBench.ts.
const RETRY_PROMPT_SHIFT = 137;

let offsetStoreCache: Record<string, number> | null = null;
let offsetStoreCachePath: string | null = null;

function loadOffsetStore(path: string): Record<string, number> {
  if (offsetStoreCache && offsetStoreCachePath === path) return offsetStoreCache;
  try {
    offsetStoreCache = JSON.parse(readFileSync(path, "utf8")) as Record<string, number>;
  } catch {
    offsetStoreCache = {};
  }
  offsetStoreCachePath = path;
  return offsetStoreCache;
}

export function offsetStoreKey(modelPath: string, mtpModelPath?: string): string {
  return mtpModelPath ? `${modelPath}::${mtpModelPath}` : modelPath;
}

export function getWorkingOffset(path: string, key: string): number {
  return loadOffsetStore(path)[key] ?? 0;
}

export function saveWorkingOffset(path: string, key: string, offset: number, log?: BenchLogger): void {
  const store = loadOffsetStore(path);
  if (store[key] === offset) return;
  store[key] = offset;
  try {
    mkdirSync(dirname(path), { recursive: true });
    const tmp = `${path}.tmp`;
    writeFileSync(tmp, JSON.stringify(store, null, 2), "utf8");
    renameSync(tmp, path);
  } catch (err) {
    log?.warn(
      `failed to persist working MTP prompt offset for ${key}: ${err instanceof Error ? err.message : String(err)}`
    );
  }
}

// Preferred first (the last offset known to work for this model, or 0 if
// none is known yet -- reproducing the original always-start-at-0
// behavior exactly when nothing has been learned), then the standard
// RETRY_PROMPT_SHIFT ladder as a fallback, skipping any value already listed,
// capped at maxAttempts total.
export function buildOffsetCandidates(preferred: number, maxAttempts: number): number[] {
  const candidates = [preferred];
  for (let i = 0; candidates.length < maxAttempts; i++) {
    const next = i * RETRY_PROMPT_SHIFT;
    if (!candidates.includes(next)) candidates.push(next);
  }
  return candidates;
}
