// Whether the active llama.cpp build attends through K/V row lists on this
// machine (FitSimInput.pooledAttention, shared/pooledAttention.ts). From b13156
// (ggml-org/llama.cpp#33007) pooled sparse attention (QSA, qwen4exp) reads K/V
// through the selection's row lists when the backend runs FLASH_ATTN_EXT with
// them -- which depends on the build, the backend, flash attention and the GPU
// (ggml-cuda only from Turing on), so only llama.cpp can say. It does, once per
// context: resolve_fused_ops logs "Flash Attention over K/V rows enabled" or
// "... not supported, set to disabled". Builds before b13156 log neither for a
// single-sequence context.
//
// The probe is one llama-fit-params call on a qwen4exp header placeholder
// (app/worker/src/headerFit.ts) with every layer on the GPU and flash attention on:
// no weights are read and no search runs, a few seconds per build. The answer
// is kept in kv-rows.json in the worker's folder, where the Chrome extension's
// native helper (chrome-host/) reads it too.

import { existsSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { buildFitArgs } from "../../../shared/fitParams.js";
import type { FitCallFn } from "./fitMap.js";

/** qwen4exp models whose header the probe sizes, tried in order. Any model
 * with an indexer pool does: the answer is the backend's, not the model's. */
export const KV_ROWS_PROBE_MODELS: readonly { repo: string; file: string }[] = [
  { repo: "AGofficial/Qwen4-9b-Preview", file: "Qwen4-9B-Preview.gguf" },
  { repo: "PavanKumar/qwen4-35b-a3b-fura-gguf", file: "qwen4-35b-a3b-fura-Q4_K_M.gguf" },
];

const PROBE_CTX = 4096;

/** true: enabled; false: not supported on some device; null: the build never
 * decided (before b13156, or the log has no such line). */
export function parseKvRowsLog(log: string): boolean | null {
  if (/Flash Attention over K\/V rows not supported/.test(log)) return false;
  if (/Flash Attention over K\/V rows enabled/.test(log)) return true;
  return null;
}

export function kvRowsProbeArgs(modelPath: string, deviceArgs: string[] = []): string[] {
  return buildFitArgs({ modelPath, ctx: PROBE_CTX, fa: "on", kvProbe: true, deviceArgs });
}

export interface KvRowsRecord {
  /** The llama.cpp build tag the answer is for. */
  build: string;
  backend: string;
  kv_rows: boolean | null;
  checked_at: string;
}

export function readKvRowsRecord(path: string): KvRowsRecord | null {
  if (!existsSync(path)) return null;
  try {
    const r = JSON.parse(readFileSync(path, "utf8")) as Partial<KvRowsRecord>;
    if (typeof r.build !== "string" || typeof r.backend !== "string") return null;
    if (r.kv_rows !== true && r.kv_rows !== false && r.kv_rows !== null) return null;
    return { build: r.build, backend: r.backend, kv_rows: r.kv_rows, checked_at: String(r.checked_at ?? "") };
  } catch {
    return null;
  }
}

export function writeKvRowsRecord(path: string, record: KvRowsRecord): void {
  const tmp = `${path}.tmp`;
  writeFileSync(tmp, JSON.stringify(record, null, 2), "utf8");
  renameSync(tmp, path);
}

export interface KvRowsProbeDeps {
  call: FitCallFn;
  /** Extra load arguments for this build (binary-probe.ts modelLoadArgs). */
  loadArgs: string[];
  /** Lays out a header placeholder for one probe model. */
  prepare: (model: { repo: string; file: string }) => Promise<{ path: string; cleanup: () => Promise<void> }>;
  models?: readonly { repo: string; file: string }[];
}

/** llama.cpp's answer through the first probe model whose header can be read;
 * throws when none could be sized, so the caller retries later. */
export async function probeKvRows(deps: KvRowsProbeDeps): Promise<boolean | null> {
  const errors: string[] = [];
  for (const m of deps.models ?? KV_ROWS_PROBE_MODELS) {
    let cleanup: (() => Promise<void>) | null = null;
    try {
      const hm = await deps.prepare(m);
      cleanup = hm.cleanup;
      const res = await deps.call([...kvRowsProbeArgs(hm.path), ...deps.loadArgs]);
      const answer = parseKvRowsLog(res.log);
      if (answer !== null || res.code === 0) return answer;
      errors.push(`${m.repo}: llama-fit-params exited ${res.timedOut ? "on timeout" : `with ${res.code}`}`);
    } catch (err) {
      errors.push(`${m.repo}: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      await cleanup?.().catch(() => {});
    }
  }
  throw new Error(errors.join("; "));
}
