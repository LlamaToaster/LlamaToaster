// Models: metadata, registration, files on a machine and Hugging Face search.

import type { KvLayout, TensorLayerBreakdown } from "../vramEstimate.js";
import { auxKind } from "../hfAuxFiles.js";

export type ModelSource = "local" | "huggingface";

export interface ModelMetadata {
  arch?: string;
  quant?: string;
  trained_ctx?: number;
  // GGUF's <arch>.context_length -- read alongside n_layer at download time.
  // Anchors M2's target-context clamp and N1's sizing-ladder ceiling.
  // Undefined for models registered before this existed.
  // Transformer layer count (GGUF's <architecture>.block_count), read from
  // the file header on download -- see app/worker/src/gguf.ts. Undefined for
  // models registered before this existed, or for manually-registered
  // "local" models the app never had file bytes to parse.
  n_layer?: number;
  // KV geometry consumed by shared/vramEstimate.ts's maxAffordableContext
  // (M1) -- all read from the GGUF header at download time where present.
  n_head_kv?: number;
  head_dim_k?: number;
  head_dim_v?: number;
  n_embd?: number;
  n_head?: number;
  sliding_window?: number;
  // SWA geometry beyond the plain window size -- see app/worker/src/gguf.ts's
  // GgufInfo.sliding_window_pattern/shared_kv_layers for what each means and
  // shared/kvCache.ts's swaGlobalLayersInSuffix/sharedKvLayers handling
  // for how they refine the SWA VRAM estimate beyond its Gemma-3-style
  // hardcoded fallback. Undefined for models registered before these
  // existed, or read from a header that writes sliding_window_pattern as a
  // per-layer array rather than a scalar (see that field's own doc comment).
  sliding_window_pattern?: number;
  shared_kv_layers?: number;
  // Total parameter count (raw element count across every tensor in the
  // GGUF, as Hugging Face itself computes it from the file's tensor shapes)
  // -- fetched from HF's model API at download time, see
  // app/server/src/hf.ts's getHfGgufMeta. Deliberately NOT derived from repo/
  // filename naming: some families (e.g. Gemma 3n's "E2B"/"E4B") name
  // themselves after an "effective"/marketing parameter count that's much
  // smaller than the real total. Undefined for models registered before
  // this existed, local models with no hf_repo, or repos HF hasn't computed
  // gguf metadata for.
  param_count?: number;
  // An imported bundle's stand-in row (id "imported:<bundle>"): the model
  // hash the bundle claimed. Unverified -- display only, never used as an id.
  imported_claimed_sha256?: string;
  // Nextn/MTP (multi-token-prediction) layer count, GGUF's
  // <architecture>.nextn_predict_layers, read at the same time as n_layer --
  // see app/worker/src/gguf.ts. >0 means this file has a usable MTP head:
  // either baked into a normal base model (Qwen/DeepSeek/GLM-style, this
  // file is directly benchmarkable with --spec-type draft-mtp and no
  // companion), or -- when mtp_role below is "draft" -- this *is* the
  // companion file itself (Gemma-4-style), meant to be paired with a base
  // model via --model-draft rather than run standalone.
  mtp_layers?: number;
  // Set to "draft" when this model was registered from a path/filename
  // containing "mtp" (the real-world convention for standalone MTP/drafter
  // downloads, e.g. unsloth's "MTP/mtp-gemma-4-12B-it.gguf") -- see
  // app/server/src/routes/workers.ts's download route. Such a model isn't
  // directly benchmarkable on its own; the client excludes it from the main
  // model picker and offers it only as an MTP-model companion choice.
  mtp_role?: "draft";
  // Real per-tensor weight-byte breakdown, read from the GGUF file's own
  // tensor_info section (app/worker/src/gguf.ts's readGgufInfo) -- see
  // shared/vramEstimate.ts's TensorLayerBreakdown for the shape and
  // placeWeightBytes for how it's consumed. Drives the accurate replacement
  // for the old flat file-size/layer-count VRAM estimate: undefined for a
  // model registered before this existed (falls back to that flat average),
  // or a "local" entry never hash-matched/downloaded through the app.
  tensor_layer_bytes?: TensorLayerBreakdown;
  // Which layers keep a per-token KV cache and how big -- see KvLayout
  // (shared/vramEstimate.ts). Drives the hybrid/SWA-aware KV estimate;
  // undefined for models whose header was read before this existed.
  kv_layout?: KvLayout;
  [key: string]: unknown;
}

export interface Model {
  id: string;
  filename: string;
  size_bytes: number;
  source: ModelSource;
  hf_repo?: string;
  hf_file?: string;
  metadata: ModelMetadata;
  created_at: number;
  // True once an actual in-app download has recorded hf_repo/hf_file for
  // this model (repo.registerModel's verifiedBy "download", set only by
  // workers.ts's download-callback route). See registerModel's own doc
  // comment for what this protects against: a hash-lookup-driven scan (e.g.
  // a hand-dropped-file heartbeat reconciliation) guessing the wrong repo
  // for a hash shared with a fork/mirror and silently overwriting a
  // correctly-attributed download. Once true it can only ever be
  // re-affirmed by another real download, never cleared by a scan.
  hf_identity_locked?: boolean;
}

// Real-world unsloth convention for a standalone MTP/drafter file: either at
// repo root ("mtp-gemma-4-E2B-it.gguf") or inside an "MTP/" folder
// ("MTP/mtp-gemma-4-E2B-it-Q4_0.gguf") -- "mtp" as its own path segment /
// filename-prefix token, not merely a substring, so a legitimately
// self-sufficient base model that happens to advertise MTP support in its
// own name (e.g. a real "Qwen3.6-27B-MTP-Q4_K_M.gguf") doesn't false-positive.
export const MTP_FILENAME_PATTERN = /(^|\/)mtp[-_.]/i;

// Re-derives whether a model is a standalone MTP/draft companion file (not
// directly benchmarkable on its own) from its own stored metadata + filename,
// rather than trusting a persisted metadata.mtp_role flag alone. This keeps
// models registered before a detection-logic fix (or that otherwise ended up
// with stale/missing metadata.mtp_role) correctly classified everywhere --
// grouping, the Custom Test model picker, and the trigger route's run-eligibility
// check -- with no backfill migration needed, since n_layer/mtp_layers/
// filename are the only real inputs metadata.mtp_role was ever derived from
// in the first place. See app/worker/src/gguf.ts and app/server/src/routes/
// workers.ts's download route for where these fields come from.
//
// Unlike the content-based check below, the filename check does NOT require
// n_layer to be absent: a real drafter file can still report a small nonzero
// n_layer of its own (observed live -- Gemma-4's MTP file reports n_layer 4,
// not absent -- which is exactly why that file wasn't being detected before
// this function existed).
export function isMtpDraftModel(m: { metadata: ModelMetadata; hf_file?: string; filename: string }): boolean {
  if (m.metadata.mtp_role === "draft") return true;
  const { n_layer, mtp_layers } = m.metadata;
  if (typeof mtp_layers === "number" && mtp_layers > 0 && typeof n_layer !== "number") return true;
  return MTP_FILENAME_PATTERN.test(m.hf_file ?? m.filename);
}

// A DFlash, DSpark or EAGLE3 draft by name (shared/hfAuxFiles.ts): an
// auxiliary model for speculative decoding, never a model to test or serve on
// its own. Not an MTP companion either: those pair through --spec-type
// draft-mtp, see isMtpDraftModel.
export function isSpecDraftModel(m: { hf_file?: string | null; filename: string }): boolean {
  const kind = auxKind(m.hf_file ?? m.filename);
  return kind === "dflash" || kind === "dspark" || kind === "eagle3";
}

// Not a standalone model: an MTP companion or a DFlash/DSpark/EAGLE3 draft. Lists of
// models to test, compare or fit-check leave these out.
export function isDraftModel(m: { metadata: ModelMetadata; hf_file?: string; filename: string }): boolean {
  return isMtpDraftModel(m) || isSpecDraftModel(m);
}

export interface RegisterModelInput {
  id?: string;
  filename?: string;
  size_bytes?: number;
  source: ModelSource;
  hf_repo?: string;
  hf_file?: string;
  metadata?: ModelMetadata;
  // Multi-user Stage 4 -- set by the server from
  // req.user.id, never taken from a request body (undefined in single-tenant
  // mode, matching every other userId in this app). The identity lock is not
  // here at all: it is repo.registerModel's opts.verifiedBy, which no route
  // can take from a client.
  created_by?: string;
}

// Walks model_dir recursively -- see app/worker/src/index.ts's listModelDirFiles.
// Promoted here (was worker-local) so the server can type the
// WorkerStatePush.model_files it now receives directly from the worker's own
// heartbeat/queue poll instead of fetching a worker's file list live.
export interface ModelDirFile {
  path: string;
  size_bytes: number;
  // SHA-256 of the file contents, computed by the worker on heartbeat.
  // Optional: absent for workers running old code that doesn't hash.
  sha256?: string;
  // Local model state, set by the worker's local-cache flow.
  // Absent for workers running old code (no state machine yet).
  state?: LocalModelState;
  // Hugging Face match metadata, resolved via the hash-lookup API.
  // Absent when no match found or worker is old code.
  // deleted is true once the worker has confirmed (via periodic
  // re-verification, see app/worker/src/model-scanner.ts) that this match's HF
  // source has since been removed -- absent/false for a live match or a
  // worker running old code.
  // superseded is true when this exact file was replaced by different
  // content at the same repo/filename (an HF re-upload), as opposed to the
  // path being removed entirely -- always implies deleted: true (see
  // app/server/src/hf-index.ts's markSupersededEntries), but the client shows a
  // distinct "newer version available" badge (and keeps the HF link, which
  // now shows the new content) instead of "no longer available". Absent for
  // a live match, a genuinely-deleted match, or a worker running old code.
  hf_match?: { repo_id: string; filename: string; revision: string; deleted?: boolean; superseded?: boolean } | null;
  // Per-file GGUF header metadata (see app/worker/src/gguf.ts's readGgufInfo) --
  // read once at download/reconciliation time and carried on the heartbeat so
  // the server can populate a model's catalog metadata for files that were
  // dropped into model_dir by hand (never downloaded through the app). Null
  // (not absent) when the field was checked and came back empty; absent for
  // workers running old code that never reads GGUF headers per file.
  n_layer?: number | null;
  mtp_layers?: number | null;
  quant?: string | null;
  param_count?: number | null;
  // Maximum context + KV-cache geometry, from the same GGUF header walk
  // (see ModelMetadata's matching fields for what each feeds downstream).
  // Same optional-null convention as the fields above: null = header key
  // absent (e.g. no sliding-window attention), absent = old worker code.
  trained_ctx?: number | null;
  n_head_kv?: number | null;
  head_dim_k?: number | null;
  head_dim_v?: number | null;
  n_embd?: number | null;
  n_head?: number | null;
  sliding_window?: number | null;
  // See ModelMetadata's matching fields for what each means.
  sliding_window_pattern?: number | null;
  shared_kv_layers?: number | null;
  // Real per-tensor weight-byte breakdown -- see ModelMetadata's matching
  // field. Same optional-null convention: null = tensor_info walk ran but
  // couldn't build one (e.g. n_layer unresolved), absent = old worker code.
  tensor_layer_bytes?: TensorLayerBreakdown | null;
  // See ModelMetadata.kv_layout.
  kv_layout?: KvLayout | null;
}

// --- Hugging Face model search ---

export interface HfRepoSearchResult {
  id: string;
  downloads: number;
  likes: number;
  // Repo creation date reported by HF's search API (ISO string), null if
  // that field was missing from the response -- powers the "Newest" sort in
  // the client's HF search UI.
  created_at: string | null;
  // Repo's last-modified date (ISO string) -- shown as "updated ..." in the
  // client's HF search results, like HF's own listing. null if missing.
  last_modified: string | null;
}

export interface HfFileEntry {
  path: string;
  size_bytes: number;
  quant: string | null;
}

// Worker -> server callback reporting a model download's terminal outcome --
// mirrors TestItemTerminalInput's role for /run (see app/worker/src/index.ts's
// POST /models/download, which now acks fast and runs the actual transfer in
// the background rather than blocking the whole HTTP round trip on it).
// Retried with backoff by the worker (safeReportDownloadResult), so
// repo.registerModel's upsert-on-id semantics matter: a retried "ok" payload
// must be safe to apply twice.
export interface ModelDownloadCallbackInput {
  worker: string;
  // Needed for worker-auth.ts's Stage 1 (WORKER_SHARED_TOKEN) fallback path,
  // which resolves worker identity from the body's machine_id -- every other
  // worker->server call already includes this (WorkerStatePush.machine_id);
  // this route was the one place it got missed, which silently broke the
  // download callback for any worker still on shared-token auth (a Stage 3
  // session-token worker never hits this fallback at all, since
  // authenticateWorker tries the session first). Optional only so an
  // old-not-yet-updated worker binary doesn't fail request validation.
  machine_id?: string;
  hf_repo: string;
  hf_file: string;
  ok: boolean;
  error?: string;
  sha256?: string;
  size_bytes?: number;
  n_layer?: number | null;
  mtp_layers?: number | null;
  // Quant code read from the downloaded file's own general.file_type header
  // (see app/worker/src/gguf.ts's quantLabelFromFileType), independent of
  // hf_file's naming -- some real files (e.g. unsloth's MTP drafters, named
  // like "mtp-gemma-4-E2B-it.gguf") carry no quant token in their filename
  // at all, so ModelMetadata.quant would otherwise stay unset for them.
  quant?: string | null;
  // Total parameter count read from the downloaded file's own tensor_info
  // section (see app/worker/src/gguf.ts's readGgufInfo) -- per-FILE and
  // authoritative, unlike HF's repo-level gguf.total which reports one
  // (often the first) file's count for an entire repo and is simply wrong
  // for a multi-model repo (e.g. Ex0bit's PRISM-DQ repos shipping
  // 0.8B/2B/4B/9B files under one repo id). When present the server stores
  // it straight into ModelMetadata.param_count instead of calling
  // getHfGgufMeta.
  param_count?: number | null;
  // Maximum context + KV geometry from the same GGUF header read -- stored
  // straight into ModelMetadata (feeds M2's target-context clamp, N1's
  // sizing ladder, and the Benchmark page's model card). Optional/null so an
  // older worker binary that doesn't send them keeps validating.
  trained_ctx?: number | null;
  n_head_kv?: number | null;
  head_dim_k?: number | null;
  head_dim_v?: number | null;
  n_embd?: number | null;
  n_head?: number | null;
  sliding_window?: number | null;
  // See ModelMetadata's matching fields for what each means.
  sliding_window_pattern?: number | null;
  shared_kv_layers?: number | null;
  // Real per-tensor weight-byte breakdown from the same GGUF header read --
  // see ModelMetadata.tensor_layer_bytes.
  tensor_layer_bytes?: TensorLayerBreakdown | null;
  // See ModelMetadata.kv_layout.
  kv_layout?: KvLayout | null;
}

// Hugging Face GGUF index entry -- one row per (sha256, repo_id, filename)
// combination in the server's hf_gguf_index table. The composite primary key
// is (sha256, repo_id, filename) so mirrored content across repos keeps
// distinct rows; sha256 is the lookup target (the worker sends hashes, the
// server returns metadata). See app/server/src/hf-index.ts for the full flow.
export interface HfGgufIndexEntry {
  sha256: string;
  repo_id: string;
  filename: string;
  revision: string;
  file_size: number;
  last_seen: number;
  // Set when app/server/src/hf-index.ts confirmed this file/repo no longer
  // exists on Hugging Face. Rows are soft-deleted, never hard-removed, so a
  // match that's since been removed can still be reported as such (rather
  // than silently vanishing) -- see hf-index.ts's module doc comment.
  deleted_at: number | null;
  // Set alongside deleted_at when this row was superseded by a re-upload at
  // the same repo/filename (different sha256), rather than the path being
  // removed entirely -- see hf-index.ts's markSupersededEntries. The sha256
  // that was live at the moment of that scan; a single-hop pointer, not
  // chased forward through multiple later re-uploads. Optional (not just
  // nullable) so upsertHfGgufEntry's existing call sites -- which never read
  // this field, since the row self-manages it -- don't need updating, and so
  // an older server's hash-lookup response (missing the key entirely) is
  // distinguishable from one that explicitly checked and found no supersede.
  replaced_by_sha256?: string | null;
}

// Worker-local persistent cache of model file hashes and their HF
// mappings. See app/worker/src/local-cache.ts for the full scan/validate/
// hash/resolve flow. sha256 and hf_model_id are optional: a file that
// hasn't been hashed yet has neither, and a hashed file with no HF
// match has sha256 but no hf_model_id.
export interface LocalModelCacheEntry {
  path: string;
  size: number;
  mtime: number;
  sha256?: string;
  hf_model_id?: string;
  last_verified: number;
}

// Local model state machine -- see app/worker/src/local-cache.ts for the full
// flow. Each state is a distinct UI signal on the Models page.
export const LOCAL_MODEL_STATES = [
  "detected",   // File discovered locally, hash not yet computed
  "hashing",    // SHA-256 calculation in progress
  "verified",   // Exact Hugging Face match found
  "unknown",    // No matching SHA-256 found in the HF index
  "modified",   // File changed since last verification
  "corrupted",  // Download verification failed
  "missing",    // Cached file no longer exists on disk
] as const;

export type LocalModelState = (typeof LOCAL_MODEL_STATES)[number];
