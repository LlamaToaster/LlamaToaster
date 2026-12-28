// A header-only stand-in for one llama-fit-params call: from a model's GGUF
// header facts (per-block weight bytes, per-block cache kinds, vocabulary) and
// a machine's free memory, predict what `--fit` answers -- the fallback for
// when llama-fit-params cannot run on the model (app/worker/src/headerFit.ts).
// Calibrated against llama-fit-params b9503
// (Vulkan) on 12 models, ~300 fixed placements (-ngl / -ncmoe) at 4k..256k.
//
// Placement, as llama.cpp does it: -ngl N puts the OUTPUT layer on the GPU
// first, then the last N-1 transformer blocks; "layers" counts the output
// layer as one, so a full offload is n_layer + 1. A MoE model first keeps
// every block's attention on the GPU and moves routed-expert tensors to the
// CPU from the last block backward; when even that does not fit, it drops
// blocks with every GPU block's experts kept CPU-side ("dense-only" layers).
// The fit target is device memory used <= free - margin.
//
// The compute buffer is the largest of the graph's stages (fit reserves the
// prompt graph for n_ubatch = 512 tokens with 512 outputs):
//   logits      vocab x 512 x f32, plus a copy of the output weight when the
//               output layer stays on the CPU (op offload runs CPU-resident
//               matmuls on the GPU from a copied weight);
//   attention   the KQ mask (512 x ctx f16), on top of the logits stage;
//   CPU cache   a full-attention block on the CPU: its K/V are copied in,
//               (largest full layer's K+V + mask) x ctx;
//   experts     a GPU block whose experts stay on the CPU: its expert tensors
//               are copied in for prompt processing, one at a time -- ggml's
//               scheduler starts a new split at every CPU-resident weight so
//               the previous copy's memory is reused -- so the largest single
//               expert tensor + the mask + 120 MiB. Fit on 309 llama-fit-params
//               b12058 answers (Vulkan + ROCm agree) with experts offloaded:
//               mean |error| 47 MiB, p90 +43. A few families hold two copies
//               (Ling-3.0-flash, MiniMax-M2 HQ4_K: up to 740 MiB more).
//               Rows without max_moe fall back to the whole block's experts,
//               the earlier b9503 reading (5022 MiB on a 5058 MiB GLM-5.3-Flash
//               block).
// Measured spread: within ~100 MiB on most placements; the attention stage of
// some MoE graphs (Qwen3.6-35B, Gemma-4 26B) runs ~250 MiB above it at 256k.
//
// Weight scales: on Vulkan, matmul weights stored with a weight scale (NVFP4) stay
// in RAM whatever the placement (TensorLayerBreakdown.scaled_moe). Without
// that, Inkling-2-Mini at 64k on an 8 GB RX 6600 XT was planned at 6189 MiB
// on the card and loaded at 4287 (2005 MiB of its experts never got there).

import type { KvLayout, TensorLayerBreakdown } from "./vramEstimate.js";
import { hasTiedOutput, rowTablesMinBytes, rowTableTokenRows } from "./vramEstimate.js";

const MIB = 1048576;
const UBATCH = 512;
// Graph scratch beside the logits tensor, MiB.
const LOGITS_SCRATCH_MIB = 12;
// Attention-stage scratch beside the mask, MiB: 240 on 2-9B-class models,
// a few MiB on tiny ones (SmolLM2-135M: 104 MiB compute at 4k, mask + 13 at
// 128k) -- capped at half the logits tensor, which tracks model width.
const ATTENTION_SCRATCH_MIB = 240;
// Compute buffer of a model with no per-token cache (embedding, encoder,
// classifier): no mask growth and no full-vocabulary logits -- 36-82 MiB
// measured across contexts on LFM2-600M, EmbeddingGemma-2, Clef-0.8B.
const NO_CACHE_COMPUTE_MIB = 64;
// LFM3's non-causal decision graph keeps no cache but scores the whole ubatch
// over the vocabulary: ubatch x vocab f32 logits plus the layer scratch
// (kairos-phronesis-2.0-mini: 250 + 17 = 267 MiB at any context).
const NO_CACHE_LOGITS_SCRATCH_MIB = 17;
// CPU-cache stage scratch, MiB.
const CPU_CACHE_SCRATCH_MIB = 64;
// Hybrid MoE graphs (recurrent + attention layers: Qwen3.5/3.6 MoE, Qwen4)
// pay 1 KiB more per token in that stage than the copied K/V + mask explain;
// plain MoE does not (MiniCPM5 at 512k: llama-fit 1 060 MiB = K/V + mask).
// Over 822 models at 100 % of trained context this rule agrees on the layer
// count for 755 (1 KiB for every MoE: 734) and on the CPU expert blocks for
// 92 of 97 (62).
const MOE_CPU_CACHE_EXTRA_BYTES = 1024;
// Pooled sparse attention (QSA), mask path: bytes per (block, token) of block
// scoring, measured on Vulkan / ROCm b12977; CUDA without K/V row lists
// (pooledAttention "cuda_mask") measures 16.
const INDEXER_BYTES_PER_PAIR = 20;
const CUDA_MASK_INDEXER_BYTES_PER_PAIR = 16;
// QSA row-list path (pooledAttention "kv_rows"): per pool entry, the f32 score
// and the f16 pool mask it scans per ubatch token, plus 512 B of indexer keys;
// then the selection row lists (kq_mask_qsa, 18 MiB each at the traced
// shape), their compaction and the graph scratch.
const KV_ROWS_BYTES_PER_ENTRY = 6;
const KV_ROWS_KEY_BYTES = 512;
const KV_ROWS_BASE_MIB = 94;
// Metal flash-attention stage beside the mask and the F16 K/V copy, MiB
// (workgroup temp, output, Q). 321-Code-AI (qwen3, 8 KV heads x 128) on
// Metal b12977: 382 / 542 / 702 / 1022 / 1342 MiB at 64k / 96k / 128k /
// 192k / 256k = mask + 4 KiB per token + 62.
const FA_KV_F16_SCRATCH_MIB = 62;
// Experts-stage scratch beside the copied expert tensor and the mask, MiB.
const EXPERT_COPY_SCRATCH_MIB = 120;
// Host compute buffer beside the mask-sized term, MiB.
const HOST_COMPUTE_MIB = 16;
// File cache a memory-mapped lookup table (TensorLayerBreakdown.row_tables)
// gathers as the context fills, per row read: 1.5 KiB, not a whole page, as
// rows repeat and share pages. Qwen4-35B-A3B's 10 987 MiB engram (16 rows a
// token), 15 928 tokens: 323-369 MiB resident, 21-24 KiB a token. The text
// moves it a lot (Hy4's 64 rows: 0.9 KiB a row on code, 2.5 on prose).
const ROW_TABLE_CACHE_BYTES_PER_ROW = 1536;

export interface FitSimInput {
  breakdown: TensorLayerBreakdown;
  layout: KvLayout;
  nLayer: number;
  ctx: number;
  freeMib: number;
  marginMib: number;
  /** Bytes per KV element (f16 = 2). */
  bytesK?: number;
  bytesV?: number;
  /** "fit" (default): llama.cpp --fit's search. "plain": the largest plain
   * -ngl whose device claim is <= free - margin (no expert moves). */
  mode?: "fit" | "plain";
  /** MTP drafting on (--spec-type draft-mtp): llama.cpp then loads the MTP
   * blocks (TensorLayerBreakdown.mtp), which sit last, beside the output
   * layer. Off (default): they are never loaded. */
  mtp?: boolean;
  /** The device's largest buffer, MiB: weight tensors above it stay in RAM
   * (TensorLayerBreakdown.large_tensors). Vulkan only -- maxBufferSize, 2048
   * on AMD's Windows driver; absent for CUDA / ROCm / Metal. */
  maxTensorMib?: number;
  /** CUDA / ROCm: no kernels for the ternary types (TQ1_0, TQ2_0), so those
   * weights (TensorLayerBreakdown.ternary_tensors) stay in RAM. */
  noTernaryOnGpu?: boolean;
  /** Vulkan: matmul weights stored with a weight scale (NVFP4) stay in RAM
   * wherever the placement puts them (TensorLayerBreakdown.scaled_moe). */
  noScaledOnGpu?: boolean;
  /** Metal: every FLASH_ATTN_EXT node reserves an F16 copy of its layer's K
   * and V beside its output, whatever the cache type
   * (ggml_backend_metal_buffer_type_get_alloc_size ->
   * ggml_metal_op_flash_attn_ext_extra_kv_f16, "always reserve"). */
  faKvF16?: boolean;
  /** How llama.cpp builds pooled sparse attention (QSA, layout.indexer_pool)
   * on this device.
   * "kv_rows": llama.cpp b13156+ (ggml-org/llama.cpp#33007) where the backend
   * runs flash attention over the selection's K/V row lists (CUDA on NVIDIA
   * Turing or newer) -- the worker asks llama.cpp (shared/pooledAttention.ts). "cuda_mask": CUDA without them (Pascal and older)
   * -- the selection mask, cheaper scoring than on AMD, and the selected cells
   * gathered on the CPU, so a CPU layer's cache is not copied in. Absent: the
   * mask path as measured on Vulkan / ROCm. */
  pooledAttention?: "kv_rows" | "cuda_mask";
  /** The backend cannot use a memory map (integrated GPUs on Vulkan, CUDA and
   * ROCm; not Metal): llama.cpp then loads a lookup table into RAM whole,
   * whatever its size, unless told --lazy-mode on. */
  noMmap?: boolean;
  /** --lazy-mode on: rows are read from the file even without a memory map.
   * Only architectures with row_tables_lazy follow it. */
  lazyOn?: boolean;
}

export interface FitSimPoint {
  verdict: "full" | "partial" | "cpu_only";
  /** -ngl: GPU layers, the output layer counted as one. */
  layers_gpu: number;
  layers_total: number;
  /** Blocks whose routed experts stay on the CPU. */
  overflow_layers: number;
  dev_used_mib: number;
  host_used_mib: number;
  kv_mib: number;
  compute_mib: number;
  /** RAM the per-row lookup table takes (part of host_used_mib): the pages of
   * one micro-batch when its rows are read from the file (rowTablesMinBytes),
   * all of it otherwise. Absent when the model has none. */
  row_tables_mib?: number;
  /** The table's rows are read from the file on the SSD. */
  row_tables_on_ssd?: boolean;
  /** OS file cache the context's rows take: reclaimable, not counted in RAM. */
  row_tables_cache_mib?: number;
  /** Size of the table on disk; absent when it is in a file not given here. */
  row_tables_file_mib?: number;
  /** What the table is, from its shape (TensorLayerBreakdown.row_tables_kind). */
  row_tables_kind?: "ple" | "engram";
  /** The model's files lack its table (TensorLayerBreakdown.row_tables_external). */
  row_tables_external?: boolean;
  /** Size of the MTP head, and whether it is loaded (FitSimInput.mtp; in
   * dev_used_mib / host_used_mib then). Absent when the model has none. */
  mtp_mib?: number;
  mtp_loaded?: boolean;
  /** Weights the placement puts on the GPU that the backend keeps in RAM
   * anyway (FitSimInput.noScaledOnGpu); counted in host_used_mib, not dev_used_mib.
   * Absent when there are none. */
  kept_in_ram_mib?: number;
}

/** How much of the boundary block (the frontmost of the `movedBlocks`) goes
 * to the CPU, as llama.cpp --fit splits it (common/fit.cpp): "gate" moves its
 * ffn_down* tensors, "up" its ffn_gate* + ffn_down*, "attn" every ffn_gate* /
 * ffn_up* / ffn_down* tensor -- dense, shared and routed alike, so "attn" also
 * moves the router and shared experts. Unset: its routed experts only. */
export type BoundarySplit = "gate" | "up" | "attn";

/** A placement: the output layer + the last `blocks` blocks on the GPU
 * (output only when `output`), experts of `movedBlocks` GPU blocks (from the
 * back) on the CPU, the frontmost of them split per `boundary`.
 * `movedBytes` (research scripts only) moves that many more bytes of the next
 * block's experts. */
export interface Placement {
  output: boolean;
  blocks: number;
  movedBlocks: number;
  boundary?: BoundarySplit;
  movedBytes?: number;
}

/** Whether the row carries the per-block ffn group sums a boundary split needs. */
function hasFfnGroups(b: TensorLayerBreakdown): boolean {
  const n = b.dense.length;
  return b.ffn_gate?.length === n && b.ffn_up?.length === n && b.ffn_down?.length === n;
}

/** Bytes of block `i` a boundary split puts on the CPU. */
function boundaryCpuBytes(b: TensorLayerBreakdown, i: number, split: BoundarySplit): number {
  const gate = b.ffn_gate?.[i] ?? 0;
  const up = b.ffn_up?.[i] ?? 0;
  const down = b.ffn_down?.[i] ?? 0;
  return split === "gate" ? down : split === "up" ? gate + down : gate + up + down;
}

function swaCells(window: number, ctx: number): number {
  return Math.min(ctx, Math.ceil((window + UBATCH) / 256) * 256);
}

/** Per-block cache bytes at `ctx`, and which blocks are full attention.
 * Rows without `kinds` spread the totals evenly over the blocks. */
export function blockCaches(
  layout: KvLayout,
  nLayer: number,
  ctx: number,
  bytesK = 2,
  bytesV = 2
): { bytes: number[]; full: boolean[] } {
  if (layout.no_cache) return { bytes: new Array(nLayer).fill(0), full: new Array(nLayer).fill(false) };
  const full = (layout.full_k * bytesK + layout.full_v * bytesV) * ctx;
  const swa = (layout.swa_k * bytesK + layout.swa_v * bytesV) * swaCells(layout.window, ctx);
  const state = layout.state_bytes ?? 0;
  const kinds = layout.kinds && layout.kinds.length === nLayer ? layout.kinds : null;
  if (!kinds) {
    const each = (full + swa + state) / Math.max(1, nLayer);
    return { bytes: new Array(nLayer).fill(each), full: new Array(nLayer).fill(layout.full_k > 0) };
  }
  const count = (c: string) => [...kinds].filter((k) => k === c).length;
  const per: Record<string, number> = {
    f: full / Math.max(1, count("f")),
    s: swa / Math.max(1, count("s")),
    r: state / Math.max(1, count("r")),
    n: 0,
  };
  return { bytes: [...kinds].map((k) => per[k] ?? 0), full: [...kinds].map((k) => k === "f") };
}

type SimModel = {
  n: number;
  budget: number;
  evaluate: (p: Placement) => { devMib: number };
  finish: (p: Placement) => FitSimPoint;
};

// Weight tensors larger than the device's largest buffer never reach it:
// llama.cpp's supports_op check fails (ggml-vulkan: tensor_size_supported vs
// maxBufferSize) and the weight goes to CPU / CPU_REPACK. They leave the
// block's device weights (and so the search) but stay in the RAM total.
// Amazon-Ergo 313 GB on an RX 6600 XT (Vulkan, 2 GiB): 196 544 MiB of q3_K /
// iq2_xxs experts and the output head in RAM, none on ROCm.
function pinLargeTensors(
  b: TensorLayerBreakdown,
  maxTensorMib: number | undefined,
  noTernary = false
): TensorLayerBreakdown {
  const limit = maxTensorMib ? maxTensorMib * MIB : Infinity;
  const pinned = [
    ...(maxTensorMib ? (b.large_tensors ?? []).filter(([, bytes]) => bytes > limit) : []),
    // A ternary tensor that is also large is listed twice; pin it once.
    ...(noTernary ? (b.ternary_tensors ?? []).filter(([, bytes]) => bytes <= limit) : []),
  ];
  if (!pinned.length) return b;
  const dense = [...b.dense];
  const moe = [...b.moe];
  let output = b.output;
  for (const [block, bytes, isMoe] of pinned) {
    if (block === -1) output = Math.max(0, output - bytes);
    else if (block >= 0 && block < dense.length) {
      if (isMoe) moe[block] = Math.max(0, moe[block] - bytes);
      else dense[block] = Math.max(0, dense[block] - bytes);
    }
  }
  return { ...b, dense, moe, output };
}

function buildModel(input: FitSimInput): SimModel | null {
  const { layout, ctx } = input;
  const n = input.nLayer;
  if (n <= 0 || input.breakdown.dense.length !== n || input.breakdown.moe.length !== n) return null;
  // With MTP drafting on, the MTP blocks load as part of the last block.
  const mtpBytes = input.breakdown.mtp ?? 0;
  const withMtp: TensorLayerBreakdown =
    input.mtp && mtpBytes > 0
      ? { ...input.breakdown, dense: input.breakdown.dense.map((x, i) => (i === n - 1 ? x + mtpBytes : x)) }
      : input.breakdown;
  const b = pinLargeTensors(withMtp, input.maxTensorMib, input.noTernaryOnGpu);
  const rowTables = b.row_tables ?? 0;
  // The weights are memory-mapped, so of a lookup table only the rows read
  // reach RAM, whatever its size: the pages of one micro-batch are counted, and
  // the rows read before sit in the OS file cache, which the system can drop at
  // any time (row_tables_cache_mib, not counted). Without a memory map the
  // whole table is loaded. (--load-mode mlock and none load it whole too, up to
  // 4 GiB; the load mode is not known here.)
  const hasRowTables = rowTables > 0 || !!b.row_tables_external;
  const rowTablesWhole = rowTables > 0 && !!input.noMmap && !(input.lazyOn && b.row_tables_lazy);
  const rowTableMib = (rowTablesWhole ? rowTables : rowTablesMinBytes(b)) / MIB;
  const rowTableCacheMib =
    Math.min(rowTables || Infinity, ctx * rowTableTokenRows(b) * ROW_TABLE_CACHE_BYTES_PER_ROW) / MIB;
  const bK = input.bytesK ?? 2;
  const bV = input.bytesV ?? 2;
  const caches = blockCaches(layout, n, ctx, bK, bV);
  // Tied output judged before pinning (a pinned output.weight must not read
  // as tied); a tied copy larger than the device's buffer stays in RAM too.
  // A model that computes no vocabulary logits (embedding, classifier) has no
  // output head, so no tied copy of the embedding goes to the device beside it.
  const headless = !!layout.no_cache && !layout.no_cache_logits && !layout.no_cache_head;
  const tied =
    !headless && hasTiedOutput(withMtp) && !(input.maxTensorMib && (b.max_embed ?? b.embed) > input.maxTensorMib * MIB);
  // The output layer's weights: output.weight, or the tied copy of the token
  // embedding that lands on the GPU beside it.
  const outputBytes = b.output + (tied ? b.embed : 0);
  const outputWeightMib = (tied ? (b.max_embed ?? b.embed) : (b.max_output ?? b.output)) / MIB;
  const pool = layout.indexer_pool ?? 0;
  // Recurrent-only models (Mamba, RWKV) have no attention and no KQ mask.
  const attends = /[fs]/.test(layout.kinds ?? "f");
  const maskMib = attends ? (ctx * UBATCH * 2) / Math.max(1, pool) / MIB : 0;
  // Block weights the GPU cannot run (ternary on CUDA / ROCm) keep every
  // block's matmuls on the CPU, and the KQ mask is allocated there with them:
  // maple-preview TQ1_0 on ROCm b12977 holds 312 MiB of compute at 32k and at
  // 128k (Vulkan, weights on the GPU: 345 / 441), its host compute growing
  // instead. The host total already counts the mask.
  const blockWeightsOnCpu =
    !!input.noTernaryOnGpu && (b.ternary_tensors ?? []).some(([block, , isMoe]) => block >= 0 && !isMoe);
  const devMaskMib = blockWeightsOnCpu ? 0 : maskMib;
  // Pooled sparse attention, mask path: scoring every block for each ubatch
  // token, about 20 bytes per (block, token) -- f32 scores, their sort, the
  // pool mask. Qwen4-35B (kpool 4) at 256k / 384k / 768k / 1M: 640 / 960 /
  // 1920 / 2560 MiB vs llama-fit's 667 / 972 / 1905 / 2521 (Vulkan / ROCm).
  // CUDA on the mask path (MX150, b13171): 580 / 1032 / 2013 MiB at 256k /
  // 512k / 1M, 16 bytes.
  // Row-list path (CUDA, Turing+): one layer's chain is live at a time, the
  // KQ mask beside the logits stays. VX-Qwen4-35B-A3B-KO-Q8_0 (kpool 4) on
  // RTX 3090 / 3080 b13171: 575 / 643 / 990 MiB at 256k / 512k / 1M.
  const kvRows = input.pooledAttention === "kv_rows";
  const cudaMask = input.pooledAttention === "cuda_mask";
  const indexerStageMib =
    pool <= 0
      ? 0
      : kvRows
        ? ((ctx / pool) * (UBATCH * KV_ROWS_BYTES_PER_ENTRY + KV_ROWS_KEY_BYTES)) / MIB + KV_ROWS_BASE_MIB
        : (ctx * UBATCH * (cudaMask ? CUDA_MASK_INDEXER_BYTES_PER_PAIR : INDEXER_BYTES_PER_PAIR)) / pool / MIB;
  // Lightning indexer (DSA family): mask + index scores per (cell, token),
  // plus the measured base of the architecture (shared/gguf.ts).
  const lightningStageMib = layout.indexer_bpp
    ? (ctx * UBATCH * layout.indexer_bpp) / MIB + (layout.indexer_base ?? 0)
    : 0;
  const logitsMib = (layout.vocab ? (layout.vocab * UBATCH * 4) / MIB : 0) + LOGITS_SCRATCH_MIB;
  const fullMaxElems =
    layout.full_max ?? (layout.full_k + layout.full_v) / Math.max(1, caches.full.filter(Boolean).length);
  const fullMaxBytes = fullMaxElems * Math.max(bK, bV);
  const fullF16Bytes = fullMaxElems * 2;
  // What the experts stage copies in: the largest expert tensor, or on rows
  // read before max_moe existed, the whole block's experts.
  const expertCopyMib =
    b.max_moe != null && b.max_moe > 0 ? b.max_moe / MIB + EXPERT_COPY_SCRATCH_MIB : Math.max(0, ...b.moe) / MIB;
  const moeModel = b.moe.some((x) => x > 0);
  const hybridMoe = moeModel && (layout.kinds ?? "").includes("r");
  const totalWeights =
    withMtp.dense.reduce((a, x) => a + x, 0) +
    withMtp.moe.reduce((a, x) => a + x, 0) +
    withMtp.embed +
    withMtp.output +
    withMtp.other;
  const totalCacheMib = caches.bytes.reduce((a, x) => a + x, 0) / MIB;
  const budget = input.freeMib - input.marginMib;

  const computeMib = (p: Placement): number => {
    const from = n - p.blocks;
    if (layout.no_cache) {
      const base =
        layout.no_cache_logits && layout.vocab
          ? (UBATCH * layout.vocab * 4) / MIB + NO_CACHE_LOGITS_SCRATCH_MIB
          : NO_CACHE_COMPUTE_MIB;
      return base + (p.output ? 0 : outputWeightMib);
    }
    const attentionScratch = Math.min(ATTENTION_SCRATCH_MIB, (logitsMib - LOGITS_SCRATCH_MIB) / 2);
    // The KQ mask lives beside the logits for the whole graph: llama-fit-params
    // b12977 over 830 models shows compute = logits + mask + 4..40 MiB at every
    // context (Gemma-4 26B: 599 / 663 / 791 MiB at 64k / 128k / 256k).
    // Once the mask is at least as large as the logits, the allocator puts the
    // logits into the mask's freed chunk instead of beside it (lfm3, plamo3,
    // minicpm5_moe at 256k: compute = mask + 65..128 MiB, not mask + logits).
    const logitsStage = p.output ? logitsMib : logitsMib + outputWeightMib;
    const logitsReuseMask = logitsMib - LOGITS_SCRATCH_MIB <= devMaskMib;
    let stage = Math.max(
      indexerStageMib,
      lightningStageMib,
      devMaskMib +
        (logitsReuseMask
          ? Math.max(attentionScratch, logitsStage - logitsMib + LOGITS_SCRATCH_MIB)
          : Math.max(logitsStage, attentionScratch))
    );
    // Metal: the largest full-attention layer on the GPU holds an F16 copy of
    // its K and V for the whole context beside the mask (see faKvF16).
    if (input.faKvF16 && devMaskMib > 0 && caches.full.some((f, i) => f && i >= from)) {
      stage = Math.max(
        stage,
        devMaskMib + (ctx * fullF16Bytes) / MIB + Math.min(FA_KV_F16_SCRATCH_MIB, attentionScratch)
      );
    }
    const cpuFull = caches.full.reduce((a, f, i) => a + (f && i < from ? 1 : 0), 0);
    // CUDA's mask path selects the pooled cells on the CPU (indexer_sel in
    // src/models/qwen4exp.cpp), so no CPU layer's cache is copied to the
    // device: AGofficial/Qwen4-9b-Preview at 256k, -ngl 1 on MX150: 535 MiB
    // of compute, not the copied cache's 1088.
    const noCpuCopy = cudaMask && pool > 0 && !layout.indexer_bpp;
    if (cpuFull > 0 && !noCpuCopy) {
      // In a hybrid MoE model (recurrent layers between the attention ones)
      // two full-attention layers on the CPU keep two cache copies live at
      // once; with only one there is one copy, half the bytes (qwen35moe 35B
      // at 262k on ROCm: 809 MiB with one such layer on the CPU, 1065 with
      // two or more). Dense hybrids (qwen35) and Gemma-4's SWA/full mix keep
      // the full size for one layer.
      // MLA caches one latent per token as K only (no V tensor); the CPU
      // layers' attention copies it twice, as K and as the V view (GLM-4.7-
      // Flash at -ngl 20 on ROCm: 380 / 484 / 588 / 712 MiB of compute at
      // 96k / 128k / 160k / 198k = 2 x 1152 + 1024 B per token + 68 MiB).
      const mla = !layout.full_v && layout.full_k > 0 && !layout.indexer_bpp && !(layout.kinds ?? "").includes("r");
      const copyBytes = mla ? 2 * fullMaxBytes : hybridMoe && cpuFull === 1 ? fullMaxBytes / 2 : fullMaxBytes;
      const perToken = copyBytes + UBATCH * 2 + (hybridMoe ? MOE_CPU_CACHE_EXTRA_BYTES : 0);
      const cpuCacheMib = (ctx * perToken) / MIB + CPU_CACHE_SCRATCH_MIB;
      // A lightning indexer's scores and the copied cache are live together:
      // GLM-5.3-Flash at 512k with every block on the CPU: 2 695 MiB vs
      // 1 491 at full offload; Hy4-flash 3 100 vs 1 877, Kimi-K3.1 4 076 vs
      // 2 870 -- the difference is the copied latent + mask per token.
      stage = Math.max(
        stage,
        lightningStageMib > 0 ? lightningStageMib + cpuCacheMib - CPU_CACHE_SCRATCH_MIB : cpuCacheMib
      );
    }
    // Expert tensors on the CPU are copied in one at a time for prompt
    // processing, whether their block's attention is on the GPU (moved
    // experts) or the whole block is on the CPU (-ngl short of all): GLM-5.3
    // at -ngl 24 reserves 2305 MiB and DeepSeek-V4.1 at -ngl 21 1068 MiB of
    // compute (llama-fit-params b12977), the size of one expert tensor.
    // Dense blocks on the CPU: prompt processing runs their matmuls on the GPU
    // from copied weights, holding two FFN weights and the f32 FFN
    // activations (up, then activated) at once. Apertus-70B at -ngl 8 / 16k:
    // 664 MiB; 189 + 276 MiB of weights + 2 x 512 x 43008 x 4 B + mask.
    if (!moeModel && from > 0 && b.ffn_pair_max && b.ffn_rows) {
      stage = Math.max(stage, devMaskMib + b.ffn_pair_max / MIB + (2 * UBATCH * b.ffn_rows * 4) / MIB);
    }
    if (p.movedBlocks > 0 || (p.movedBytes ?? 0) > 0 || (moeModel && b.moe.some((x, i) => x > 0 && i < from)))
      stage = Math.max(stage, expertCopyMib + devMaskMib);
    return stage;
  };

  const evaluate = (p: Placement) => {
    const from = n - p.blocks;
    let weights = p.output ? outputBytes : 0;
    let cache = 0;
    for (let i = from; i < n; i++) {
      weights += b.dense[i] + b.moe[i];
      cache += caches.bytes[i];
    }
    for (let i = n - p.movedBlocks; i < n; i++) weights -= b.moe[i];
    weights -= p.movedBytes ?? 0;
    if (p.boundary && p.movedBlocks > 0) {
      const i = n - p.movedBlocks;
      weights += b.moe[i] - boundaryCpuBytes(b, i, p.boundary);
    }
    // Scaled weights the placement puts on the GPU but the backend keeps in
    // RAM. A block's experts on the GPU are all of them, none (moved), or
    // what a boundary split leaves; the scaled share is taken in proportion.
    let kept = 0;
    if (input.noScaledOnGpu) {
      const moveFrom = n - p.movedBlocks;
      for (let i = from; i < n; i++) {
        kept += Math.min(b.scaled_dense?.[i] ?? 0, b.dense[i]);
        const scaled = Math.min(b.scaled_moe?.[i] ?? 0, b.moe[i]);
        if (scaled <= 0 || b.moe[i] <= 0) continue;
        let onGpu = i < moveFrom ? b.moe[i] : 0;
        if (p.boundary && p.movedBlocks > 0 && i === moveFrom) onGpu = b.moe[i] - boundaryCpuBytes(b, i, p.boundary);
        kept += scaled * Math.max(0, Math.min(1, onGpu / b.moe[i]));
      }
      if (p.output) kept += b.scaled_output ?? 0;
      kept = Math.min(kept, weights);
      weights -= kept;
    }
    const compute = computeMib(p);
    return { devMib: weights / MIB + cache / MIB + compute, weights, cacheMib: cache / MIB, compute, kept };
  };

  const finish = (p: Placement): FitSimPoint => {
    const ev = evaluate(p);
    // Everything not on the device; the tied embedding keeps its input copy in
    // RAM, so its device copy is extra.
    const hostWeights = totalWeights - ev.weights + (p.output && tied ? b.embed : 0);
    const layersGpu = p.blocks + (p.output ? 1 : 0);
    const overflow = p.movedBlocks + ((p.movedBytes ?? 0) > 0 ? 1 : 0);
    return {
      verdict: layersGpu === 0 ? "cpu_only" : layersGpu === n + 1 && overflow === 0 ? "full" : "partial",
      layers_gpu: layersGpu,
      layers_total: n + 1,
      overflow_layers: overflow,
      dev_used_mib: Math.round(ev.devMib),
      host_used_mib: Math.round(
        hostWeights / MIB +
          rowTableMib +
          (totalCacheMib - ev.cacheMib) +
          (layout.no_cache ? 0 : maskMib) +
          HOST_COMPUTE_MIB
      ),
      kv_mib: Math.round(totalCacheMib),
      compute_mib: Math.round(ev.compute),
      ...(hasRowTables
        ? {
            row_tables_mib: Math.round(rowTableMib),
            ...(rowTables > 0 ? { row_tables_file_mib: Math.round(rowTables / MIB) } : {}),
            ...(rowTablesWhole ? {} : { row_tables_on_ssd: true, row_tables_cache_mib: Math.round(rowTableCacheMib) }),
            ...(b.row_tables_kind ? { row_tables_kind: b.row_tables_kind } : {}),
            ...(b.row_tables_external ? { row_tables_external: true } : {}),
          }
        : {}),
      ...(mtpBytes > 0 ? { mtp_mib: Math.round(mtpBytes / MIB), mtp_loaded: !!input.mtp } : {}),
      ...(ev.kept > 0 ? { kept_in_ram_mib: Math.round(ev.kept / MIB) } : {}),
    };
  };

  return { n, budget, evaluate, finish };
}

export function simulateFit(input: FitSimInput): FitSimPoint | null {
  const m = buildModel(input);
  if (!m) return null;
  const { n, budget, evaluate, finish } = m;
  const b = input.breakdown;
  const fits = (p: Placement) => evaluate(p).devMib <= budget;
  // -ngl k: the output layer once k >= 1, then k - 1 blocks.
  const plain = (k: number, movedBlocks = 0): Placement => ({
    output: k >= 1,
    blocks: Math.max(0, Math.min(n, k - 1)),
    movedBlocks: Math.min(movedBlocks, Math.max(0, k - 1)),
  });

  if (input.mode === "plain") {
    for (let k = n + 1; k >= 0; k--) if (fits(plain(k))) return finish(plain(k));
    return finish(plain(0));
  }

  const all = plain(n + 1);
  if (fits(all)) return finish(all);

  const hasMoe = b.moe.some((x) => x > 0);
  if (hasMoe) {
    // Every block on the GPU, routed experts moved from the back one whole
    // block at a time. Then fit's "one more layer" step on the boundary block
    // (the frontmost moved one): try keeping its up tensors on the GPU ("up"),
    // and if that fits its gate tensors too ("gate"); when "up" does not fit,
    // it tries "attn", which moves that block's whole FFN, router and shared
    // experts included. Those tries need used < budget, not <=.
    //
    // Fit never moves the experts of the front-most GPU block: it lays layers
    // out with the output layer as the LAST index (n), so the override it
    // writes for "the output layer" is blk.<n>, a block that does not exist,
    // and the one it means to keep whole is the front block instead (seen in
    // b12058's -ot: a 32-block Mixnu ends with blk\.32\.ffn_...=CPU). The same
    // shift is why its "(K overflowing)" counts one more than the blocks it
    // moves; overflow_layers here counts real blocks.
    const below = (p: Placement) => evaluate(p).devMib < budget;
    for (let moved = 0; moved <= n - 1; moved++) {
      const p = { ...all, movedBlocks: moved };
      if (!fits(p)) continue;
      if (moved === 0 || !hasFfnGroups(b)) return finish(p);
      const up: Placement = { ...p, boundary: "up" };
      if (below(up)) {
        const gate: Placement = { ...p, boundary: "gate" };
        return finish(below(gate) ? gate : up);
      }
      const attn: Placement = { ...p, boundary: "attn" };
      return finish(below(attn) ? attn : p);
    }
    // Dense-only: drop blocks, every GPU block's experts on the CPU but the
    // front-most one's (see above).
    for (let k = n; k >= 1; k--) {
      const p = plain(k, Math.max(0, k - 2));
      if (fits(p)) return finish(p);
    }
    return finish(plain(0));
  }

  for (let k = n; k >= 1; k--) if (fits(plain(k))) return finish(plain(k));
  return finish(plain(0));
}

/** The memory picture of one fixed placement (no search) -- what
 * llama-fit-params reports for an explicit -ngl / -ncmoe. */
export function simulateFitAt(
  input: Omit<FitSimInput, "freeMib" | "marginMib" | "mode">,
  p: Placement
): FitSimPoint | null {
  const m = buildModel({ ...input, freeMib: 0, marginMib: 0 });
  return m ? m.finish(p) : null;
}
