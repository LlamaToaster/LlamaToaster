// Which layers keep a context cache and how big each is, worked out from the header the way llama.cpp does it.

import type { KvLayout } from "./vramEstimate.js";
import { isPlausibleLayerCount } from "./ggufReader.js";

// Hybrid attention/recurrent architectures whose llama.cpp loader marks
// layer i recurrent unless (i + 1) % full_attention_interval == 0, defaulting
// the interval to 4 when the key is absent (src/llama-model.cpp).
const INTERVAL_HYBRID_ARCHES = new Set(["qwen3next", "qwen35", "qwen35moe"]);

// Global:local interleave llama.cpp's own loader uses for an architecture
// whose GGUF carries no `sliding_window_pattern` key: the default argument of
// each model's load_swa_pattern(ml, period, dense_first) call (llama.cpp b12977,
// src/models/*.cpp). period N: layer il is SWA when il % N < N - 1 (the last of
// every N is full); dense_first: the first of every N is full. Without this
// entry the walk falls back to Gemma-3's period 6 -- gpt-oss (period 2) was
// sized at a third of its real cache (1554 vs 542 MiB at 64k).
const DEFAULT_SWA_PATTERN: Record<string, { period: number; denseFirst?: boolean }> = {
  gemma2: { period: 2 },
  "gpt-oss": { period: 2 },
  gemma3: { period: 6 },
  "gemma-embedding": { period: 6 },
  "gemma-embedding2": { period: 6 },
  gemma3n: { period: 5 },
  ricursive: { period: 5 },
  plamo3: { period: 8 },
  afmoe: { period: 4 },
  cohere2: { period: 4 },
  ergo: { period: 4 },
  "exaone-moe": { period: 4 },
  exaone4: { period: 4 },
  limite: { period: 4 },
  llama4: { period: 4 },
  mellum: { period: 4 },
  "muse-glimmer": { period: 4 },
  olmo2: { period: 4 },
  cohere2moe: { period: 4, denseFirst: true },
  laguna: { period: 4, denseFirst: true },
  smallthinker: { period: 4, denseFirst: true },
  "modern-bert": { period: 3, denseFirst: true },
};

// Architectures whose loader ignores the header's sliding window and caches
// every layer in full: phi3 logs "Phi SWA is currently disabled" and sets
// LLAMA_SWA_TYPE_NONE, so Phi-3-mini/medium-4k (sliding_window 2047) hold 32 or
// 40 full-context layers. Confirmed against llama-fit-params KV sizes.
const NO_SWA_ARCHES = new Set(["phi3"]);

// Per-layer walk mirroring llama.cpp's own KV-cache allocation:
// - a layer with n_head_kv == 0, or marked recurrent by the interval rule,
//   has no KV cache (recurrent state is small and fixed; not counted);
// - layers at index >= n_layer - shared_kv_layers reuse an earlier layer's
//   cache (Gemma-3n/4);
// - NextN/MTP blocks counted in block_count get no KV in normal runs;
// - SWA layers come from the per-layer flag array, else the scalar period
//   (llama.cpp set_swa_pattern: il % N < N - 1 is SWA), else -- when only a
//   window is declared -- the period-6 fallback the rest of the estimator
//   uses.
// Null when head counts or head dims can't be resolved.
export interface KvHeaderInputs {
  architecture: string;
  nLayer: number;
  nextnLayers: number;
  headCountKv: number[] | null;
  keyLength: number[] | null;
  valueLength: number[] | null;
  keyLengthSwa: number | null;
  valueLengthSwa: number | null;
  nEmbd: number | null;
  nHead: number | null;
  slidingWindow: number | null;
  swaPatternScalar: number | null;
  swaPatternArray: number[] | null;
  sharedKvLayers: number;
  /** <arch>.attention.recurrent_layers: per-layer flags, 1 = recurrent.
   * Overrides full_attention_interval when present (llama.cpp does). */
  recurrentLayers?: number[] | null;
  /** llama.cpp allocates no KV and no recurrent state for this model
   * (NO_MEMORY_ARCHES, a non-causal LFM2 with decision layers, or a non-causal LFM3). */
  noCache?: boolean;
  /** A cacheless model that still computes full-vocabulary logits for the
   * whole ubatch (LFM3's decision graph scores over the tied embedding). */
  noCacheLogits?: boolean;
  fullAttentionInterval: number | null;
  ssmConvKernel?: number | null;
  ssmInnerSize?: number | null;
  ssmStateSize?: number | null;
  ssmGroupCount?: number | null;
  vocab?: number | null;
  /** <arch>.vocab_size_out: a head narrower than the vocabulary (Apertus). */
  vocabOut?: number | null;
  /** <arch>.attention.indexer.key_length: a sparse-attention indexer (DSA /
   * QSA) keeps one key of this width per token and attention layer, beside
   * the main K/V. */
  indexerKeyLength?: number | null;
  /** <arch>.attention.compress_ratios: any non-zero entry means a pooled
   * indexer, whose cached row holds the raw and the pooled key (2 x width). */
  compressRatios?: number[] | null;
  /** <arch>.attention.indexer.types: per layer, 1 where the indexer is
   * "full" and caches its own keys (GLM-5.2+); other layers reuse them. */
  indexerTypes?: number[] | null;
  /** <arch>.attention.indexer.kpool: a pooled indexer caches the inputs of
   * its pooled key instead of the key (hy_v4_flash, glm5-next). */
  indexerKpool?: number | null;
  /** key_length_mla and value_length_mla both set: llama.cpp caches the
   * compressed latent as K only (no V cache; V is a view of K). */
  mla?: boolean;
  /** <arch>.context_length (GLM-DSA picks its indexer default from it). */
  trainedCtx?: number | null;
  /** <arch>.attention.kv_source_layers: the layers that own a compressed
   * cache (DeepSeek-V4.1 shares each with the layers after it). */
  kvSourceLayers?: number[] | null;
  /** <arch>.attention.kv_source_map: per layer, the layer whose cache it
   *  reads. A layer that names another one owns none (Mistral Large 4). */
  kvSourceMap?: number[] | null;
  /** <arch>.loop.start / .loop.end / .loop.count: blocks [start, end) run
   * count times, each pass with its own cache slots. */
  loopStart?: number | null;
  loopEnd?: number | null;
  loopCount?: number | null;
  /** <arch>.num_loops: every block runs this many times. */
  numLoops?: number | null;
}

// What one transformer block holds in the context cache: "full" and "swa"
// layers cache kElems + vElems values per token (the window for swa),
// "recurrent" layers a fixed stateBytes, "none" layers (shared-KV or MTP
// blocks) nothing.
export interface KvLayerEntry {
  kind: "full" | "swa" | "recurrent" | "none";
  kElems: number;
  vElems: number;
  stateBytes: number;
  /** Of kElems, the sparse-attention indexer's key: cached, but not copied
   * into the compute buffer when the layer sits on the CPU. */
  indexerElems?: number;
}

// Per-block walk behind buildKvLayout, kept separate so a fit simulation can
// ask which blocks' caches land on the GPU. Null when head counts or head
// dims can't be resolved.
export function kvLayerWalk(h: KvHeaderInputs): KvLayerEntry[] | null {
  if (!h.headCountKv || h.headCountKv.length === 0) return null;
  if (!isPlausibleLayerCount(h.nLayer)) return null;
  if (DSV4_MEMORY_ARCHES.has(h.architecture) && h.compressRatios && h.compressRatios.length > 0)
    return dsv4LayerWalk(h);
  const at = (arr: number[] | null, i: number): number | null =>
    arr == null || arr.length === 0 ? null : arr.length === 1 ? arr[0] : (arr[i] ?? null);
  const fallbackDim = h.nEmbd != null && h.nHead != null && h.nHead > 0 ? h.nEmbd / h.nHead : null;
  const window =
    h.slidingWindow != null && h.slidingWindow > 0 && !NO_SWA_ARCHES.has(h.architecture) ? h.slidingWindow : 0;
  const interval =
    h.fullAttentionInterval != null && h.fullAttentionInterval > 0
      ? h.fullAttentionInterval
      : INTERVAL_HYBRID_ARCHES.has(h.architecture)
        ? 4
        : null;
  const kvLayers = Math.max(0, h.nLayer - Math.max(0, h.nextnLayers) - Math.max(0, h.sharedKvLayers));
  // Per recurrent layer, f32 (llama.cpp hparams n_embd_r / n_embd_s):
  //   R = (d_conv - 1) * (d_inner + 2 * n_group * d_state), S = d_state * d_inner
  const dInner = h.ssmInnerSize ?? 0;
  const dState = h.ssmStateSize ?? 0;
  const perRecurrentLayer =
    dInner > 0 && dState > 0
      ? (Math.max(0, (h.ssmConvKernel ?? 0) - 1) * (dInner + 2 * (h.ssmGroupCount ?? 0) * dState) + dState * dInner) * 4
      : 0;
  // Indexer cache row, in key widths: the raw and the pooled key with
  // compress_ratios (Qwen4); value + gate for a k-pool indexer in
  // llama_kv_cache_dsa (hy_v4_flash: 256 of a 128 key), indexer_kpool_row = 3
  // in llama_memory_hybrid_idx, the recurrent hybrids (glm5-next: 384).
  const hybrid = (h.headCountKv ?? []).some((x) => x === 0) || (h.recurrentLayers ?? []).some((x) => x !== 0);
  // MiniMax Sparse Attention (llama_kv_cache_msa) keeps a K and a V for its
  // indexer head (b13171: 3 840 + 3 840 MiB at 256k over 60 layers).
  const indexerRow =
    h.compressRatios?.some((r) => r > 0) || h.architecture === "minimax-m3"
      ? 2
      : (h.indexerKpool ?? 0) > 0
        ? hybrid
          ? 3
          : 2
        : 1;
  const out: KvLayerEntry[] = [];
  for (let il = 0; il < h.nLayer; il++) {
    if (il >= kvLayers) {
      out.push({ kind: "none", kElems: 0, vElems: 0, stateBytes: 0 });
      continue;
    }
    const heads = at(h.headCountKv, il);
    const flagged = h.recurrentLayers && h.recurrentLayers.length > il ? h.recurrentLayers[il] !== 0 : null;
    const recurrent = (flagged ?? (interval != null && (il + 1) % interval !== 0)) || heads === 0;
    if (recurrent) {
      out.push({ kind: "recurrent", kElems: 0, vElems: 0, stateBytes: perRecurrentLayer });
      continue;
    }
    if (heads == null) return null;
    let isSwa = false;
    if (window > 0) {
      if (h.swaPatternArray && h.swaPatternArray.length > 0) isSwa = (h.swaPatternArray[il] ?? 0) !== 0;
      else {
        const def = DEFAULT_SWA_PATTERN[h.architecture];
        const period = h.swaPatternScalar != null && h.swaPatternScalar > 0 ? h.swaPatternScalar : (def?.period ?? 6);
        isSwa = def?.denseFirst ? il % period !== 0 : il % period < period - 1;
      }
    }
    const dK = (isSwa ? h.keyLengthSwa : null) ?? at(h.keyLength, il) ?? fallbackDim;
    const dV = (isSwa ? h.valueLengthSwa : null) ?? at(h.valueLength, il) ?? dK;
    if (dK == null || dV == null) return null;
    // The indexer caches one key per token for each full-attention layer
    // (llama_kv_cache_dsa / llama_memory_hybrid_idx: a single key head).
    const indexerHere = !isSwa && !!h.indexerKeyLength && indexerFull(h, il);
    const indexerK = indexerHere ? h.indexerKeyLength! * indexerRow : 0;
    // MLA (key_length_mla + value_length_mla): the cache holds the latent as
    // K only; llama_kv_cache allocates no V tensor (has_v = !is_mla).
    if ((h.kvSourceMap?.[il] ?? il) !== il) {
      // Reads another layer's cache; a full indexer still has its own.
      out.push(
        indexerK
          ? { kind: "full", kElems: indexerK, vElems: 0, stateBytes: 0, indexerElems: indexerK }
          : { kind: "none", kElems: 0, vElems: 0, stateBytes: 0 }
      );
      continue;
    }
    out.push({
      kind: isSwa ? "swa" : "full",
      kElems: heads * dK + indexerK,
      vElems: h.mla ? 0 : heads * dV,
      stateBytes: 0,
      ...(indexerK ? { indexerElems: indexerK } : {}),
    });
  }
  // Looped blocks get a cache slot per pass (llama.cpp expands n_layer_all):
  // their cache counts once per pass, on the block's own device.
  const passes = (il: number): number => {
    if (h.numLoops != null && h.numLoops > 1) return h.numLoops;
    if (
      h.loopCount != null &&
      h.loopCount > 1 &&
      h.loopStart != null &&
      h.loopEnd != null &&
      il >= h.loopStart &&
      il < h.loopEnd
    )
      return h.loopCount;
    return 1;
  };
  return out.map((e, il) => {
    const k = passes(il);
    return k === 1
      ? e
      : {
          ...e,
          kElems: e.kElems * k,
          vElems: e.vElems * k,
          stateBytes: e.stateBytes * k,
          ...(e.indexerElems ? { indexerElems: e.indexerElems * k } : {}),
        };
  });
}

// Whether layer il's indexer owns a key cache: indexer.types when present
// (the others reuse a full layer's selection), else every layer -- except
// GLM-DSA from 5.2 on, which defaults to 1-1-then-every-4th.
function indexerFull(h: KvHeaderInputs, il: number): boolean {
  if (h.indexerTypes && h.indexerTypes.length > 0)
    return (h.indexerTypes[il] ?? h.indexerTypes[h.indexerTypes.length - 1]) !== 0;
  if (h.architecture !== "glm-dsa" || (h.trainedCtx ?? 0) < 1048576) return true;
  return il < 2 || (il - 2) % 4 === 0;
}

// Architectures llama_model::create_memory gives llama_kv_cache_dsv4 (b12977):
// every layer keeps a sliding window of single-head keys, and the layers that
// own a compressed cache keep one row per `ratio` tokens.
const DSV4_MEMORY_ARCHES = new Set(["deepseek4", "deepseek41"]);

// llama_kv_cache_dsv4, per layer: an owner of a compressed cache (a layer in
// kv_source_layers, or with no such key every layer with a non-zero
// compress ratio) caches width / ratio values per token -- width is the key,
// plus the indexer key stored beside it on V4.1 or kept in its own cache on
// V4 (CSA layers only) -- counted as a full-context layer; every other layer
// caches one key head per token of the window. 830 MiB at 256k on
// DeepSeek-V4.1-Flash (30 window + 480 CSA + 320 HCA), where the per-layer
// MLA walk gave 3 123.
function dsv4LayerWalk(h: KvHeaderInputs): KvLayerEntry[] | null {
  const dK = h.keyLength?.[h.keyLength.length - 1] ?? null;
  if (dK == null) return null;
  const ratios = h.compressRatios ?? [];
  const owners = h.kvSourceLayers && h.kvSourceLayers.length > 0 ? new Set(h.kvSourceLayers) : null;
  const idx = h.indexerKeyLength ?? 0;
  const v41 = owners != null;
  const kvLayers = Math.max(0, h.nLayer - Math.max(0, h.nextnLayers));
  const out: KvLayerEntry[] = [];
  for (let il = 0; il < h.nLayer; il++) {
    const r = ratios[il] ?? 0;
    if (il >= kvLayers) out.push({ kind: "none", kElems: 0, vElems: 0, stateBytes: 0 });
    else if (r > 0 && (owners ? owners.has(il) : true)) {
      const width = v41 ? dK + idx : dK + (r === Math.min(...ratios.filter((x) => x > 0)) ? idx : 0);
      out.push({ kind: "full", kElems: width / r, vElems: 0, stateBytes: 0 });
    } else out.push({ kind: "swa", kElems: dK, vElems: 0, stateBytes: 0 });
  }
  return out;
}

export function buildKvLayout(h: KvHeaderInputs): KvLayout | null {
  const walk = kvLayerWalk(h);
  if (!walk) return null;
  const window = h.slidingWindow != null && h.slidingWindow > 0 ? h.slidingWindow : 0;
  const out: KvLayout = { full_k: 0, full_v: 0, swa_k: 0, swa_v: 0, window };
  let stateBytes = 0;
  let fullMax = 0;
  for (const e of walk) {
    if (e.kind === "full") {
      out.full_k += e.kElems;
      out.full_v += e.vElems;
      fullMax = Math.max(fullMax, e.kElems + e.vElems - (e.indexerElems ?? 0));
    } else if (e.kind === "swa") {
      out.swa_k += e.kElems;
      out.swa_v += e.vElems;
    } else stateBytes += e.stateBytes;
  }
  if (out.swa_k === 0) out.window = 0;
  if (stateBytes > 0) out.state_bytes = stateBytes;
  if (h.vocab != null && h.vocab > 0) out.vocab = h.vocab;
  // A narrower head is padded back to the vocabulary with ggml_concat
  // (src/models/apertus.cpp): the head's logits, the padding and the result
  // are live at once -- 2 x vocab rows of logits (Apertus-Nash-8B: 1 138 MiB
  // of compute at 64k, 266 752-token vocabulary, 131 072-row head).
  // qwen3tts pads its head the same way (REPEAT + CONCAT to the vocabulary,
  // llama.cpp b13171: 615 MiB of compute at 155 008 tokens).
  if (out.vocab && ((h.vocabOut != null && h.vocabOut > 0 && h.vocabOut < out.vocab) || h.architecture === "qwen3tts"))
    out.vocab *= 2;
  if (h.noCache) out.no_cache = true;
  if (h.noCache && h.noCacheLogits) out.no_cache_logits = true;
  if (h.noCache && h.architecture === "gemma-embedding") out.no_cache_head = true;
  out.kinds = walk
    .map((e) => (e.kind === "full" ? "f" : e.kind === "swa" ? "s" : e.kind === "recurrent" ? "r" : "n"))
    .join("");
  out.full_max = fullMax;
  const pools = (h.compressRatios ?? []).filter((r) => r > 0);
  if ((h.indexerKeyLength ?? 0) > 0 && pools.length > 0 && !DSV4_MEMORY_ARCHES.has(h.architecture))
    out.indexer_pool = Math.min(...pools);
  const lightning = SPARSE_INDEXER_STAGE[h.architecture];
  if (lightning) {
    out.indexer_bpp = lightning[0];
    out.indexer_base = lightning[1];
  }
  return out;
}

// Sparse-attention (lightning indexer) graphs score every cached token for
// each ubatch token: at full offload the compute buffer is
// bytes x ctx x ubatch + base MiB -- the f16 mask plus the f32 index scores
// and, for some, a second f32 copy for the top-k. Fitted on llama-fit-params
// b12977 compute at 512k and 1M context (every model of an architecture
// agrees to a few MiB).
const SPARSE_INDEXER_STAGE: Record<string, [bytes: number, baseMib: number]> = {
  deepseek32: [6, 368],
  "mistral-large4": [6, 345],
  hy_v4: [6, 264],
  inkling2: [6, 348],
  inkling2_loop: [6, 250],
  "glm5-next": [5.56, 67],
  hy_v4_flash: [7.05, 78],
  "glm-dsa": [10, 224],
  "kimi-k31": [10, 310],
  deepseek4: [3.5, 0],
  deepseek41: [15, 13],
};

// Architectures llama_model::create_memory gives no memory at all (b11609,
// src/llama-model.cpp): encoders, embedding models, diffusion LMs and the
// Clef classifier. Pooling or non-causal attention alone does not mean this --
// Qwen3-VL-Embedding and the LFM2.5 encoders keep a KV cache.
export const NO_MEMORY_ARCHES = new Set([
  "bert",
  "jina-bert-v2",
  "jina-bert-v3",
  "nomic-bert",
  "nomic-bert-moe",
  "neo-bert",
  "eurobert",
  "wavtokenizer-dec",
  "modern-bert",
  "gemma-embedding",
  "gemma-embedding2",
  "dream",
  "llada",
  "llada-moe",
  "rnd1",
  "clef",
]);

/** llama_model::create_memory returns no memory: NO_MEMORY_ARCHES, a non-causal
 * LFM2 with decision layers, and any non-causal LFM3 (its decision graph reads
 * the whole prompt in one batch and keeps nothing). */
export function keepsNoMemory(architecture: string, causal: boolean | undefined, decisionBlocks: number): boolean {
  if (NO_MEMORY_ARCHES.has(architecture)) return true;
  if (causal !== false) return false;
  return architecture === "lfm3" || (architecture === "lfm2" && decisionBlocks > 0);
}
