// How much memory the context cache takes, from a model's per-layer layout or from its plain geometry.

// Which layers really keep a per-token KV cache, and how big each is, read
// from the GGUF header (shared/gguf.ts buildKvLayout). The single-scalar
// geometry below (nLayer * nHeadKv * dims) charges every layer a
// full-context cache, which overstates hybrid models (Qwen3.5+: only every
// full_attention_interval-th layer is attention, the rest are recurrent with
// a small fixed state) and sliding-window ones (Gemma: most layers only
// cache the window) several times over.
//
// Element counts per token, summed over layers: *_k = sum(n_head_kv * dK),
// *_v = sum(n_head_kv * dV). Multiply by the cache type's bytes per element.
export interface KvLayout {
  // Layers caching the whole context.
  full_k: number;
  full_v: number;
  // Sliding-window layers -- cache at most ~window tokens.
  swa_k: number;
  swa_v: number;
  // attention.sliding_window; 0 when there are no SWA layers.
  window: number;
  // Recurrent (SSM / gated-delta) layers' fixed state per sequence, bytes,
  // always f32 -- llama.cpp's llama_memory_recurrent R + S. Independent of
  // context. Absent/0 for pure-attention models.
  state_bytes?: number;
  // Vocabulary size (tokenizer.ggml.tokens length): the logits tensor
  // (n_vocab x n_ubatch x f32) is most of llama.cpp's compute buffer.
  vocab?: number;
  // One letter per block, in order: "f" full attention, "s" sliding window,
  // "r" recurrent, "n" no cache (shared-KV / MTP blocks) -- where each block's
  // cache lives once layers are split between GPU and CPU
  // (shared/fitSimulate.ts). Absent on rows read before it existed.
  kinds?: string;
  // K + V elements per token of the largest full-attention layer: with that
  // layer on the CPU, its cache is copied into the GPU's compute buffer.
  full_max?: number;
  // Pooled sparse attention (an indexer with compress_ratios): the attention
  // reads only the selected blocks, so its mask covers ctx / indexer_pool
  // cells, and the indexer's block scores are the context-dependent stage.
  indexer_pool?: number;
  // Lightning-indexer graphs (DSA family): compute-buffer bytes per
  // (context cell, ubatch token), mask included (shared/gguf.ts).
  indexer_bpp?: number;
  indexer_base?: number;
  // No per-token cache at all (non-causal / embedding / classifier models):
  // llama.cpp allocates neither KV nor recurrent state, and computes no
  // full-vocabulary logits.
  no_cache?: boolean;
  // A cacheless model that still computes full-vocabulary logits for one
  // ubatch (LFM3's non-causal decision graph).
  no_cache_logits?: boolean;
  // A cacheless model that computes no logits but still loads its tied output
  // head on the GPU (gemma-embedding: llama.cpp b13171 puts the 204 MiB
  // embedding copy beside the blocks).
  no_cache_head?: boolean;
}

// llama.cpp's default n_ubatch -- the logits buffer is sized for one ubatch.
const DEFAULT_UBATCH = 512;
// Graph scratch on top of the logits tensor; measured 12-60 MiB at 8k on
// Qwen3.5/3.6 and Gemma-4 (b11226). Context-dependent growth beyond that
// (up to ~250 MiB at 256k on some models) is not modelled.
const COMPUTE_SCRATCH_MIB = 64;

// Context-independent runtime memory llama.cpp allocates beside weights and
// KV: recurrent state + the compute buffer. 0 for what the layout doesn't
// know (rows read before these fields existed).
export function estimateRuntimeExtrasMib(layout: KvLayout, opts: { parallelSlots?: number } = {}): number {
  const slots = Math.max(1, opts.parallelSlots ?? 1);
  const state = (layout.state_bytes ?? 0) * slots;
  const compute = layout.vocab ? layout.vocab * DEFAULT_UBATCH * 4 + COMPUTE_SCRATCH_MIB * BYTES_PER_MIB : 0;
  return (state + compute) / BYTES_PER_MIB;
}

// Shape check for a KvLayout arriving over the wire.
export function isKvLayout(value: unknown): value is KvLayout {
  if (typeof value !== "object" || value === null) return false;
  const v = value as Record<string, unknown>;
  const num = (x: unknown) => typeof x === "number" && Number.isFinite(x) && x >= 0;
  return (
    (["full_k", "full_v", "swa_k", "swa_v", "window"] as const).every((k) => num(v[k])) &&
    (v.state_bytes === undefined || num(v.state_bytes)) &&
    (v.vocab === undefined || num(v.vocab)) &&
    (v.kinds === undefined || (typeof v.kinds === "string" && v.kinds.length <= 4096 && /^[fsrn]*$/.test(v.kinds))) &&
    (v.full_max === undefined || num(v.full_max)) &&
    (v.indexer_pool === undefined || num(v.indexer_pool)) &&
    (v.indexer_bpp === undefined || num(v.indexer_bpp)) &&
    (v.indexer_base === undefined || num(v.indexer_base)) &&
    (v.no_cache === undefined || typeof v.no_cache === "boolean") &&
    (v.no_cache_logits === undefined || typeof v.no_cache_logits === "boolean") &&
    (v.no_cache_head === undefined || typeof v.no_cache_head === "boolean")
  );
}

// llama.cpp's SWA cache holds window + one ubatch (512 default), padded to
// 256 cells, never more than the context itself.
function swaCacheCells(window: number, ctx: number): number {
  return Math.min(ctx, Math.ceil((window + 512) / 256) * 256);
}

// KV cache MiB for `tokens` tokens from a KvLayout. Null when a cache type
// is unknown.
export function estimateKvLayoutMib(
  layout: KvLayout,
  opts: { tokens: number; cacheTypeK: string; cacheTypeV: string; parallelSlots?: number }
): number | null {
  const bK = bytesPerVal(opts.cacheTypeK);
  const bV = bytesPerVal(opts.cacheTypeV);
  if (bK == null || bV == null || opts.tokens <= 0) return null;
  if (layout.no_cache) return 0;
  const slots = Math.max(1, opts.parallelSlots ?? 1);
  const full = (layout.full_k * bK + layout.full_v * bV) * opts.tokens * slots;
  const swaCells = layout.window > 0 ? swaCacheCells(layout.window * slots, opts.tokens * slots) : 0;
  const swa = (layout.swa_k * bK + layout.swa_v * bV) * swaCells;
  return (full + swa) / BYTES_PER_MIB;
}

export const BYTES_PER_MIB = 1024 * 1024;

// Bytes per element per KV-cache value, from ggml's own block layouts
// (block size 32 for every quantized type here). The M1 worked example pins
// two of them: f16 = 2 B and q8_0 = 136/128 = 1.0625 B per element.
function bytesPerVal(cacheType: string): number | null {
  switch (cacheType) {
    case "f32":
      return 4;
    case "bf16":
    case "f16":
      return 2;
    case "q8_0":
      return 34 / 32;
    case "q5_1":
      return 24 / 32;
    case "q5_0":
      return 22 / 32;
    case "q4_1":
      return 20 / 32;
    case "q4_0":
    case "iq4_nl":
      return 18 / 32;
    default:
      return null;
  }
}

export interface KvGeometry {
  nLayer: number;
  nHeadKv: number;
  headDimK?: number;
  headDimV?: number;
  nEmbd?: number;
  nHead?: number;
  cacheTypeK: string;
  cacheTypeV: string;
}

export interface KvBytesPerToken {
  bytes: number | null;
  confidence: "good" | "rough" | "unknown";
}

// The per-token KV cost both directions of the estimator share:
//   kvBytesPerTok = nLayer * nHeadKv * (dK*bytesPerVal(K) + dV*bytesPerVal(V))
// where dK = headDimK ?? nEmbd/nHead and dV = headDimV ?? headDimK ?? dK.
// The nEmbd/nHead fallback is a both-or-neither input pair, and using it
// drops confidence a level -- exactly as the forward estimator derives them.
export function kvBytesPerToken(g: KvGeometry): KvBytesPerToken {
  const bK = bytesPerVal(g.cacheTypeK);
  const bV = bytesPerVal(g.cacheTypeV);
  if (bK == null || bV == null || g.nLayer <= 0 || g.nHeadKv <= 0) {
    return { bytes: null, confidence: "unknown" };
  }
  let dK = g.headDimK;
  let dV = g.headDimV ?? g.headDimK;
  if ((dK == null || dV == null) && g.nEmbd != null && g.nHead != null && g.nHead > 0) {
    dK = dK ?? g.nEmbd / g.nHead;
    dV = dV ?? dK;
  }
  if (dK == null || dV == null) return { bytes: null, confidence: "unknown" };
  const confidence = g.headDimK == null || g.headDimV == null ? "rough" : "good";
  return { bytes: g.nLayer * g.nHeadKv * (dK * bK + dV * bV), confidence };
}

// Forward direction, in MiB: what a KV cache of `tokens` tokens costs across
// `parallelSlots` slots. Null when the geometry can't produce a number --
// callers annotate with "unknown", never a fabricated figure.
export function estimateKvCacheMib(
  g: KvGeometry & { tokens: number; parallelSlots?: number }
): number | null {
  const perToken = kvBytesPerToken(g);
  if (perToken.bytes == null || g.tokens <= 0) return null;
  return (perToken.bytes * g.tokens * Math.max(1, g.parallelSlots ?? 1)) / BYTES_PER_MIB;
}

// Fallback global:local interleave period, used only when a model's own
// header doesn't resolve a real one (app/worker/src/gguf.ts's
// GgufInfo.sliding_window_pattern -- null either because the key is absent,
// or because the architecture writes it as a full per-layer array rather
// than a scalar period, confirmed live on a real Gemma-4 GGUF). Matches
// Gemma-3's own default (llama.cpp's llama_model_gemma3::load_arch_hparams),
// but real periods vary meaningfully by architecture -- confirmed against
// llama.cpp's own hparam loaders: gemma2/openai-moe use 2, cohere2/llama4/
// olmo2 use 4, gemma3 (and, empirically, a real gemma-4-12b GGUF's per-layer
// array) use 6. This is a documented fallback, not a universally-correct
// default: it silently UNDERcounts global layers -- and so underestimates
// VRAM need, the unsafe direction -- for a period-2/4 architecture whose
// file doesn't declare its own pattern.
export const SWA_PATTERN_FALLBACK = 6;

// Global (full-attention) layer count within a GPU-resident SUFFIX of
// `subsetLen` blocks, for the Gemma-style hybrid attention pattern where the
// model's LAST block is always global and full-attention blocks repeat every
// `period`-th block counting backward from there (see the SWA
// comments in ./maxContext.ts and ./poolFit.ts for the fuller rationale, and SWA_PATTERN_FALLBACK's own
// comment for what `period` defaults to and why). Because that phase is
// anchored at the model's own final block -- never at wherever a subset
// happens to start -- this count depends only on subsetLen (and period), not
// on the size of the model the subset was taken from: it's exact (given the
// pattern assumption) whether the subset is the whole model
// (./maxContext.ts's maxAffordableContext) or the GPU-resident tail of a partial --ngl
// offload (./poolFit.ts's gpuKvLayers), since llama.cpp
// always offloads the LAST `ngl` blocks first -- i.e. the GPU side is always
// a suffix ending at the same final block the pattern is anchored to. The
// same anchoring lets it also count global layers within a model's
// shared-KV TRAILING block (see maxAffordableContext/computeDualPoolFit's
// sharedKvLayers handling) -- that block is itself just another such suffix.
export function swaGlobalLayersInSuffix(subsetLen: number, period: number = SWA_PATTERN_FALLBACK): number {
  return subsetLen <= 0 ? 0 : Math.ceil(subsetLen / Math.max(1, period));
}
