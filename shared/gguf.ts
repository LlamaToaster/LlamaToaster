// Reads a model's header: layers, quant, parameters, context cache and weight sizes. The parts live in
// ./ggufReader.ts, ./kvLayout.ts and ./ggufTensors.ts; import them from here.

import type { KvLayout, TensorLayerBreakdown } from "./vramEstimate.js";
import { buildKvLayout, keepsNoMemory, type KvHeaderInputs } from "./kvLayout.js";
import {
  GGUF_MAGIC,
  GGUF_TYPE,
  type GgufByteSource,
  GgufReader,
  isPlausibleLayerCount,
  MAX_GGUF_LAYERS,
  MAX_KV_COUNT,
  MAX_TENSOR_COUNT,
  MAX_TENSOR_DIMS,
  READ_CHUNK_BYTES,
} from "./ggufReader.js";
import { buildTensorLayerBreakdown, rowTablesReadLazily, type TensorSize } from "./ggufTensors.js";

export { isPlausibleLayerCount, MAX_GGUF_LAYERS, type GgufByteSource } from "./ggufReader.js";
export { buildTensorLayerBreakdown, rowTableKind, rowTablesReadLazily, type TensorSize } from "./ggufTensors.js";
export {
  buildKvLayout,
  keepsNoMemory,
  kvLayerWalk,
  NO_MEMORY_ARCHES,
  type KvHeaderInputs,
  type KvLayerEntry,
} from "./kvLayout.js";

// Maps GGUF's general.file_type integer (llama.cpp's llama_ftype enum,
// baked into every GGUF file at conversion time by the tool that produced
// it -- independent of whatever the file happens to be named) to the same
// quant-code strings HF filenames use (Q4_K_M, Q8_0, F16, ...). This is the
// authoritative source: a file's *name* carrying no quant token (e.g. an
// unsloth MTP drafter like "mtp-gemma-4-E2B-it.gguf") doesn't mean the file
// has no quantization, just that the filename doesn't advertise it.
// See llama.cpp's include/llama.h llama_ftype enum. Only covers currently-
// live values -- a handful of historic IDs (4,5,6,33,34,35) were retired
// quant formats and are deliberately absent, as is 1024
// (LLAMA_FTYPE_GUESSED, meaning llama.cpp itself couldn't determine one).
const FTYPE_QUANT_LABEL: Record<number, string> = {
  0: "F32",
  1: "F16",
  2: "Q4_0",
  3: "Q4_1",
  7: "Q8_0",
  8: "Q5_0",
  9: "Q5_1",
  10: "Q2_K",
  11: "Q3_K_S",
  12: "Q3_K_M",
  13: "Q3_K_L",
  14: "Q4_K_S",
  15: "Q4_K_M",
  16: "Q5_K_S",
  17: "Q5_K_M",
  18: "Q6_K",
  19: "IQ2_XXS",
  20: "IQ2_XS",
  21: "Q2_K_S",
  22: "IQ3_XS",
  23: "IQ3_XXS",
  24: "IQ1_S",
  25: "IQ4_NL",
  26: "IQ3_S",
  27: "IQ3_M",
  28: "IQ2_S",
  29: "IQ2_M",
  30: "IQ4_XS",
  31: "IQ1_M",
  32: "BF16",
  36: "TQ1_0",
  37: "TQ2_0",
};

export function quantLabelFromFileType(fileType: number): string | null {
  return FTYPE_QUANT_LABEL[fileType] ?? null;
}

export interface GgufInfo {
  n_layer: number | null;
  // GGUF's <architecture>.nextn_predict_layers -- >0 means this file has a
  // usable MTP (multi-token-prediction) head: either baked into a normal
  // base model (Qwen/DeepSeek/GLM-style, directly benchmarkable with
  // --spec-type draft-mtp and no companion file), or, for a standalone
  // drafter file (Gemma-4-style, detected separately via filename -- see
  // app/server/src/routes/workers.ts), this key describes the drafter itself.
  // See shared/types.ts's ModelMetadata.mtp_layers/mtp_role.
  mtp_layers: number | null;
  // Quant code derived from general.file_type (see FTYPE_QUANT_LABEL above),
  // not from the filename -- null when the key is absent (very old/foreign
  // conversion tools) or its value isn't one of the currently-live ftypes.
  quant: string | null;
  // Total element count across every tensor (sum of product(dimensions) over
  // the file's tensor_info section) -- the real parameter count, read from
  // the file itself. This is the same number HF's own API computes from the
  // tensor shapes; unlike HF's repo-level gguf.total it is per-FILE, so a
  // multi-model repo (e.g. Ex0bit's PRISM-DQ repos shipping 0.8B/2B/4B/9B
  // files under one repo id) can't report one file's count for another's.
  // null on any parse failure -- fail-soft, same as every other field here.
  param_count: number | null;
  // GGUF's <architecture>.context_length -- the longest context the model
  // accepts ("maximum context"). NOT the training length: RoPE-scaled models
  // (YaRN, Llama 4 Scout's 10M via iRoPE) advertise far more than they were
  // trained on. The field keeps its historical trained_ctx name (DB column,
  // worker protocol). Anchors M2's target-context clamp,
  // N1's sizing-ladder ceiling, and the Benchmark page's model card.
  trained_ctx: number | null;
  // <architecture>.expert_count / expert_used_count: routed experts in an
  // MoE model and how many each token uses. null for dense models.
  expert_count: number | null;
  expert_used_count: number | null;
  // KV-cache geometry consumed by shared/vramEstimate.ts's
  // maxAffordableContext (M1) / kvBytesPerToken -- <architecture>.embedding_length
  // and <architecture>.attention.* hyperparameters. n_embd/n_head are the
  // both-or-neither fallback pair kvBytesPerToken derives head dims from when
  // the explicit key/value lengths are absent.
  //
  // n_head_kv/head_dim_k/head_dim_v/n_head's own header keys can each be
  // written as a full per-layer ARRAY instead of one model-wide scalar
  // (confirmed live on a real Gemma-4 GGUF: attention.head_count_kv varies
  // 8-per-local-layer/1-per-global-layer -- a plain multi-head vs. an
  // extreme-GQA global layer are genuinely different hardware costs, not a
  // conversion quirk). shared/vramEstimate.ts still models the whole KV
  // system with ONE scalar per field, so an ARRAY-typed key here resolves to
  // that array's LAST element -- llama.cpp's own hybrid-attention layouts
  // always anchor the global/full-attention layer at the model's LAST
  // transformer block (see shared/kvCache.ts's swaGlobalLayersInSuffix
  // doc comment), so index [len-1] is that layer's real value, the same one
  // key_length/value_length already resolve to when THOSE happen to stay
  // scalar-only (as on the real Gemma-4 file this was confirmed against) --
  // not an arbitrary pick. See GgufReader.numericScalarOrArrayLast.
  n_head_kv: number | null;
  head_dim_k: number | null;
  head_dim_v: number | null;
  n_embd: number | null;
  n_head: number | null;
  // <architecture>.attention.sliding_window -- present only for architectures
  // with sliding-window attention (Mistral/Gemma-style); null means plain
  // full attention, where KV cache grows linearly across the whole context.
  sliding_window: number | null;
  // <architecture>.attention.sliding_window_pattern -- the model's own
  // global:local interleave period (llama.cpp's hparams.set_swa_pattern(N):
  // every Nth layer, counting backward from the model's last block, is
  // global/full-attention, the other N-1 are local/window-bound). Real
  // per-architecture defaults vary meaningfully -- confirmed against
  // llama.cpp's own hparam loaders: gemma2/openai-moe use 2, cohere2/llama4/
  // olmo2 use 4, gemma3 uses 6 -- so shared/vramEstimate.ts's hardcoded
  // "~1-in-6" fallback is only exactly right for Gemma-3-style models. Null
  // when the key is absent, OR when the architecture instead writes this key
  // as a full per-layer array rather than a scalar (confirmed live against a
  // real Gemma-4 GGUF, whose own loader reads it via llama.cpp's
  // get_key_or_arr array overload) -- the scalar-only walk below
  // deliberately skips ARRAY-typed values here, same as it already does for
  // every other numeric field in this file, rather than growing this
  // fixed-shape type a variable-length per-layer array.
  sliding_window_pattern: number | null;
  // <architecture>.attention.shared_kv_layers -- count of TRAILING layers
  // (the model's LAST N transformer blocks) that reuse an earlier layer's KV
  // cache instead of allocating their own -- confirmed against llama.cpp's
  // own gemma3n/gemma4 loader source (src/models/gemma4.cpp:
  // hparams.n_layer_kv_from_start = n_layer_all - shared_kv_layers; layers at
  // index >= n_layer_kv_from_start carry no independent KV allocation at
  // all). Null/0 (the common case, and every non-Gemma3n/4 architecture)
  // means every layer allocates its own KV cache, same as before this field
  // existed.
  shared_kv_layers: number | null;
  // Per-layer KV-cache layout (which layers cache the full context, which
  // only a sliding window, which none) -- see KvLayout and buildKvLayout.
  // Null when the geometry can't be resolved.
  kv_layout: KvLayout | null;
  // The header values kv_layout was built from -- local only, never sent over
  // the wire (ggufMetadataPatch and the worker pick fields by name), so a fit
  // simulation can walk blocks individually via kvLayerWalk.
  kv_inputs?: KvHeaderInputs | null;
  // Real per-tensor weight-byte breakdown -- see TensorLayerBreakdown. Null
  // whenever it can't be built: n_layer unresolved (nothing to size the
  // per-block arrays against), the tensor_info walk failed, or the file has
  // no tensors at all.
  tensor_layer_bytes: TensorLayerBreakdown | null;
  // Every tensor's name and stored byte size, read whether or not n_layer
  // resolved: shard 2+ of a split GGUF carries no architecture keys, and the
  // worker adds its tensors to shard 1's breakdown (app/worker/src/gguf.ts).
  // Local-only, never sent over the wire. Null when the tensor walk failed.
  tensor_sizes?: TensorSize[] | null;
  // Local-only diagnostic for why n_layer/mtp_layers came back
  // null -- never sent over the wire (app/worker/src/index.ts logs it, nothing
  // else reads it), purely so a failed lookup says WHY instead of leaving
  // "unknown" to guess at (bad magic? unreadable file? architecture key
  // never found? found but no matching block_count key?).
  debugReason?: string;
  // Hash heads of the model's engram: how many of its rows one token reads
  // (<architecture>.ple.head_vocab_sizes). null when it has none.
  engram_heads?: number | null;
  // Why llama.cpp refuses this file, when its header alone shows it: a GGUF of
  // a known architecture written for another engine.
  unsupported?: string;
  // general.architecture, null when absent. Local-only: the worker needs it to
  // rebuild a split model's breakdown (app/worker/src/gguf.ts).
  architecture?: string | null;
}

function emptyGgufInfo(debugReason: string): GgufInfo {
  return {
    n_layer: null,
    mtp_layers: null,
    quant: null,
    param_count: null,
    trained_ctx: null,
    expert_count: null,
    expert_used_count: null,
    n_head_kv: null,
    head_dim_k: null,
    head_dim_v: null,
    n_embd: null,
    n_head: null,
    sliding_window: null,
    sliding_window_pattern: null,
    shared_kv_layers: null,
    kv_layout: null,
    tensor_layer_bytes: null,
    debugReason,
  };
}

// Reads a GGUF file's metadata header to find the model's transformer layer
// count and (if present) its MTP/nextn layer count. Returns nulls on any
// parse failure or unrecognized file rather than throwing -- callers treat a
// missing value as "unknown", same fail-soft posture as the rest of
// hardware/model detection in this worker.
//
// `chunkBytes` is the read-ahead size: small for a local file, large for a
// network source where every read is a round trip.
export async function parseGgufInfo(source: GgufByteSource, chunkBytes = READ_CHUNK_BYTES): Promise<GgufInfo> {
  try {
    const reader = new GgufReader(source, chunkBytes);

    const magic = await reader.u32();
    if (magic !== GGUF_MAGIC) return emptyGgufInfo(`bad magic 0x${magic.toString(16)}`);
    const version = await reader.u32();
    if (version < 2) return emptyGgufInfo(`gguf version ${version} < 2`); // v1 used uint32 counts; no current build produces it

    const tensorCount = await reader.u64(); // tensor_count -- needed only to bound the tensor_info walk below
    const kvCount = await reader.u64();
    if (kvCount < 0 || kvCount > MAX_KV_COUNT) return emptyGgufInfo(`implausible kv_count ${kvCount}`);

    let architecture: string | undefined;
    let fileType: number | undefined;
    // GGUF's general.alignment -- each tensor's stored offset is a multiple
    // of this, and the tensor data section itself starts at the first such
    // multiple after tensor_info. Spec default is 32 when the key is absent.
    let alignment = 32;
    const blockCounts = new Map<string, number>();
    // config.json's key names (num_hidden_layers) instead of llama.cpp's
    // (block_count): a GGUF written for another engine, e.g. ds4's DeepSeek-4.1.
    let foreignKeys = false;
    const mtpLayerCounts = new Map<string, number>();
    // KV-cache geometry + maximum context -- captured exactly like the maps
    // above (architecture-prefixed keys resolved after the walk), so a
    // hyperparameter that happens to appear before the architecture key is
    // still picked up. Suffix style matches block_count's handling.
    const contextLengths = new Map<string, number>();
    const expertCounts = new Map<string, number>();
    const headCountKv = new Map<string, number>();
    const keyLengths = new Map<string, number>();
    const valueLengths = new Map<string, number>();
    const embeddingLengths = new Map<string, number>();
    const headCounts = new Map<string, number>();
    const slidingWindows = new Map<string, number>();
    const slidingWindowPatterns = new Map<string, number>();
    const sharedKvLayerCounts = new Map<string, number>();
    // Extra cache geometry llama.cpp reads beside the attention heads: the
    // sparse-attention indexer's key cache, and repeated (looped) blocks.
    const indexerKeyLengths = new Map<string, number>();
    const compressRatioArrays = new Map<string, number[]>();
    const kvSourceLayerArrays = new Map<string, number[]>();
    const kvSourceMapArrays = new Map<string, number[]>();
    const indexerTypeArrays = new Map<string, number[]>();
    const indexerKpools = new Map<string, number>();
    const mlaKeys = new Set<string>();
    const loopKeys = new Map<string, number>();
    // Full per-layer arrays (or [scalar]) for buildKvLayout.
    const headCountKvArrays = new Map<string, number[]>();
    const keyLengthArrays = new Map<string, number[]>();
    const valueLengthArrays = new Map<string, number[]>();
    const keyLengthSwa = new Map<string, number>();
    const valueLengthSwa = new Map<string, number>();
    const swaPatternArrays = new Map<string, number[]>();
    const fullAttentionIntervals = new Map<string, number>();
    // Facts that decide whether llama.cpp keeps a per-token cache at all, and
    // where: explicit per-layer recurrent
    // flags, and the two inputs of llama_model::create_memory's LFM2 rule.
    const recurrentLayerArrays = new Map<string, number[]>();
    const causalFlags = new Map<string, boolean>();
    const decisionBlockCounts = new Map<string, number>();
    // <arch>.ssm.* -- recurrent state geometry (llama.cpp hparams ssm_d_*).
    const ssmKeys = new Map<string, number>();
    let nVocab: number | undefined;
    let nVocabOut: number | undefined;
    const engramHeads = new Map<string, number>();
    let shardCount = 1;

    // Deliberately walks every KV pair rather than stopping at the first
    // "tokenizer."-prefixed key: a llama.cpp-produced GGUF always puts
    // hyperparameter keys (general.*, <arch>.*, including block_count)
    // before tokenizer.* ones, but files from other conversion pipelines
    // (observed live: NVIDIA Nemotron GGUFs) don't reliably follow that
    // ordering -- stopping early there silently reported every field
    // "unknown" for an otherwise perfectly normal file. This does mean
    // reading through the (often multi-MB) vocab/merges arrays that follow,
    // via skip()'s cheap discard-without-allocating path -- an acceptable
    // cost since both call sites (a download's one-time metadata read, and
    // the on-demand backfill button) are already one-off actions, not
    // something run per file on every heartbeat.
    for (let i = 0; i < kvCount; i++) {
      const key = await reader.string();
      const valueType = await reader.u32();
      if (key.endsWith(".num_hidden_layers")) foreignKeys = true;
      if (key === "general.architecture" && valueType === GGUF_TYPE.STRING) {
        architecture = await reader.string();
      } else if (key === "general.file_type" && valueType !== GGUF_TYPE.ARRAY && valueType !== GGUF_TYPE.STRING) {
        fileType = await reader.numeric(valueType);
      } else if (key === "general.alignment" && valueType !== GGUF_TYPE.ARRAY && valueType !== GGUF_TYPE.STRING) {
        const a = await reader.numeric(valueType);
        if (a > 0) alignment = a;
      } else if (key.endsWith(".block_count") && valueType !== GGUF_TYPE.ARRAY && valueType !== GGUF_TYPE.STRING) {
        blockCounts.set(key, await reader.numeric(valueType));
      } else if (
        key.endsWith(".nextn_predict_layers") &&
        valueType !== GGUF_TYPE.ARRAY &&
        valueType !== GGUF_TYPE.STRING
      ) {
        mtpLayerCounts.set(key, await reader.numeric(valueType));
      } else if (key.endsWith(".context_length") && valueType !== GGUF_TYPE.ARRAY && valueType !== GGUF_TYPE.STRING) {
        contextLengths.set(key, await reader.numeric(valueType));
      } else if (
        (key.endsWith(".expert_count") || key.endsWith(".expert_used_count")) &&
        valueType !== GGUF_TYPE.ARRAY &&
        valueType !== GGUF_TYPE.STRING
      ) {
        expertCounts.set(key, await reader.numeric(valueType));
      } else if (key.endsWith(".attention.head_count_kv") && valueType !== GGUF_TYPE.STRING) {
        // ARRAY-typed for some architectures (real Gemma-4 files: one
        // n_head_kv per layer, not a single model-wide value) -- see
        // GgufReader.numericScalarOrArrayLast's doc comment for why reading
        // the array's last element, rather than skipping it like the
        // pre-fix code did, is the correct representative scalar here.
        const arr = await reader.numericScalarOrArray(valueType);
        if (arr.length > 0) {
          headCountKv.set(key, arr[arr.length - 1]);
          headCountKvArrays.set(key, arr);
        }
      } else if (key.endsWith(".attention.key_length") && valueType !== GGUF_TYPE.STRING) {
        const arr = await reader.numericScalarOrArray(valueType);
        if (arr.length > 0) {
          keyLengths.set(key, arr[arr.length - 1]);
          keyLengthArrays.set(key, arr);
        }
      } else if (key.endsWith(".attention.value_length") && valueType !== GGUF_TYPE.STRING) {
        const arr = await reader.numericScalarOrArray(valueType);
        if (arr.length > 0) {
          valueLengths.set(key, arr[arr.length - 1]);
          valueLengthArrays.set(key, arr);
        }
      } else if (
        key.endsWith(".attention.key_length_swa") &&
        valueType !== GGUF_TYPE.ARRAY &&
        valueType !== GGUF_TYPE.STRING
      ) {
        keyLengthSwa.set(key, await reader.numeric(valueType));
      } else if (
        key.endsWith(".attention.value_length_swa") &&
        valueType !== GGUF_TYPE.ARRAY &&
        valueType !== GGUF_TYPE.STRING
      ) {
        valueLengthSwa.set(key, await reader.numeric(valueType));
      } else if (key.endsWith(".vocab_size_out") && valueType !== GGUF_TYPE.ARRAY && valueType !== GGUF_TYPE.STRING) {
        nVocabOut = await reader.numeric(valueType);
      } else if (key.endsWith(".ple.head_vocab_sizes") && valueType === GGUF_TYPE.ARRAY) {
        engramHeads.set(key, (await reader.arrayLength(valueType)) ?? 0);
      } else if (key === "split.count" && valueType !== GGUF_TYPE.ARRAY && valueType !== GGUF_TYPE.STRING) {
        shardCount = await reader.numeric(valueType);
      } else if (key === "tokenizer.ggml.tokens") {
        nVocab = await reader.arrayLength(valueType);
      } else if (
        /\.ssm\.(conv_kernel|inner_size|state_size|group_count)$/.test(key) &&
        valueType !== GGUF_TYPE.ARRAY &&
        valueType !== GGUF_TYPE.STRING
      ) {
        ssmKeys.set(key, await reader.numeric(valueType));
      } else if (
        key.endsWith(".full_attention_interval") &&
        valueType !== GGUF_TYPE.ARRAY &&
        valueType !== GGUF_TYPE.STRING
      ) {
        fullAttentionIntervals.set(key, await reader.numeric(valueType));
      } else if (key.endsWith(".attention.recurrent_layers") && valueType === GGUF_TYPE.ARRAY) {
        recurrentLayerArrays.set(key, await reader.numericScalarOrArray(valueType));
      } else if (key.endsWith(".attention.causal") && valueType === GGUF_TYPE.BOOL) {
        causalFlags.set(key, (await reader.u8()) !== 0);
      } else if (
        key.endsWith(".decision.block_count") &&
        valueType !== GGUF_TYPE.ARRAY &&
        valueType !== GGUF_TYPE.STRING
      ) {
        decisionBlockCounts.set(key, await reader.numeric(valueType));
      } else if (
        key.endsWith(".attention.indexer.key_length") &&
        valueType !== GGUF_TYPE.ARRAY &&
        valueType !== GGUF_TYPE.STRING
      ) {
        indexerKeyLengths.set(key, await reader.numeric(valueType));
      } else if (key.endsWith(".attention.compress_ratios") && valueType === GGUF_TYPE.ARRAY) {
        compressRatioArrays.set(key, await reader.numericScalarOrArray(valueType));
      } else if (
        key.endsWith(".attention.indexer.kpool") &&
        valueType !== GGUF_TYPE.ARRAY &&
        valueType !== GGUF_TYPE.STRING
      ) {
        indexerKpools.set(key, await reader.numeric(valueType));
      } else if (key.endsWith(".attention.indexer.types") && valueType === GGUF_TYPE.ARRAY) {
        indexerTypeArrays.set(key, await reader.numericScalarOrArray(valueType));
      } else if (
        (key.endsWith(".attention.key_length_mla") || key.endsWith(".attention.value_length_mla")) &&
        valueType !== GGUF_TYPE.ARRAY &&
        valueType !== GGUF_TYPE.STRING
      ) {
        if ((await reader.numeric(valueType)) > 0) mlaKeys.add(key);
      } else if (key.endsWith(".attention.kv_source_map") && valueType === GGUF_TYPE.ARRAY) {
        kvSourceMapArrays.set(key, await reader.numericScalarOrArray(valueType));
      } else if (key.endsWith(".attention.kv_source_layers") && valueType === GGUF_TYPE.ARRAY) {
        kvSourceLayerArrays.set(key, await reader.numericScalarOrArray(valueType));
      } else if (
        /\.(loop\.(start|end|count)|num_loops)$/.test(key) &&
        valueType !== GGUF_TYPE.ARRAY &&
        valueType !== GGUF_TYPE.STRING
      ) {
        loopKeys.set(key, await reader.numeric(valueType));
      } else if (key.endsWith(".attention.sliding_window_pattern") && valueType === GGUF_TYPE.ARRAY) {
        // Per-layer is-SWA flags (Gemma-4) -- kept for buildKvLayout only.
        swaPatternArrays.set(key, await reader.numericScalarOrArray(valueType));
      } else if (key.endsWith(".embedding_length") && valueType !== GGUF_TYPE.ARRAY && valueType !== GGUF_TYPE.STRING) {
        embeddingLengths.set(key, await reader.numeric(valueType));
      } else if (key.endsWith(".attention.head_count") && valueType !== GGUF_TYPE.STRING) {
        // NB: this can't collide with .head_count_kv above -- a key ending in
        // ".head_count_kv" doesn't end in ".attention.head_count".
        const v = await reader.numericScalarOrArrayLast(valueType);
        if (v != null) headCounts.set(key, v);
      } else if (
        key.endsWith(".attention.sliding_window") &&
        valueType !== GGUF_TYPE.ARRAY &&
        valueType !== GGUF_TYPE.STRING
      ) {
        slidingWindows.set(key, await reader.numeric(valueType));
      } else if (
        key.endsWith(".attention.sliding_window_pattern") &&
        valueType !== GGUF_TYPE.ARRAY &&
        valueType !== GGUF_TYPE.STRING
      ) {
        // Array-typed for some architectures (real Gemma-4 files) -- see
        // GgufInfo.sliding_window_pattern's doc comment for why that case is
        // deliberately left unread here rather than handled.
        slidingWindowPatterns.set(key, await reader.numeric(valueType));
      } else if (
        key.endsWith(".attention.shared_kv_layers") &&
        valueType !== GGUF_TYPE.ARRAY &&
        valueType !== GGUF_TYPE.STRING
      ) {
        sharedKvLayerCounts.set(key, await reader.numeric(valueType));
      } else {
        await reader.skip(valueType);
      }
    }
    // No architecture key: shard 2+ of a split GGUF. Nothing below resolves
    // for it but the tensor sizes, which are still walked and returned.
    const n_layer = blockCounts.get(`${architecture}.block_count`) ?? null;
    // 0 keeps its old meaning (no per-layer data is built for it below).
    if (n_layer !== null && n_layer !== 0 && !isPlausibleLayerCount(n_layer)) {
      return emptyGgufInfo(`implausible ${architecture}.block_count ${n_layer} (max ${MAX_GGUF_LAYERS})`);
    }

    const engram_heads = engramHeads.get(`${architecture}.ple.head_vocab_sizes`) || null;

    // Real per-file parameter count from the tensor_info section that
    // directly follows the KV metadata. Best-effort and deliberately
    // isolated from the KV parsing above: a pathological/corrupt file (or a
    // reader bug) that trips this walk must not nuke the n_layer/quant/etc.
    // already resolved -- it just leaves param_count null, same fail-soft
    // posture as every other field here.
    let param_count: number | null = null;
    // Name + declared offset for every tensor -- gathered in the same walk as
    // param_count (tensor_info can only be streamed through once) and turned
    // into tensor_layer_bytes below via offset deltas, once the data
    // section's start is known.
    const tensorOffsets: { name: string; offset: number; rows: number; type: number }[] = [];
    try {
      // No tensor_info_count field exists: the tensor_infos array follows the
      // KV metadata directly and is counted by the header's tensor_count
      // (spec's gguf_file_t: tensor_infos[header.tensor_count]). Reading an
      // extra u64 here (as an earlier version did, assuming the count was
      // duplicated) silently misaligned the whole walk on every real file --
      // the "count" read was actually the first tensor's name-length prefix.
      if (tensorCount < 0 || tensorCount > MAX_TENSOR_COUNT) {
        throw new Error(`implausible tensor_count ${tensorCount}`);
      }
      let total = 0n;
      for (let i = 0; i < tensorCount; i++) {
        const name = await reader.string();
        const nDims = await reader.u32();
        if (nDims > MAX_TENSOR_DIMS) throw new Error(`implausible tensor dim count ${nDims}`);
        let elements = 1n;
        let rows = 0;
        for (let d = 0; d < nDims; d++) {
          const dim = await reader.u64();
          elements *= BigInt(dim);
          rows = Number(dim);
        }
        const type = await reader.u32(); // only to flag types some GPU backends cannot run (TERNARY_TYPES)
        const offset = await reader.u64();
        tensorOffsets.push({ name, offset, rows, type });
        total += elements;
      }
      param_count = total <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(total) : null;
    } catch (tensorErr) {
      // Leave param_count null; the fields resolved above still stand.
      // n_layer==null is not the trigger for logging this -- the KV walk's own
      // debugReason already covers that -- so just swallow the detail here.
      void tensorErr;
    }

    // Real per-tensor byte sizes, independent of quantization format: each
    // tensor's stored length is the gap to the next tensor's offset (sorted
    // by offset, since nothing guarantees tensor_info's declaration order
    // matches on-disk order, even though real writers keep them the same),
    // with the last tensor's length filled in from the file's own total size.
    // This needs no per-ggml-type block-size table at all -- a brand new
    // quantization format is sized correctly the moment llama.cpp can write
    // it, with zero changes here. Isolated in its own try/catch for the same
    // reason as param_count above: a corrupt/truncated data section must not
    // disturb any already-resolved field.
    let tensor_layer_bytes: TensorLayerBreakdown | null = null;
    let tensor_sizes: TensorSize[] | null = null;
    try {
      // An empty list is still an answer: shard 1 of some split GGUFs holds
      // only metadata (DeepSeek-V4.1, GLM-5.3 from unsloth), every tensor in
      // the later shards.
      if (param_count != null) {
        const dataSectionStart = Math.ceil(reader.pos / alignment) * alignment;
        const fileSize = await source.size();
        const sorted = [...tensorOffsets].sort((a, b) => a.offset - b.offset);
        const sizes = new Map<string, number>();
        for (let i = 0; i < sorted.length; i++) {
          const next = i + 1 < sorted.length ? sorted[i + 1].offset : fileSize - dataSectionStart;
          sizes.set(sorted[i].name, Math.max(0, next - sorted[i].offset));
        }
        tensor_sizes = tensorOffsets.map((t) => ({
          name: t.name,
          size: sizes.get(t.name) ?? 0,
          rows: t.rows,
          type: t.type,
        }));
        if (n_layer != null && n_layer > 0 && tensorOffsets.length > 0) {
          tensor_layer_bytes = buildTensorLayerBreakdown(
            tensor_sizes,
            n_layer,
            mtpLayerCounts.get(`${architecture}.nextn_predict_layers`) ?? 0,
            rowTablesReadLazily(architecture),
            engram_heads
          );
          // One shard of several says nothing about the others' tensors.
          if (shardCount > 1 && tensor_layer_bytes.row_tables_external) {
            const {
              row_tables_external: _e,
              row_tables_token_rows: _r,
              row_tables_kind: _k,
              row_tables_lazy: _l,
              ...own
            } = tensor_layer_bytes;
            tensor_layer_bytes = own;
          }
        }
      }
    } catch (sizeErr) {
      void sizeErr;
    }

    if (!architecture) return { ...emptyGgufInfo("no general.architecture key found in the whole file"), tensor_sizes };

    const kvInputs: KvHeaderInputs | null =
      n_layer != null && n_layer > 0
        ? {
            architecture,
            nLayer: n_layer,
            nextnLayers: mtpLayerCounts.get(`${architecture}.nextn_predict_layers`) ?? 0,
            headCountKv:
              headCountKvArrays.get(`${architecture}.attention.head_count_kv`) ??
              (headCounts.has(`${architecture}.attention.head_count`)
                ? [headCounts.get(`${architecture}.attention.head_count`)!]
                : null),
            keyLength: keyLengthArrays.get(`${architecture}.attention.key_length`) ?? null,
            valueLength: valueLengthArrays.get(`${architecture}.attention.value_length`) ?? null,
            keyLengthSwa: keyLengthSwa.get(`${architecture}.attention.key_length_swa`) ?? null,
            valueLengthSwa: valueLengthSwa.get(`${architecture}.attention.value_length_swa`) ?? null,
            nEmbd: embeddingLengths.get(`${architecture}.embedding_length`) ?? null,
            nHead: headCounts.get(`${architecture}.attention.head_count`) ?? null,
            slidingWindow: slidingWindows.get(`${architecture}.attention.sliding_window`) ?? null,
            swaPatternScalar: slidingWindowPatterns.get(`${architecture}.attention.sliding_window_pattern`) ?? null,
            swaPatternArray: swaPatternArrays.get(`${architecture}.attention.sliding_window_pattern`) ?? null,
            sharedKvLayers: sharedKvLayerCounts.get(`${architecture}.attention.shared_kv_layers`) ?? 0,
            fullAttentionInterval: fullAttentionIntervals.get(`${architecture}.full_attention_interval`) ?? null,
            recurrentLayers: recurrentLayerArrays.get(`${architecture}.attention.recurrent_layers`) ?? null,
            noCache: keepsNoMemory(
              architecture,
              causalFlags.get(`${architecture}.attention.causal`),
              decisionBlockCounts.get(`${architecture}.decision.block_count`) ??
                blockCounts.get(`${architecture}.decision.block_count`) ??
                0
            ),
            noCacheLogits: architecture === "lfm3" && causalFlags.get(`${architecture}.attention.causal`) === false,
            ssmConvKernel: ssmKeys.get(`${architecture}.ssm.conv_kernel`) ?? null,
            ssmInnerSize: ssmKeys.get(`${architecture}.ssm.inner_size`) ?? null,
            ssmStateSize: ssmKeys.get(`${architecture}.ssm.state_size`) ?? null,
            ssmGroupCount: ssmKeys.get(`${architecture}.ssm.group_count`) ?? null,
            vocab: nVocab ?? null,
            vocabOut: nVocabOut ?? null,
            indexerKeyLength: indexerKeyLengths.get(`${architecture}.attention.indexer.key_length`) ?? null,
            compressRatios: compressRatioArrays.get(`${architecture}.attention.compress_ratios`) ?? null,
            kvSourceLayers: kvSourceLayerArrays.get(`${architecture}.attention.kv_source_layers`) ?? null,
            kvSourceMap: kvSourceMapArrays.get(`${architecture}.attention.kv_source_map`) ?? null,
            indexerTypes: indexerTypeArrays.get(`${architecture}.attention.indexer.types`) ?? null,
            indexerKpool: indexerKpools.get(`${architecture}.attention.indexer.kpool`) ?? null,
            mla:
              mlaKeys.has(`${architecture}.attention.key_length_mla`) &&
              mlaKeys.has(`${architecture}.attention.value_length_mla`),
            trainedCtx: contextLengths.get(`${architecture}.context_length`) ?? null,
            loopStart: loopKeys.get(`${architecture}.loop.start`) ?? null,
            loopEnd: loopKeys.get(`${architecture}.loop.end`) ?? null,
            loopCount: loopKeys.get(`${architecture}.loop.count`) ?? null,
            numLoops: loopKeys.get(`${architecture}.num_loops`) ?? null,
          }
        : null;

    return {
      n_layer,
      mtp_layers: mtpLayerCounts.get(`${architecture}.nextn_predict_layers`) ?? null,
      quant: fileType != null ? quantLabelFromFileType(fileType) : null,
      param_count,
      trained_ctx: contextLengths.get(`${architecture}.context_length`) ?? null,
      expert_count:
        (expertCounts.get(`${architecture}.expert_count`) ?? 0) > 0
          ? expertCounts.get(`${architecture}.expert_count`)!
          : null,
      expert_used_count:
        (expertCounts.get(`${architecture}.expert_count`) ?? 0) > 0
          ? (expertCounts.get(`${architecture}.expert_used_count`) ?? null)
          : null,
      // attention.head_count_kv is OPTIONAL in the GGUF spec: a model that
      // doesn't use grouped-query attention (plain multi-head) often has no
      // such key at all, and llama.cpp's own hparam loader defaults it to
      // head_count in that case. Mirror that default here -- otherwise every
      // non-GQA model reads as "unknown KV geometry" even though the true
      // value is fully derivable from head_count alone.
      n_head_kv:
        headCountKv.get(`${architecture}.attention.head_count_kv`) ??
        headCounts.get(`${architecture}.attention.head_count`) ??
        null,
      head_dim_k: keyLengths.get(`${architecture}.attention.key_length`) ?? null,
      head_dim_v: valueLengths.get(`${architecture}.attention.value_length`) ?? null,
      n_embd: embeddingLengths.get(`${architecture}.embedding_length`) ?? null,
      n_head: headCounts.get(`${architecture}.attention.head_count`) ?? null,
      sliding_window: slidingWindows.get(`${architecture}.attention.sliding_window`) ?? null,
      sliding_window_pattern: slidingWindowPatterns.get(`${architecture}.attention.sliding_window_pattern`) ?? null,
      shared_kv_layers: sharedKvLayerCounts.get(`${architecture}.attention.shared_kv_layers`) ?? null,
      kv_layout: kvInputs ? buildKvLayout(kvInputs) : null,
      kv_inputs: kvInputs,
      tensor_layer_bytes,
      tensor_sizes,
      architecture,
      engram_heads,
      // llama.cpp's DeepSeek-V4.1 hashes tokens with the ple.* keys; the GGUFs
      // made for forks before it (ds4, Maya, GSQ-RCO 1017) name them otherwise
      // or leave them out, and lack more keys it requires. b13412 refused all
      // 13 such files tried.
      ...(architecture === "deepseek41" && n_layer !== null && !engram_heads
        ? { unsupported: "a DeepSeek-V4.1 GGUF written for another engine: no deepseek41.ple.head_vocab_sizes" }
        : {}),
      debugReason:
        n_layer === null
          ? foreignKeys
            ? `a GGUF written for another engine: ${architecture}.num_hidden_layers instead of ${architecture}.block_count`
            : `architecture "${architecture}" found but no ${architecture}.block_count key`
          : undefined,
    };
  } catch (err) {
    return emptyGgufInfo(`parse threw: ${err instanceof Error ? err.message : String(err)}`);
  }
}
