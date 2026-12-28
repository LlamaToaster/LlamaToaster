// Adds up a file's tensors by block, expert and lookup table: the weight sizes every fit estimate starts from.

import type { TensorLayerBreakdown } from "./vramEstimate.js";
import { isPlausibleLayerCount } from "./ggufReader.js";

// Whether llama.cpp reads a row lookup table through mmap (TENSOR_READ_LAZY)
// is decided in its model code, not written in the GGUF. In mainline every
// model with such a table reads it lazily -- engrams (Qwen4, DeepSeek-4.1,
// HY-v4-Flash) and Gemma-4's per-layer embeddings -- except Gemma-3n, whose
// per-layer embeddings are loaded whole. So the header's table (rowTableKind)
// is taken as lazy unless the architecture is a known exception.
const EAGER_ROW_TABLE_ARCHES = new Set(["gemma3n"]);

/** A tensor's name, its bytes on disk and, when known, its row count (the
 * last GGUF dimension). */
export type TensorSize = { name: string; size: number; rows?: number; /** ggml type id */ type?: number };

// Lookup tables read by row (one row per token or per n-gram hash), not
// multiplied as a whole: Gemma's per-layer embeddings (rows = vocabulary)
// and engrams (rows = hash buckets, far more than the vocabulary). Engram
// tables go by several names: per_layer_token_embd (Qwen4, DeepSeek-4.1),
// blk.N.ngram.table (LFM3), engram.N.tables (Needle2).
const ENGRAM_TABLE = /^(?:blk\.\d+\.ngram\.table\.|engram\.\d+\.tables(?:\.|$))/;

/** Whether a tensor is a row lookup table, and which kind: "ple" when it has
 * one row per vocabulary token, "engram" when it has more rows than the
 * vocabulary (or an engram name), null when it is not a lookup table (a
 * per_layer_token_embd with fewer rows than the vocabulary is a stub, not a
 * table). vocab is token_embd's row count; unknown vocab or rows leave a
 * per_layer_token_embd counted as a table of unknown kind. */
export function rowTableKind(
  name: string,
  rows: number | undefined,
  vocab: number | undefined
): "ple" | "engram" | "unknown" | null {
  if (ENGRAM_TABLE.test(name)) return "engram";
  if (!name.startsWith("per_layer_token_embd.")) return null;
  if (rows == null || vocab == null) return "unknown";
  if (rows === vocab) return "ple";
  return rows > vocab ? "engram" : null;
}

export function rowTablesReadLazily(architecture: string | null | undefined): boolean {
  return architecture == null || !EAGER_ROW_TABLE_ARCHES.has(architecture);
}

// A block's transformer-block tensors, e.g. "blk.12.attn_q.weight" -- capture
// group 1 is the block index, group 2 is everything after it.
const BLOCK_TENSOR = /^blk\.(\d+)\.(.+)$/;
// MoE expert-weight tensors, both real-world naming conventions: the modern
// stacked 3D tensor llama.cpp itself writes ("ffn_gate_exps.weight") and the
// older per-expert convention some conversion pipelines still produce
// ("ffn_gate.3.weight", one tensor per expert index). Deliberately excludes
// plain dense FFN tensors ("ffn_gate.weight", no _exps suffix or numeric
// index) -- those are ordinary per-layer weights, not subject to
// --n-cpu-moe.
//
// Covers the same routed-expert names llama.cpp's own fit uses
// (ffn_(up|down|gate_up|gate)_(ch|)exps): the fused gate+up stack some
// architectures write (gemma-4 26B-A4B's "ffn_gate_up_exps") and the
// "_chexps" variant. Shared experts ("_shexp") and the router
// ("ffn_gate_inp") are dense -- used on every token -- and stay out.
const MOE_EXPERT_TENSOR = /^ffn_(?:gate_up|gate|up|down)(_exps|_chexps)?(?:\.\d+)?\.(?:weight|bias|scale)$/;

function isMoeExpertTensorName(rest: string): boolean {
  const m = MOE_EXPERT_TENSOR.exec(rest);
  if (!m) return false;
  return m[1] === "_exps" || m[1] === "_chexps" || /^ffn_(?:gate_up|gate|up|down)\.\d+\./.test(rest);
}

// Buckets every tensor's real on-disk byte size (worked out by parseGgufInfo
// in ./gguf.ts) into the shape shared/vramEstimate.ts's placeWeightBytes consumes.
// A block index found in a tensor name but outside [0, nLayer) (a malformed
// or non-standard file) falls back to the "other" bucket rather than
// crashing or silently growing the per-block arrays past the real layer
// count.
// Tensors above this size are listed one by one (TensorLayerBreakdown.
// large_tensors): a device whose largest buffer is smaller keeps them in RAM.
const LARGE_TENSOR_BYTES = 1024 * 1024 * 1024;
// ggml's ternary types, TQ1_0 (34) and TQ2_0 (35): listed one by one
// (TensorLayerBreakdown.ternary_tensors), since the CUDA / ROCm backends have
// no kernels for them.
const TERNARY_TYPES = new Set([34, 35]);

export function buildTensorLayerBreakdown(
  tensors: TensorSize[],
  nLayer: number,
  mtpLayers = 0,
  lazyRowTables = false,
  engramHeads: number | null = null
): TensorLayerBreakdown {
  // An encoder-only model (t5encoder) names its blocks enc.blk.N. Without this
  // they all count as "other" weights: umt5-xxl's 5.7 GiB stayed in RAM here
  // while llama.cpp b13171 put it on the GPU.
  const encoderOnly = !tensors.some((t) => /^(?:dec\.)?blk\./.test(t.name));
  const blockTensor = encoderOnly ? /^enc\.blk\.(\d+)\.(.+)$/ : BLOCK_TENSOR;
  if (!isPlausibleLayerCount(nLayer)) throw new RangeError(`implausible layer count ${nLayer}`);
  const dense = new Array(nLayer).fill(0);
  const moe = new Array(nLayer).fill(0);
  let embed = 0;
  let output = 0;
  let other = 0;
  let mtp = 0;
  let rowTables = 0;
  let rowBytes = 0;
  const kinds = new Set<string>();
  const vocab = tensors.find((t) => t.name === "token_embd.weight")?.rows;
  // The last mtpLayers blocks are the MTP head (n_layer counts them,
  // nextn_predict_layers says how many); bounded so a bad key cannot empty
  // the model.
  const mtpFrom = nLayer - Math.max(0, Math.min(Math.floor(mtpLayers) || 0, nLayer - 1));
  let maxDense = 0;
  let maxMoe = 0;
  let maxEmbed = 0;
  let maxOutput = 0;
  const ffnGate = new Array(nLayer).fill(0);
  const ffnUp = new Array(nLayer).fill(0);
  const ffnDown = new Array(nLayer).fill(0);
  const ffnTop = Array.from({ length: nLayer }, () => [0, 0]);
  let ffnRows = 0;
  const large: number[][] = [];
  const ternary: number[][] = [];
  // Matmul weights that carry their own weight-scale tensor ("X.weight" +
  // "X.scale" -- every NVFP4 weight does), counted with that scale. See
  // TensorLayerBreakdown.scaled_moe for why they matter.
  const names = new Set(tensors.map((t) => t.name));
  const sizeOf = new Map(tensors.map((t) => [t.name, t.size]));
  const scaledDense = new Array(nLayer).fill(0);
  const scaledMoe = new Array(nLayer).fill(0);
  let scaledOutput = 0;
  let anyScaled = false;
  for (const t of tensors) {
    if (!t.name.endsWith(".weight")) continue;
    const scaleName = t.name.slice(0, -".weight".length) + ".scale";
    if (!names.has(scaleName)) continue;
    const bytes = t.size + (sizeOf.get(scaleName) ?? 0);
    const blockMatch = blockTensor.exec(t.name);
    if (blockMatch) {
      const idx = Number(blockMatch[1]);
      if (!(Number.isInteger(idx) && idx >= 0 && idx < nLayer)) continue;
      if (isMoeExpertTensorName(blockMatch[2])) scaledMoe[idx] += bytes;
      else scaledDense[idx] += bytes;
      anyScaled = true;
    } else if (t.name.startsWith("output.")) {
      scaledOutput += bytes;
      anyScaled = true;
    }
  }

  for (const t of tensors) {
    const kind = rowTableKind(t.name, t.rows, vocab);
    if (kind) {
      rowTables += t.size;
      if (t.rows) rowBytes = Math.max(rowBytes, Math.ceil(t.size / t.rows));
      kinds.add(kind);
      continue;
    }
    const blockMatch = blockTensor.exec(t.name);
    if (blockMatch) {
      const idx = Number(blockMatch[1]);
      if (Number.isInteger(idx) && idx >= 0 && idx < nLayer) {
        const rest = blockMatch[2];
        if (idx >= mtpFrom) {
          mtp += t.size;
          continue;
        }
        if (rest.startsWith("ffn_gate")) ffnGate[idx] += t.size;
        else if (rest.startsWith("ffn_up")) ffnUp[idx] += t.size;
        else if (rest.startsWith("ffn_down")) ffnDown[idx] += t.size;
        if (t.size > LARGE_TENSOR_BYTES) large.push([idx, t.size, isMoeExpertTensorName(rest) ? 1 : 0]);
        if (t.type != null && TERNARY_TYPES.has(t.type))
          ternary.push([idx, t.size, isMoeExpertTensorName(rest) ? 1 : 0]);
        if (isMoeExpertTensorName(rest)) {
          moe[idx] += t.size;
          maxMoe = Math.max(maxMoe, t.size);
        } else {
          dense[idx] += t.size;
          maxDense = Math.max(maxDense, t.size);
          if (/^ffn_(up|gate|down)\./.test(rest)) {
            const top = ffnTop[idx];
            if (t.size > top[0]) {
              top[1] = top[0];
              top[0] = t.size;
            } else if (t.size > top[1]) top[1] = t.size;
            if (/^ffn_(up|gate)\./.test(rest) && t.rows) ffnRows = Math.max(ffnRows, t.rows);
          }
        }
        continue;
      }
      other += t.size;
      continue;
    }
    if (t.name.startsWith("token_embd.")) {
      embed += t.size;
      maxEmbed = Math.max(maxEmbed, t.size);
    } else if (t.name.startsWith("output_norm.") || t.name.startsWith("output.")) {
      output += t.size;
      maxOutput = Math.max(maxOutput, t.size);
      if (t.size > LARGE_TENSOR_BYTES) large.push([-1, t.size, 0]);
      if (t.type != null && TERNARY_TYPES.has(t.type)) ternary.push([-1, t.size, 0]);
    } else {
      other += t.size;
    }
  }

  // An engram's row count per token comes from the header; a per-layer
  // embedding table has one row per token.
  const tokenRows = kinds.has("engram") || kinds.has("unknown") ? engramHeads : kinds.has("ple") ? 1 : null;
  // Heads without any table: it lies in a file of its own. A stub (rowTableKind)
  // is the model's own tensor, so nothing is missing then.
  const external = !!engramHeads && rowTables === 0 && ![...names].some((n) => n.startsWith("per_layer_token_embd."));

  return {
    dense,
    moe,
    embed,
    output,
    other,
    max_dense: maxDense,
    max_moe: maxMoe,
    max_embed: maxEmbed,
    max_output: maxOutput,
    ffn_gate: ffnGate,
    ffn_up: ffnUp,
    ffn_down: ffnDown,
    ...(ffnRows > 0 ? { ffn_pair_max: Math.max(...ffnTop.map(([a, c]) => a + c)), ffn_rows: ffnRows } : {}),
    ...(mtp > 0 ? { mtp } : {}),
    ...(names.has("output.weight") ? { own_head: true } : {}),
    ...(large.length > 0 ? { large_tensors: large } : {}),
    ...(ternary.length > 0 ? { ternary_tensors: ternary } : {}),
    ...(rowTables > 0 ? { row_tables: rowTables } : {}),
    ...(rowTables > 0 && lazyRowTables ? { row_tables_lazy: true } : {}),
    ...(rowTables > 0 && rowBytes > 0 ? { row_tables_row_bytes: rowBytes } : {}),
    ...(rowTables > 0 && tokenRows ? { row_tables_token_rows: tokenRows } : {}),
    ...(external
      ? {
          row_tables_external: true,
          row_tables_token_rows: engramHeads!,
          row_tables_kind: "engram" as const,
          ...(lazyRowTables ? { row_tables_lazy: true } : {}),
        }
      : {}),
    // Only on files that have such weights, so every other row stays as it was.
    ...(anyScaled ? { scaled_dense: scaledDense, scaled_moe: scaledMoe, scaled_output: scaledOutput } : {}),
    ...(kinds.has("engram")
      ? { row_tables_kind: "engram" as const }
      : kinds.has("ple")
        ? { row_tables_kind: "ple" as const }
        : {}),
  };
}
