// Which weight bytes land on the GPU and which stay in system RAM for a given -ngl / --n-cpu-moe.

// Real on-disk byte sizes per tensor, bucketed by what placeWeightBytes below
// needs to place them: which transformer block (if any) each belongs to, and
// whether it's a MoE expert tensor (subject to --n-cpu-moe) or not. Built by
// app/worker/src/gguf.ts's readGgufInfo from each tensor_info entry's OWN
// declared byte offset -- consecutive tensors' offsets subtracted give the
// exact stored size regardless of quantization format, so this needs no
// per-type block-size table and never goes stale against a new GGUF quant
// format. Defined here (not gguf.ts) since it's consumed by placeWeightBytes
// below and by every client call site, none of which may import from
// worker/.
export interface TensorLayerBreakdown {
  // The file has its own output.weight. Absent on rows read before it existed.
  own_head?: boolean;
  // Bytes per transformer block (blk.N.*), index-aligned to block index N,
  // EXCLUDING any MoE expert tensors that block holds -- length n_layer.
  dense: number[];
  // MoE expert tensor (blk.N.ffn_*_exps.*) bytes per block, same indexing as
  // dense -- 0 for a block with no experts (dense model, or a hybrid
  // architecture's dense-only layers).
  moe: number[];
  // token_embd.* -- llama.cpp keeps this CPU-resident unless every
  // transformer block is itself GPU-resident (ngl >= n_layer), regardless of
  // how many layers are offloaded short of that.
  embed: number;
  // output_norm.* + output.* (or output.* alone when the model ties output
  // to token_embd, per architecture) -- llama.cpp's own "+1" pseudo-layer,
  // offloaded only once requested ngl exceeds n_layer.
  output: number;
  // Anything matched by neither bucket above (rope frequency tables, misc
  // top-level tensors) -- always treated as CPU-resident; typically tiny.
  other: number;
  // Largest single tensor among the blocks' dense tensors / routed-expert
  // tensors, and among token_embd.* / output.*. With layers on the CPU,
  // llama.cpp copies a CPU-resident matmul weight to the GPU for prompt
  // processing, so the compute buffer must hold the largest one
  // (shared/fitSimulate.ts). Absent on rows read before these existed.
  max_dense?: number;
  max_moe?: number;
  max_embed?: number;
  max_output?: number;
  // Dense FFN of the largest block: its two largest ffn_up/gate/down tensors
  // (bytes) and the FFN width (rows of ffn_up). With dense blocks on the CPU,
  // llama.cpp holds copies of two of them plus the f32 FFN activations
  // in the GPU compute buffer (shared/fitSimulate.ts).
  ffn_pair_max?: number;
  ffn_rows?: number;
  // Per block, bytes of the tensors whose name (after "blk.N.") starts with
  // ffn_gate (gate, gate_up, gate_inp, gate_shexp, gate_exps...), ffn_up and
  // ffn_down -- dense, shared and routed alike. These are the groups
  // llama.cpp's --fit moves off the GPU for the boundary layer of a MoE fit
  // (common/fit.cpp LAYER_FRACTION_GATE / UP / ATTN patterns), so the
  // simulation can move exactly what fit moves. Absent on rows read before
  // these existed.
  ffn_gate?: number[];
  ffn_up?: number[];
  ffn_down?: number[];
  // Bytes of the MTP (nextn) blocks, the last nextn_predict_layers blocks.
  // llama.cpp skips them ("unused tensor") unless MTP drafting is on, so they
  // are kept out of dense/moe. Qwen4-35B-A3B: block 40, ~460 MiB. Absent on
  // rows read before this existed (their dense/moe still hold these bytes).
  mtp?: number;
  // Bytes of per-row lookup tables that llama.cpp reads from a memory map a
  // few rows per token (per_layer_token_embd: Gemma-3n's per-layer
  // embeddings, Qwen4's engram). Kept out of `other`: they never reach the
  // GPU, and only the rows the context touches are resident in RAM. Absent on
  // older rows.
  row_tables?: number;
  // Every weight tensor over 1 GiB: [block, bytes, 1 if a routed expert
  // tensor], block -1 for the output head. A device whose largest buffer is
  // smaller (Vulkan maxBufferSize: 2 GiB on AMD's Windows driver) cannot run
  // ops on them, so llama.cpp keeps them in RAM (CPU or CPU_REPACK).
  large_tensors?: number[][];
  // Every block / output weight in a ternary type (TQ1_0, TQ2_0), same shape
  // as large_tensors. CUDA and ROCm cannot run them, so llama.cpp keeps them
  // on the CPU there; Vulkan, Metal and SYCL run them on the GPU.
  ternary_tensors?: number[][];
  // True when llama.cpp reads row_tables lazily (TENSOR_READ_LAZY: a few rows
  // per token from the map). Absent: it loads the whole table (Gemma-3n), so
  // all of it is resident in RAM.
  row_tables_lazy?: boolean;
  // What the row tables are, from their shape: "ple" (one row per token,
  // Gemma's per-layer embeddings) or "engram" (n-gram hash buckets).
  row_tables_kind?: "ple" | "engram";
  // Rows llama.cpp reads from the tables for one token: 1 for per-layer
  // embeddings, one per hash head for an engram (<arch>.ple.head_vocab_sizes).
  // Absent when the header does not say.
  row_tables_token_rows?: number;
  // Bytes of one row (of the longest, with several tables).
  row_tables_row_bytes?: number;
  // The model reads an engram its own files do not hold: llama.cpp needs the
  // table's GGUF beside it and refuses to load without one.
  row_tables_external?: boolean;
  // Per block (dense / routed experts) and for the output layer: bytes of
  // matmul weights stored with their own weight-scale tensor ("X.weight" +
  // "X.scale"; every NVFP4 weight has one), scale included. llama.cpp's
  // Vulkan backend (b12849) refuses any matmul whose weight has a scale
  // (ggml_backend_vk_device_supports_op: `if (ggml_get_src_scale(op, 0))
  // return false`), so the loader keeps these weights in ordinary RAM whatever
  // -ngl / -ot say. Measured: Inkling-2-Mini's NVFP4 experts of blocks 0-19,
  // 10935 MiB, were the "CPU model buffer" of every Vulkan load, -ngl 999
  // included; ROCm put them on the card. shared/fitSimulate.ts applies it.
  // Present only on files that have such weights.
  scaled_dense?: number[];
  scaled_moe?: number[];
  scaled_output?: number;
}

// llama.cpp reads the table rows of one micro-batch (-ub, 512 by default)
// together. A row is far shorter than a memory page, so each one costs a page
// (4 KiB; 16 KiB on Apple silicon, not modelled), or one more when it crosses
// a page's end.
const ROW_TABLE_UBATCH = 512;
const PAGE_BYTES = 4096;
// The most hash heads llama.cpp accepts (LLAMA_MAX_PLE_HEADS): the ceiling for
// a table whose header does not give their number.
const MAX_ENGRAM_HEADS = 64;

/** Rows of the lookup tables one token reads. */
export function rowTableTokenRows(b: TensorLayerBreakdown): number {
  return b.row_tables_token_rows ?? (b.row_tables_kind === "ple" ? 1 : MAX_ENGRAM_HEADS);
}

/** RAM a memory-mapped lookup table cannot do without: the pages one
 * micro-batch reads. The rest of the table can leave RAM at any time. Counted
 * in memory (llama.cpp b13412, one micro-batch of random tokens): Qwen4 32 MiB,
 * DeepSeek-V4.1 99 MiB, both as computed here. */
export function rowTablesMinBytes(b: TensorLayerBreakdown): number {
  if (!b.row_tables && !b.row_tables_external) return 0;
  const batch = rowTableTokenRows(b) * ROW_TABLE_UBATCH * (PAGE_BYTES + (b.row_tables_row_bytes ?? 0));
  return b.row_tables ? Math.min(b.row_tables, batch) : batch;
}

export interface WeightPlacementBytes {
  gpuBytes: number;
  cpuBytes: number;
}

// The accurate replacement for the flat file-size/layer-count average
// (./vramNeed.ts's estimateVramNeededMibFlat):
// places every real tensor bucket according to llama.cpp's OWN documented
// offload rules (confirmed against its source, see the PR/issue discussion
// on input-embedding placement), not an assumption that every layer is the
// same size.
//
//   - dense block tensors: GPU iff the block is among the LAST `ngl` blocks
//     (llama.cpp's i_gpu_start = n_layer - ngl; layers closer to the output
//     offload first as ngl grows).
//   - MoE expert tensors: forced CPU for the FIRST `nCpuMoe` blocks
//     regardless of the dense rule (--n-cpu-moe), otherwise follow the same
//     dense rule as their block's other tensors.
//   - token_embd: GPU only once EVERY transformer block is GPU-resident
//     (ngl >= nLayer) -- llama.cpp keeps it CPU otherwise, since there's
//     little benefit to offloading a lookup-only tensor short of that.
//   - output/output_norm: GPU only once ngl exceeds nLayer (this codebase's
//     own "+1" convention for the output pseudo-layer, e.g.
//     ResultRow.total_model_layers).
//   - other: always CPU (typically tiny -- rope frequency tables etc.).
export function placeWeightBytes(
  breakdown: TensorLayerBreakdown,
  nLayer: number,
  ngl: number,
  nCpuMoe = 0
): WeightPlacementBytes {
  const clampedNgl = Math.max(0, Math.min(Math.round(ngl), nLayer + 1));
  const gpuBlocks = Math.min(clampedNgl, nLayer);
  const gpuFrom = nLayer - gpuBlocks; // blocks [gpuFrom, nLayer) are GPU-resident
  let gpuBytes = 0;
  let cpuBytes = 0;
  // Blocks past the breakdown's own arrays hold nothing; never loop further,
  // whatever nLayer claims (an implausible n_layer would otherwise spin here
  // for billions of iterations).
  const blocks = Math.min(nLayer, Math.max(breakdown.dense.length, breakdown.moe.length));
  for (let i = 0; i < blocks; i++) {
    const dense = breakdown.dense[i] ?? 0;
    const moe = breakdown.moe[i] ?? 0;
    const onGpu = i >= gpuFrom;
    if (onGpu) gpuBytes += dense;
    else cpuBytes += dense;
    // --n-cpu-moe pins this block's experts to CPU regardless of the dense
    // rule above, but only when that block would otherwise be GPU-resident --
    // a block the dense rule already sends to CPU needs no separate pin.
    if (onGpu && i < nCpuMoe) cpuBytes += moe;
    else if (onGpu) gpuBytes += moe;
    else cpuBytes += moe;
  }
  if (gpuBlocks >= nLayer) gpuBytes += breakdown.embed;
  else cpuBytes += breakdown.embed;
  if (clampedNgl > nLayer) gpuBytes += breakdown.output;
  else cpuBytes += breakdown.output;
  cpuBytes += breakdown.other + (breakdown.row_tables ?? 0);
  return { gpuBytes, cpuBytes };
}

// True when the model has no separate output.weight: llama.cpp reuses
// token_embd as the output matrix, so `output` holds only the tiny
// output_norm while `embed` is the whole vocab matrix.
export function hasTiedOutput(b: TensorLayerBreakdown): boolean {
  // A file with its own output.weight uses it, however small the head is
  // (Qwen3-TTS: a 3 072-row codec head beside a 155 008-row embedding).
  return !b.own_head && b.embed > 0 && b.output < b.embed * 0.1;
}

// Where llama.cpp really puts the weights, checked against its own per-device
// memory table (Vulkan b9058, 14 files):
//   - token_embd is an input-layer lookup and stays in system RAM, even at
//     full offload;
//   - a model with tied output also gets a duplicate of it on the GPU once
//     the output layer is offloaded (ngl > nLayer), so that copy counts in
//     BOTH pools;
//   - an untied model's separate output.weight goes to the GPU at ngl > nLayer
//     (already how placeWeightBytes handles `output`).
// placeWeightBytes (used by the worker's probes) still puts the embedding on
// the GPU at ngl >= nLayer, which overstates VRAM by one embedding for untied
// models; this is the corrected split for fit verdicts. A lookup table counts
// for what it cannot do without (rowTablesMinBytes), or whole with
// `wholeRowTables`: integrated GPUs load without a memory map.
export function placeWeightPools(
  breakdown: TensorLayerBreakdown,
  nLayer: number,
  ngl: number,
  nCpuMoe = 0,
  wholeRowTables = false
): WeightPlacementBytes {
  const base = placeWeightBytes(breakdown, nLayer, ngl, nCpuMoe);
  const clamped = Math.max(0, Math.min(Math.round(ngl), nLayer + 1));
  let gpuBytes = base.gpuBytes;
  let cpuBytes = base.cpuBytes;
  if (!wholeRowTables) cpuBytes += rowTablesMinBytes(breakdown) - (breakdown.row_tables ?? 0);
  if (Math.min(clamped, nLayer) >= nLayer) {
    gpuBytes -= breakdown.embed;
    cpuBytes += breakdown.embed;
  }
  if (hasTiedOutput(breakdown) && clamped > nLayer) gpuBytes += breakdown.embed;
  return { gpuBytes, cpuBytes };
}
