// Which pooled sparse attention path llama.cpp takes on a machine
// (FitSimInput.pooledAttention). Shared by the app (from the worker's report)
// and the browser extension (from the worker's file, through the native helper).
//
// From b13156 (ggml-org/llama.cpp#33007) pooled sparse attention (QSA,
// qwen4exp) reads K/V through the selection's row lists when the backend runs
// FLASH_ATTN_EXT with them. Whether it does depends on the build, the backend,
// flash attention and the GPU (ggml-cuda only on NVIDIA from Turing on, b13171
// fattn.cu), so the worker asks llama.cpp itself (app/worker/src/kvRows.ts).
// Without that answer the estimate keeps the mask path measured on Vulkan and
// ROCm, which counts more than either CUDA path: no guess from the GPU's name.

export type PooledAttention = "kv_rows" | "cuda_mask";

/**
 * kvRows: llama.cpp's answer for the machine's build (HardwareInfo.kv_rows).
 * true: row lists. false on CUDA: the mask with CUDA's cheaper scoring and no
 * copy of a CPU layer's cache (measured on an MX150, b13171). Anything else:
 * undefined, the default mask path.
 */
export function pooledAttentionFor(
  backend: string | null | undefined,
  kvRows: boolean | null | undefined
): PooledAttention | undefined {
  if (kvRows === true) return "kv_rows";
  if (kvRows === false && /cuda/i.test(backend ?? "")) return "cuda_mask";
  return undefined;
}
