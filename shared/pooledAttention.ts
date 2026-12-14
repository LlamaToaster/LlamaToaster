// Which pooled sparse attention path llama.cpp's CUDA backend takes on an
// NVIDIA GPU (FitSimInput.pooledAttention). Shared by the app (the worker's
// GPU) and the browser extension (the browser's GPU).
//
// Since d521ac5 (#33007) pooled sparse attention (QSA, qwen4exp) reads K/V
// through the selection's row lists when the backend runs FLASH_ATTN_EXT with
// them. ggml-cuda (fattn.cu, ggml_cuda_get_best_fattn_kernel, b13171) does
// only on NVIDIA with turing_mma_available, compute capability 7.5 and up;
// elsewhere llama.cpp logs "Flash Attention over K/V rows not supported" and
// keeps the mask (MX150, 6.1). ROCm, Vulkan and Metal have no row-list kernel.

export type PooledAttention = "kv_rows" | "cuda_mask";

export interface NvidiaGpu {
  /** The GPU's name: "NVIDIA GeForce RTX 3090", "GeForce MX150", ... */
  name?: string | null;
  /** WebGPU's adapter architecture ("pascal", "turing", "ampere", ...). */
  architecture?: string | null;
  /** CUDA compute capability, e.g. 8.6. */
  computeCap?: number | null;
}

const TURING_CC = 7.5;
const NEW_ARCHES = /^(turing|ampere|ada|lovelace|hopper|blackwell|rubin)/i;
const OLD_ARCHES = /^(pascal|maxwell|kepler|fermi|volta)/i;

// Names of NVIDIA GPUs older than Turing (compute capability below 7.5),
// Volta included: GeForce GTX 9xx / 10xx, GT 10xx, MX1xx-MX3xx, the GTX TITAN
// X / Xp and TITAN V, Quadro K / M / P / GV, Tesla K / M / P / V and their
// data-centre names. Checked after the RTX names (TITAN RTX, Quadro RTX are
// Turing).
const OLD_NAMES =
  /\bGTX\s*(9\d\d|10\d\d|TITAN)\b|\bGT\s*10\d\d\b|\bMX\s*[123]\d\d\b|\bTITAN\s*(X|Xp|V)\b|\bQuadro\s*(K|M|P|GV)\d|\bTesla\s*[KMPV]\d|\b(K80|M40|M60|P4|P40|P100|V100)\b/i;
// Turing and newer: anything RTX, GTX 16xx, MX450 / MX5xx, T4 / T-series
// workstation cards, and the A / L / H / B data-centre cards.
const NEW_NAMES = /\bRTX\b|\bGTX\s*16\d\d\b|\bMX\s*(4[5-9]\d|5\d\d)\b|\bT(4|400|500|550|600|1000|1200|2000)\b|\b[ALHB]\d{1,3}\b|\bGB\d{2,3}\b/i;

/** Whether llama.cpp's CUDA backend reads K/V through row lists on this
 * NVIDIA GPU: true from Turing on, false before, null when nothing tells. */
export function nvidiaKvRows(gpu: NvidiaGpu): boolean | null {
  if (gpu.computeCap != null && gpu.computeCap > 0) return gpu.computeCap >= TURING_CC;
  const arch = gpu.architecture?.trim() ?? "";
  if (NEW_ARCHES.test(arch)) return true;
  if (OLD_ARCHES.test(arch)) return false;
  const name = gpu.name ?? "";
  if (/\bRTX\b/i.test(name)) return true;
  if (OLD_NAMES.test(name)) return false;
  if (NEW_NAMES.test(name)) return true;
  return null;
}

/** FitSimInput.pooledAttention for llama.cpp's CUDA backend on this NVIDIA
 * GPU. Undefined when the GPU is not recognised: the default mask path then
 * over-counts on either kind (Turing+ by up to ~1.6 GiB at 1M context,
 * Pascal by ~0.5 GiB), the safe side. */
export function cudaPooledAttention(gpu: NvidiaGpu): PooledAttention | undefined {
  const rows = nvidiaKvRows(gpu);
  return rows == null ? undefined : rows ? "kv_rows" : "cuda_mask";
}
