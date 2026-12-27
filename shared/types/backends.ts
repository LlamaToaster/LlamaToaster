// llama.cpp backends: their names, which one a machine should use, and which release file is for which.

import { COMMUNITY_ROCM_GPUS, gpuNameInList, isRocmSupportedGpu, type RocmSupportList } from "../rocmSupport.js";

// Well-known values used for auto-detection's own guess (see
// app/worker/src/hardware.ts's detectBackend) and as UI suggestions -- NOT an
// exhaustive allowlist. Backend itself is a plain string (below): any value
// is accepted end-to-end, matched against release asset names generically
// (see app/server/src/github-releases.ts), so a future llama.cpp release adding
// a new backend variant works without a code change here.
export const KNOWN_BACKENDS = [
  "cpu",
  "vulkan",
  "cuda",
  "rocm",
  "sycl",
  "opencl-adreno",
  "openvino",
] as const;

export type Backend = string;

// Best-effort default when a worker's config.json doesn't pin a `backend`.
// Only a guess -- an explicit value in config.json always overrides this,
// see app/worker/src/index.ts's startup logic. Picks among KNOWN_BACKENDS above;
// a user who wants something this heuristic doesn't know about (or gets
// wrong for their exact hardware) can always set `backend` explicitly
// instead -- see app/server/src/github-releases.ts's generic asset matching,
// which accepts any backend string, not just these.
//
// macOS is a hard special case, confirmed against a real llama.cpp release's
// asset list (ggml-org/llama.cpp): it ships exactly "macos-arm64"/"macos-x64"
// with no vulkan/cuda/rocm variant whatsoever -- Metal is just baked into
// that one build (macOS only has the one GPU API to begin with, unlike
// Windows/Linux which support several competing ones). Reporting "vulkan"
// there (as an earlier version of this function did, based only on "a GPU
// exists") pointed a Mac at zero installable assets. So macOS always
// resolves to `cpu` regardless of GPU vendor -- the bucket its one real
// build actually falls into.
//
// win32/linux: NVIDIA gets `cuda` (broad CUDA compatibility across
// virtually every NVIDIA GPU, unlike AMD's much narrower ROCm support below
// -- note current ubuntu releases ship no cuda asset at all, so this guess
// can come up empty on a Linux+NVIDIA worker specifically until upstream
// adds one back). AMD gets `rocm` only when the specific detected model is
// one ROCm actually supports (see shared/rocmSupport.ts -- checked per
// platform against AMD's own support tables, which the server re-fetches daily
// and callers pass in as `rocmSupport`; omitted, a built-in snapshot is used);
// otherwise `vulkan`, same as any other detected GPU (Intel, unrecognized
// AMD, ...) -- the broadest cross-vendor option that reliably works. No GPU
// at all falls back to `cpu`.
//
// Originally worker-only (app/worker/src/hardware.ts, still re-exported from
// there for that file's own callers) -- moved here so app/client/src/pages/
// CustomTest.tsx can run the exact same per-GPU logic client-side, instantly,
// when a user picks a specific GPU: see backendVisibleGpus in hardware.ts for the
// inverse operation (given a backend, which already-detected GPUs can it
// see) and shared/types.ts's own TriggerPayload.main_gpu_backend for how a
// mismatch between the two gets resolved into an install+run override.
export function detectBackend(
  platform: string,
  gpu: { vendor: string; model: string }[],
  rocmSupport?: RocmSupportList
): Backend {
  if (platform === "darwin") return "cpu";
  const text = gpu.map((g) => `${g.vendor} ${g.model}`.toLowerCase()).join(" ");
  if (text.includes("nvidia")) return "cuda";
  const amdGpu = gpu.find((g) => /amd|advanced micro devices/i.test(g.vendor));
  if (amdGpu && isRocmSupportedGpu(amdGpu.model, platform, rocmSupport)) return "rocm";
  if (gpu.length > 0) return "vulkan";
  return "cpu";
}

// A llama.cpp release asset that is a ROCm/HIP build ("...-win-rocm-7.14-x64.zip",
// "...-bin-win-hip-radeon-x64.zip", older "hipblas" naming). Token-matched so a
// stray "hip" inside another word can't trip it.
// The backend a release asset was built for, from its name alone: every
// accelerated build names itself, a plain CPU build names none. Null for a
// name that is not a release asset at all (a hand-imported build is listed as
// "(imported)"), which says nothing either way.
export function backendOfAsset(assetName: string): Backend | null {
  const name = assetName.toLowerCase();
  if (!/\.(zip|tar\.gz|tgz)$/.test(name)) return null;
  if (name.includes("vulkan")) return "vulkan";
  if (name.includes("cuda")) return "cuda";
  if (isRocmAssetName(name)) return "rocm";
  if (name.includes("sycl")) return "sycl";
  if (name.includes("openvino")) return "openvino";
  if (name.includes("opencl")) return "opencl-adreno";
  return "cpu";
}

export function isRocmAssetName(assetName: string): boolean {
  return /(?:^|[-_.])(?:rocm|hip|hipblas)(?:[-_.]|$)/i.test(assetName);
}

// The first AMD GPU on a machine that is on the curated "not officially
// supported, community reports ROCm works" list for its platform
// (COMMUNITY_ROCM_GPUS) -- what the notice on the Workers page names. Only
// those cards; any other AMD GPU (or a platform with no ROCm builds, i.e.
// macOS) gets no notice.
export function findCommunityRocmGpu<T extends { vendor: string; model: string }>(gpu: T[], platform: string): T | null {
  if (platform !== "win32" && platform !== "linux") return null;
  const markers = COMMUNITY_ROCM_GPUS[platform];
  return gpu.find((g) => /amd|advanced micro devices/i.test(g.vendor) && gpuNameInList(g.model, markers)) ?? null;
}
