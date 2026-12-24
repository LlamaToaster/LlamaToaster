// llama.cpp releases, installed builds, and matching a CUDA build to a driver.

// --- llama.cpp build management ---

export interface LlamaCppAsset {
  name: string;
  download_url: string;
  size_bytes: number;
}

export interface LlamaCppRelease {
  tag: string;
  published_at: string;
  assets: LlamaCppAsset[];
  // CUDA runtime redistributables ("cudart-llama-bin-win-cuda-12.4-x64.zip"
  // etc.) keyed by the llama asset they belong to -- these zips carry the
  // cublas/cudart DLLs a Windows CUDA build needs next llama-bench.exe, and
  // without them a CUDA binary can't even load (it doesn't "fall back to
  // CPU", it dies with a missing-DLL error). Deliberately NOT part of
  // `assets` above: everything that iterates that list (install pickers,
  // assetMatchesWorker, the client's per-release rows) expects exactly one
  // installable binary per backend variant, and cudart is a companion
  // download resolved server-side at enqueue time (see buildInstallPayload).
  // Absent when a release ships no matching cudart zip (every non-Windows
  // platform today).
  cudart_assets?: Record<string, LlamaCppAsset>;
}

export interface InstalledBuild {
  tag: string;
  asset_name: string;
  installed_at: number;
  active: boolean;
  // Resolved local paths to the installed build's llama-bench/llama-server
  // binaries -- see worker/src/llama-builds.ts's InstalledBuildInfo, which
  // has always had these; they just weren't previously serialized onto the
  // wire-facing shape. The pull-queue worker (MULTIUSER_PLAN.md §1.9) needs
  // them to resolve a QueueJob's `llama_cpp_build` tag to an actual binary to
  // run, without a live round trip back to the server. There is no
  // `InstalledBuild.backend` field -- matching an installed build to a
  // requested backend is done by tag/asset_name (see
  // assetMatchesWorker), never by a stored backend string.
  bench_path?: string;
  server_path?: string;
  // llama-fit-params next to llama-server, present only when its --help lists
  // --fit-target (b7xxx+). Absent = the fit map can't run on this build.
  fit_params_path?: string;
  // Set when this build was installed together with its matching CUDA
  // runtime redistributable (cudart-*.zip extracted alongside the binaries) --
  // informational only, see InstallBuildJobPayload.cudart_name.
  cudart_name?: string;
}

// --- CUDA asset-variant matching (which cudart/download variant fits a box) ---

export interface CudaVariant {
  major: number;
  minor: number;
}

// "llama-b10612-bin-win-cuda-12.4-x64.zip" -> {major:12, minor:4}; null for
// every non-CUDA asset (cpu/vulkan/rocm/...). Tolerant to where "cuda"
// appears in the name, but requires a major.minor pair -- bare "cuda" tokens
// don't exist in real release names.
export function extractCudaVariant(assetName: string): CudaVariant | null {
  const m = /(?:^|[-_.])cuda-(\d+)\.(\d+)(?:[-_.]|$)/i.exec(assetName);
  return m ? { major: Number(m[1]), minor: Number(m[2]) } : null;
}

// Whether an installed driver can run a CUDA build of the given toolkit
// version. driverCudaVersion is nvidia-smi's "CUDA Version: X.Y" -- the max
// toolkit the driver itself supports (NOT whatever runtime happens to be
// installed). Within one major version, newer-minor builds still run on
// older-minor drivers via CUDA's forward-minor compatibility guarantees, so
// the comparison that matters is: build's (major, minor) <= driver's.
// Unknown/unparseable driver info conservatively reports true -- better to
// offer everything than to wrongly hide installable builds; the server-side
// sort (sortAssetsForWorker) keeps the safest variant first in that case.
export function cudaDriverSupports(driverCudaVersion: string | null | undefined, v: CudaVariant): boolean {
  if (!driverCudaVersion) return true;
  const m = /^(\d+)\.(\d+)/.exec(driverCudaVersion.trim());
  if (!m) return true;
  const dmaj = Number(m[1]);
  const dmin = Number(m[2]);
  return v.major < dmaj || (v.major === dmaj && v.minor <= dmin);
}

// Orders a release's already platform/backend-filtered assets best-first for
// one specific machine:
//   1. CUDA variants the driver can run -- newest toolkit first, or OLDEST
//      first when no driver info is known (an unprobed box is likelier to be
//      old/misconfigured than bleeding-edge, and cuda-12.x loads on any
//      driver >= ~527 while cuda-13.x needs >= ~580, so oldest-first is the
//      safe default)
//   2. everything else, original order preserved
//   3. CUDA variants too new for the driver, oldest first
// Callers that take assets[0] (install pickers, auto-install at run time)
// then get the right variant with no further logic: e.g. with a CUDA-12.7
// driver, cuda-13.3 drops below cuda-12.4 instead of being picked blind.
// With no CUDA assets at all this is the identity (a fresh array copy).
export function sortAssetsForWorker<T extends LlamaCppAsset>(assets: T[], driverCudaVersion?: string | null): T[] {
  const known = typeof driverCudaVersion === "string" && /^(\d+)\.(\d+)/.test(driverCudaVersion.trim());
  const rank = (a: T): number => {
    const v = extractCudaVariant(a.name);
    if (!v) return 1;
    if (!known) return 0; // unknown driver: every variant is a candidate
    return cudaDriverSupports(driverCudaVersion, v) ? 0 : 2;
  };
  // Newest-first once the driver is known, oldest-first when it isn't.
  // Within the incompatible tail (rank 2) it's always oldest-first -- if
  // nothing can run, the closest-to-running variant is the least useless
  // one to look at.
  const dirFor = (r: number): 1 | -1 => (r === 0 && !known ? 1 : r === 0 ? -1 : 1);
  return [...assets].sort((x, y) => {
    const rx = rank(x);
    const ry = rank(y);
    if (rx !== ry) return rx - ry;
    if (rx === 1) return 0;
    const dir = dirFor(rx);
    const vx = extractCudaVariant(x.name)!;
    const vy = extractCudaVariant(y.name)!;
    if (vx.major !== vy.major) return vx.major > vy.major ? dir : -dir;
    if (vx.minor !== vy.minor) return vx.minor > vy.minor ? dir : -dir;
    return 0;
  });
}
