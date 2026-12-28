// NVIDIA: nvidia-smi's whole-adapter and per-process readings, the cuda
// backend's reader, and the driver banner.

import { platform as osPlatform } from "node:os";
import {
  EXEC_TIMEOUT_MS,
  execFileAsync,
  reading,
  type GpuMemoryReading,
  type GpuMemoryValue,
  type VramSample,
} from "./common.js";
import { readWindowsCudaMemory } from "./windows.js";

export async function readNvidiaSmiVram(): Promise<VramSample | null> {
  try {
    const { stdout } = await execFileAsync(
      "nvidia-smi",
      ["--query-gpu=memory.total,memory.used", "--format=csv,noheader,nounits"],
      // windowsHide: keep this child off the worker's visible console -- same
      // reasoning as binary-probe.ts's helpText (console children inherit the
      // parent console when not hidden, letting them reconfigure it).
      { timeout: EXEC_TIMEOUT_MS, windowsHide: true }
    );
    // One line per GPU -- only the first is read, matching this app's
    // existing single-GPU-per-worker assumption elsewhere.
    const line = stdout.trim().split("\n")[0] ?? "";
    const [totalStr, usedStr] = line.split(",").map((s) => s.trim());
    const totalMib = Number(totalStr);
    const usedMib = Number(usedStr);
    if (!Number.isFinite(totalMib) || !Number.isFinite(usedMib)) return null;
    return { totalMib, usedMib };
  } catch {
    // nvidia-smi missing (no NVIDIA GPU/driver on this box) is the expected
    // case on an AMD/Intel worker -- not an error, just try the next vendor.
    return null;
  }
}
// ---------------------------------------------------------------------------
// CUDA: nvidia-smi --query-compute-apps is NVML's own per-process memory
// accounting exposed as a stable, long-documented CLI, preferred over the
// whole-adapter reading per the spec's own "prefer process-specific"
// requirement. Under WDDM it has no per-process figure at all ("[N/A]",
// confirmed live on driver 436.30 and 582.66), so on Windows the process
// reading falls back to WDDM's own per-process Dedicated Usage -- see
// windowsCudaProcessMemoryCommand for how that was verified. `used` stays the
// whole-adapter reading (reported separately from `process` below -- the two
// are different numbers, and collapsing them into one hybrid field is what
// made the old "vram_peak" mean different things on different backends).
export async function readCudaGpuMemory(pid: number | undefined): Promise<GpuMemoryReading> {
  const wholeAdapter = await readNvidiaSmiWholeAdapter();
  const totalReading = reading(wholeAdapter?.totalMib ?? null, "exact", "driver_reported_memory");
  const usedReading = reading(wholeAdapter?.usedMib ?? null, "high", "driver_reported_memory");
  let usedSharedReading: GpuMemoryValue | undefined;
  let processReading: GpuMemoryValue | undefined;
  let processSharedReading: GpuMemoryValue | undefined;
  if (pid != null) {
    // NVML/nvidia-smi has no counterpart to WDDM's "Shared Usage" -- the
    // sysmem-fallback bytes an oversubscribed CUDA allocation silently
    // spills to (NVIDIA Control Panel's own "CUDA - Sysmem Fallback Policy")
    // are invisible to nvidia-smi entirely, per process and per adapter alike.
    // Windows' own WDDM performance counters are vendor-agnostic though, so
    // they are read on Windows only (Linux CUDA has no equivalent silent-paging
    // mechanism to read -- see GpuMemoryReading.processShared's own doc comment).
    const [processUsedMib, wddm] = await Promise.all([
      readNvidiaSmiProcessUsed(pid),
      osPlatform() === "win32" ? readWindowsCudaMemory(pid) : Promise.resolve(null),
    ]);
    // null = no source attributed this process yet (nvidia-smi's compute-apps
    // polling or the WDDM instance lags a fresh spawn) -- no process reading
    // this tick, not a measured 0.
    const dedicatedMib = processUsedMib ?? wddm?.dedicatedMib ?? null;
    if (dedicatedMib != null) processReading = reading(dedicatedMib, "exact", "process_gpu_usage");
    if (wddm?.sharedMib != null) processSharedReading = reading(wddm.sharedMib, "exact", "process_gpu_usage");
    // Same accuracy/source label as `used`: a driver-reported whole-adapter
    // figure, every process on the card included.
    if (wddm?.adapterSharedMib != null) {
      usedSharedReading = reading(wddm.adapterSharedMib, "high", "driver_reported_memory");
    }
  }
  return {
    total: totalReading,
    used: usedReading,
    ...(usedSharedReading ? { usedShared: usedSharedReading } : {}),
    ...(processReading ? { process: processReading } : {}),
    ...(processSharedReading ? { processShared: processSharedReading } : {}),
  };
}

async function readNvidiaSmiWholeAdapter(): Promise<VramSample | null> {
  return readNvidiaSmiVram();
}

// One line per (pid, used_memory) pair currently allocating GPU compute
// memory, e.g. "12345, 2048" -- matched against the spawned llama-bench/
// llama-server child's own pid. Empty output (not an error) when nothing is
// currently using the GPU for compute, or when this specific process hasn't
// been picked up by nvidia-smi's own polling yet.
export async function readNvidiaSmiProcessUsed(pid: number): Promise<number | null> {
  try {
    const { stdout } = await execFileAsync(
      "nvidia-smi",
      ["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
      { timeout: EXEC_TIMEOUT_MS }
    );
    for (const line of stdout.trim().split("\n")) {
      if (!line.trim()) continue;
      const [pidStr, usedStr] = line.split(",").map((s) => s.trim());
      if (Number(pidStr) === pid) {
        const usedMib = Number(usedStr);
        return Number.isFinite(usedMib) ? usedMib : null;
      }
    }
    return null;
  } catch {
    return null;
  }
}

export interface NvidiaDriverInfo {
  driverVersion: string;
  // The maximum CUDA version this DRIVER supports -- not the CUDA runtime
  // version the llama.cpp binary was built against (that side shows up in
  // the process's own stderr, see bench.ts's extractCudaDiagnosticLines).
  // Juxtaposing both is how a too-old-driver-for-this-build mismatch gets
  // ruled in/out from the log alone.
  cudaVersion: string;
}

// Plain `nvidia-smi` (no args) banner, e.g.
//   | NVIDIA-SMI 566.36       Driver Version: 566.36       CUDA Version: 12.7 |
// parsed for exactly those two figures. Best-effort diagnostics for the
// VRAM-discrepancy postmortem -- null whenever nvidia-smi is missing/fails
// (non-NVIDIA worker) or the banner shape ever changes.
export async function readNvidiaDriverInfo(): Promise<NvidiaDriverInfo | null> {
  try {
    const { stdout } = await execFileAsync("nvidia-smi", [], { timeout: EXEC_TIMEOUT_MS });
    const m = /Driver Version:\s*(\S+)\s+CUDA Version:\s*(\S+)/.exec(stdout);
    return m ? { driverVersion: m[1], cudaVersion: m[2] } : null;
  } catch {
    return null;
  }
}
