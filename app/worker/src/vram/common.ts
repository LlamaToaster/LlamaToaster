// What every GPU memory reader returns, and the helpers they share.

import { execFile } from "node:child_process";
import { promisify } from "node:util";
import type { GpuMemoryAccuracyLevel, GpuMemoryMeasurementSource } from "../../../../shared/types.js";

export const execFileAsync = promisify(execFile);
// 5000 previously -- raised for headroom around Windows' Get-Counter path
// (readWindowsUsedMib in windows.ts), whose cold-start cost (spawning powershell.exe
// + the "GPU Adapter Memory" performance-counter provider's own first-use
// init) was confirmed live to occasionally exceed 5s on a freshly started
// worker process, silently reporting vram_free_before as "unavailable" for
// that one call. app/worker/src/index.ts now also fires a warm-up call at
// startup so this mostly shouldn't matter in practice, but a wider margin
// here is a cheap second line of defense (every other exec call using this
// constant normally completes in well under 1s either way, so raising it
// doesn't meaningfully slow down a genuine "tool isn't installed" failure).
export const EXEC_TIMEOUT_MS = 10_000;
export const BYTES_PER_MIB = 1024 * 1024;

export interface GpuMemoryValue {
  mib: number | null;
  accuracy: GpuMemoryAccuracyLevel;
  source: GpuMemoryMeasurementSource | null;
}

export interface GpuMemoryReading {
  // Capacity (whole adapter).
  total: GpuMemoryValue;
  // Whole-adapter usage -- every process on the GPU combined (the desktop,
  // other apps, this benchmark), never process-isolated.
  used: GpuMemoryValue;
  // Whole-adapter SYSTEM-RAM-backed GPU memory -- every process's WDDM
  // "Shared Usage" on this card combined; the shared-memory counterpart of
  // `used`. Read on Windows (CUDA only alongside a pid) and on Linux amdgpu.
  // Absent, not 0, wherever it was not read.
  usedShared?: GpuMemoryValue;
  // This worker's own benchmark child process's usage -- only present on
  // backends/platforms with a per-process reading (nvidia-smi compute-apps,
  // Windows' WDDM "GPU Process Memory" counter, rocm-smi --showpids /
  // amdgpu fdinfo), and only once a pid exists AND the driver has caught up
  // to that process's allocations. Absent = "no per-process reading
  // available" (which is different from a measured 0, and is why this is an
  // optional field rather than a nullable one: a fallback that silently
  // reports the whole adapter as "the process's usage" is exactly the
  // mislabeling the accuracy/source fields exist to prevent).
  process?: GpuMemoryValue;
  // The same process's SYSTEM-RAM-backed GPU allocation -- Windows' WDDM
  // "GPU Process Memory \ Shared Usage" counter (a distinct PDH category from
  // Dedicated Usage above, confirmed live on this machine's Radeon RX 6600 XT
  // -- see the comment on readWindowsUsedMib), or Linux amdgpu's GTT domain
  // via /proc/<pid>/fdinfo's drm-memory-gtt entries -- the same DRM
  // accounting `process` above reads for the VRAM domain. This is the
  // measured answer to "how much did the OS silently spill into system RAM
  // instead of erroring" -- shared/vramEstimate.ts's isVramDiscrepancy only
  // ever INFERRED that from a needed-vs-peak gap; a `processShared` reading
  // sees it directly. Absent (not a measured 0) wherever no such counter/file
  // exists at all: CUDA-on-Linux has no OS-level silent-paging mechanism to
  // read here (an oversubscribed cudaMalloc there fails outright rather than
  // falling back), and Metal has no discrete/shared split to begin with.
  processShared?: GpuMemoryValue;
}

export function unavailable(): GpuMemoryValue {
  return { mib: null, accuracy: "unavailable", source: null };
}

export function reading(
  mib: number | null,
  accuracy: GpuMemoryAccuracyLevel,
  source: GpuMemoryMeasurementSource
): GpuMemoryValue {
  return mib == null ? unavailable() : { mib, accuracy, source };
}

export const UNAVAILABLE_READING: GpuMemoryReading = { total: unavailable(), used: unavailable() };
export interface VramSample {
  totalMib: number | null;
  usedMib: number | null;
}

export const NULL_SAMPLE: VramSample = { totalMib: null, usedMib: null };
