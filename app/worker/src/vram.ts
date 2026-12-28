import { platform as osPlatform } from "node:os";
import type { Backend } from "../../../shared/types.js";
export type { GpuMemoryReading, GpuMemoryValue } from "./vram/common.js";
export {
  parseLabeledCounterOutput,
  parseWindowsCudaMemoryOutput,
  windowsCudaMemoryCommand,
  windowsUsedMemoryCommand,
  type WindowsCudaGpuMemory,
} from "./vram/windows.js";
export { readNvidiaDriverInfo, type NvidiaDriverInfo } from "./vram/nvidia.js";

import {
  NULL_SAMPLE,
  UNAVAILABLE_READING,
  reading,
  type GpuMemoryReading,
  type GpuMemoryValue,
  type VramSample,
} from "./vram/common.js";
import { readWindowsVram } from "./vram/windows.js";
import { readCudaGpuMemory, readNvidiaSmiProcessUsed, readNvidiaSmiVram } from "./vram/nvidia.js";
import {
  readAmdgpuFdinfoGtt,
  readAmdgpuFdinfoVram,
  readAmdgpuSysfsGttUsedMib,
  readAmdgpuSysfsVram,
  readRocmGpuMemory,
} from "./vram/amd.js";
import { readDarwinGpuMemory } from "./vram/darwin.js";

// Live VRAM usage has no single cross-platform source, and no single
// accuracy tier either -- systeminformation's own `memoryTotal`/`memoryUsed`
// fields (what sampler.ts used to rely on exclusively) are simply absent for
// some real vendor/OS combos -- confirmed live against a Radeon RX 6600 XT on
// Windows, where si.graphics() returns `vram: 8176` (a static total) but
// `memoryTotal`/`memoryUsed` both undefined, so nothing was ever reported.
// readGpuMemory below dispatches per declared backend (not just per OS) so
// each gets the collection strategy -- and the honest accuracy/provenance
// label -- it actually deserves. See shared/types.ts's
// GpuMemoryAccuracyLevel/GpuMemoryMeasurementSource for what the labels mean.
//
// This file dispatches and keeps the generic path; the Windows, NVIDIA, AMD
// and Apple readers live in vram/. Callers and test mocks use this file.

// The one entry point every caller (app/worker/src/sampler.ts) uses. `pid` is
// the spawned llama-bench/llama-server child's pid when known (the interval
// sampler has one; the pre-spawn baseline capture never does, since the
// process doesn't exist yet -- which is exactly why free_start can never be
// "exact"/process_gpu_usage for any backend, only the per-process reading
// below can). Every backend returns `used` (whole adapter) unconditionally
// when measurable; `process` is only ever present when a pid was given AND
// the driver exposes per-process accounting for it.
export async function readGpuMemory(backend: Backend, pid: number | undefined): Promise<GpuMemoryReading> {
  try {
    // No subprocess call at all on the cpu backend -- both correctness (the
    // spec requires null here) and a real perf win, skipping the ~1-1.5s
    // Windows PDH cost (see readGenericGpuMemory below) on every CPU item.
    if (backend === "cpu") return UNAVAILABLE_READING;
    if (backend === "cuda") return await readCudaGpuMemory(pid);
    // ROCm collection (rocm-smi CLI, amdgpu sysfs) is Linux-only -- neither
    // exists on a Windows box running a win-rocm/win-hip llama.cpp build
    // (the HIP SDK/TheRock tarball ships no rocm-smi; /sys/class/drm is a
    // Linux path), so every probe silently returned "unavailable" there and
    // the UI showed n/a for all VRAM columns. Route win32 through the same
    // vendor-agnostic WDDM "GPU Adapter Memory" counter the vulkan/generic
    // path uses -- confirmed live against a Radeon RX 6600 XT on Windows --
    // rather than letting the ROCm-only probes dead-end.
    if (backend === "rocm") {
      return osPlatform() === "win32" ? await readGenericGpuMemory(pid) : await readRocmGpuMemory(pid);
    }
    if (backend === "metal" || osPlatform() === "darwin") return await readDarwinGpuMemory();
    return await readGenericGpuMemory(pid);
  } catch {
    return UNAVAILABLE_READING;
  }
}
// ---------------------------------------------------------------------------
// Generic OS-level path (vulkan, and any other/unrecognized backend string --
// sycl, opencl-adreno, ...): the "GPU Adapter Memory" performance counter
// category on Windows is vendor-agnostic (published by any WDDM driver --
// NVIDIA, AMD, Intel all expose it), which is why this is used instead of a
// vendor-specific tool even on an NVIDIA box running the vulkan backend.
// Confirmed live: `Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage'`
// returns real, per-adapter byte counts on this machine's Radeon RX 6600 XT
// with no elevation required, taking ~1-1.5s per call (a real PDH subsystem
// cost, not just process-spawn overhead -- reproduced identically from a
// warm, already-running PowerShell host). Labeled "high"/driver_reported_memory
// rather than the spec's own "estimated"/memory_budget_estimate Vulkan
// example: that example assumes a real VK_EXT_memory_budget Vulkan API call,
// which this environment can't implement (no native-addon compilation
// available) and which was never actually built -- what runs here is a
// genuine driver counter, a real reading, not a budget heuristic.
async function readGenericGpuMemory(pid: number | undefined): Promise<GpuMemoryReading> {
  const plat = osPlatform();
  let sample: VramSample = NULL_SAMPLE;
  let processReading: GpuMemoryValue | undefined;
  let processSharedReading: GpuMemoryValue | undefined;
  let usedSharedMib: number | null = null;
  if (plat === "win32") {
    const w = await readWindowsVram(pid);
    sample = w.sample;
    usedSharedMib = w.usedSharedMib;
    if (w.processMib != null) processReading = reading(w.processMib, "exact", "process_gpu_usage");
    if (w.processSharedMib != null) processSharedReading = reading(w.processSharedMib, "exact", "process_gpu_usage");
  } else if (plat === "linux") {
    sample = await readLinuxVram();
    usedSharedMib = await readAmdgpuSysfsGttUsedMib();
    if (pid != null) {
      processReading = (await readLinuxProcessVram(pid)) ?? undefined;
      processSharedReading = (await readAmdgpuFdinfoGtt(pid)) ?? undefined;
    }
  }
  return {
    total: reading(sample.totalMib, "high", "driver_reported_memory"),
    used: reading(sample.usedMib, "high", "driver_reported_memory"),
    ...(processReading ? { process: processReading } : {}),
    ...(processSharedReading ? { processShared: processSharedReading } : {}),
    ...(usedSharedMib != null ? { usedShared: reading(usedSharedMib, "high", "driver_reported_memory") } : {}),
  };
}

// Linux (generic/vulkan path): NVIDIA first (nvidia-smi ships with the
// driver package and is the standard, always-available source), falling
// back to amdgpu's own sysfs accounting -- exposed by the stock open-source
// kernel driver with no ROCm/rocm-smi install required. Neither of these
// has been run live (this session only has Windows hardware available);
// both are standard, documented interfaces widely relied on by other GPU
// monitoring tools (nvidia-smi's CSV output; amdgpu's mem_info_vram_* attrs
// are documented at kernel.org/doc/html/latest/gpu/amdgpu/thermal.html), but
// should be verified against a real Linux worker before being trusted the
// way the Windows path (vram/windows.ts) has been.
async function readLinuxVram(): Promise<VramSample> {
  const nvidia = await readNvidiaSmiVram();
  if (nvidia) return nvidia;
  const amd = await readAmdgpuSysfsVram();
  if (amd) return amd;
  return NULL_SAMPLE;
}

// Per-process VRAM on Linux, vendor-agnostic (used by the generic/vulkan
// path, where the box can be NVIDIA or AMD): nvidia-smi's own per-process
// compute-apps accounting first (identical mechanism to the cuda backend),
// then amdgpu's /proc/<pid>/fdinfo drm-memory-vram entries (the standard DRM
// fdinfo interface -- what amdgpu_top's per-process mode reads; works with
// just the stock amdgpu kernel driver, no ROCm install needed). Null when
// neither vendor's source knows the process.
async function readLinuxProcessVram(pid: number): Promise<GpuMemoryValue | null> {
  const nvidiaMib = await readNvidiaSmiProcessUsed(pid);
  if (nvidiaMib != null) return reading(nvidiaMib, "exact", "process_gpu_usage");
  const amd = await readAmdgpuFdinfoVram(pid);
  if (amd) return amd;
  return null;
}
