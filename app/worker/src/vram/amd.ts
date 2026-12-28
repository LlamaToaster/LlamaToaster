// AMD: amdgpu's sysfs and fdinfo files, and the rocm backend's reader.

import { readFile, readdir } from "node:fs/promises";
import {
  BYTES_PER_MIB,
  EXEC_TIMEOUT_MS,
  execFileAsync,
  reading,
  type GpuMemoryReading,
  type GpuMemoryValue,
  type VramSample,
} from "./common.js";

const DRM_CARD_DIR = "/sys/class/drm";
const CARD_DIR_RE = /^card\d+$/;

// Per-process GPU memory via amdgpu's fdinfo accounting, generalized over
// which DRM domain to sum: every fd open on a DRM render node gets one
// `drm-memory-<domain>: <bytes>` line per domain in /proc/<pid>/fdinfo,
// summed across fds -- same data amdgpu_top's per-process mode reads. Works
// on a stock kernel/amdgpu driver with no ROCm install at all (matching the
// sysfs fallback readLinuxVram uses for the whole-adapter side). Returns null when the
// process has no GPU fds, none of the entries are readable, or this domain
// never appears (a process that never touched the GPU, or never touched THIS
// domain, reports nothing, not 0).
async function readAmdgpuFdinfoDomain(pid: number, domainKey: string): Promise<GpuMemoryValue | null> {
  try {
    const fdinfoDir = `/proc/${pid}/fdinfo`;
    const entries = await readdir(fdinfoDir);
    let totalBytes = 0;
    for (const entry of entries) {
      let content: string;
      try {
        content = await readFile(`${fdinfoDir}/${entry}`, "utf8");
      } catch {
        // fd closed between readdir and read -- skip it.
        continue;
      }
      for (const line of content.split("\n")) {
        if (!line.startsWith(domainKey)) continue;
        const bytes = Number(line.slice(line.indexOf(":") + 1).trim());
        if (Number.isFinite(bytes)) totalBytes += bytes;
      }
    }
    return totalBytes > 0 ? reading(Math.round(totalBytes / BYTES_PER_MIB), "exact", "process_gpu_usage") : null;
  } catch {
    return null;
  }
}

export async function readAmdgpuFdinfoVram(pid: number): Promise<GpuMemoryValue | null> {
  return readAmdgpuFdinfoDomain(pid, "drm-memory-vram:");
}

// GTT (Graphics Translation Table) -- amdgpu's own domain for system-RAM
// pages the GPU can address directly, the Linux/AMD analogue of Windows'
// WDDM "Shared Usage": a buffer the scheduler couldn't place in VRAM lands
// here instead of failing, over the same DRM fdinfo interface readAmdgpuFdinfoVram
// already reads for the VRAM domain (see GpuMemoryReading.processShared's own
// doc comment for the fuller picture). Not run live this session -- no Linux
// AMD hardware available -- verify against a real box before fully trusting,
// same posture as every other not-yet-run-live path in this file.
export async function readAmdgpuFdinfoGtt(pid: number): Promise<GpuMemoryValue | null> {
  return readAmdgpuFdinfoDomain(pid, "drm-memory-gtt:");
}

// Whole-adapter GTT in use -- amdgpu's sysfs counterpart of the per-process
// drm-memory-gtt fdinfo entries above, and of Windows' adapter-wide Shared
// Usage. Same not-run-live posture as readAmdgpuSysfsVram below. Null when no
// amdgpu card exposes the attribute (an NVIDIA or Intel box).
export async function readAmdgpuSysfsGttUsedMib(): Promise<number | null> {
  try {
    const entries = await readdir(DRM_CARD_DIR);
    for (const entry of entries) {
      if (!CARD_DIR_RE.test(entry)) continue;
      try {
        const bytes = Number((await readFile(`${DRM_CARD_DIR}/${entry}/device/mem_info_gtt_used`, "utf8")).trim());
        if (Number.isFinite(bytes)) return Math.round(bytes / BYTES_PER_MIB);
      } catch {
        continue;
      }
    }
    return null;
  } catch {
    return null;
  }
}

export async function readAmdgpuSysfsVram(): Promise<VramSample | null> {
  try {
    const entries = await readdir(DRM_CARD_DIR);
    for (const entry of entries) {
      if (!CARD_DIR_RE.test(entry)) continue; // skip cardN-<connector> subdirs
      const base = `${DRM_CARD_DIR}/${entry}/device`;
      try {
        const [totalRaw, usedRaw] = await Promise.all([
          readFile(`${base}/mem_info_vram_total`, "utf8"),
          readFile(`${base}/mem_info_vram_used`, "utf8"),
        ]);
        const totalBytes = Number(totalRaw.trim());
        const usedBytes = Number(usedRaw.trim());
        if (Number.isFinite(totalBytes) && Number.isFinite(usedBytes)) {
          return {
            totalMib: Math.round(totalBytes / BYTES_PER_MIB),
            usedMib: Math.round(usedBytes / BYTES_PER_MIB),
          };
        }
      } catch {
        // This card has no amdgpu vram_info files (e.g. an Intel iGPU
        // sharing the same /sys/class/drm listing) -- try the next entry.
        continue;
      }
    }
    return null;
  } catch {
    return null;
  }
}
// ---------------------------------------------------------------------------
// ROCm (Linux): whole-adapter side reads rocm-smi's meminfo (or the same
// amdgpu sysfs files the generic Linux path already reads when rocm-smi
// isn't installed -- same underlying kernel data either way, ROCm and Vulkan
// both sit on top of the same amdgpu driver on Linux). Per-process side uses
// rocm-smi --showpids (KFD's per-PID VRAM accounting, reliable since ROCm
// 6.1/6.3 -- earlier releases reported UNKNOWN on some cards), falling back
// to /proc/<pid>/fdinfo drm-memory-vram when rocm-smi itself is missing.
// Neither path has been run live this session -- no ROCm install available --
// verify against a real ROCm worker before fully trusting, especially the
// exact rocm-smi JSON/key/column names below.
export async function readRocmGpuMemory(pid: number | undefined): Promise<GpuMemoryReading> {
  const sample = (await readRocmSmiVram()) ?? (await readAmdgpuSysfsVram());
  let processReading: GpuMemoryValue | undefined;
  let processSharedReading: GpuMemoryValue | undefined;
  if (pid != null) {
    processReading = (await readRocmSmiProcessVram(pid)) ?? (await readAmdgpuFdinfoVram(pid)) ?? undefined;
    // rocm-smi --showpids has no GTT column -- fdinfo is the only source for
    // this domain regardless of whether rocm-smi itself is installed.
    processSharedReading = (await readAmdgpuFdinfoGtt(pid)) ?? undefined;
  }
  const usedSharedMib = await readAmdgpuSysfsGttUsedMib();
  return {
    total: reading(sample?.totalMib ?? null, "exact", "driver_reported_memory"),
    used: reading(sample?.usedMib ?? null, "high", "driver_reported_memory"),
    ...(processReading ? { process: processReading } : {}),
    ...(processSharedReading ? { processShared: processSharedReading } : {}),
    ...(usedSharedMib != null ? { usedShared: reading(usedSharedMib, "high", "driver_reported_memory") } : {}),
  };
}

interface RocmSmiVramEntry {
  "VRAM Total Memory (B)"?: string;
  "VRAM Total Used Memory (B)"?: string;
}

async function readRocmSmiVram(): Promise<VramSample | null> {
  try {
    const { stdout } = await execFileAsync("rocm-smi", ["--showmeminfo", "vram", "--json"], {
      timeout: EXEC_TIMEOUT_MS,
    });
    const parsed = JSON.parse(stdout) as Record<string, RocmSmiVramEntry>;
    // Keyed by card id (e.g. "card0") -- only the first is read, matching
    // this app's existing single-GPU-per-worker assumption elsewhere.
    const first = Object.values(parsed)[0];
    if (!first) return null;
    const totalBytes = Number(first["VRAM Total Memory (B)"]);
    const usedBytes = Number(first["VRAM Total Used Memory (B)"]);
    if (!Number.isFinite(totalBytes) || !Number.isFinite(usedBytes)) return null;
    return {
      totalMib: Math.round(totalBytes / BYTES_PER_MIB),
      usedMib: Math.round(usedBytes / BYTES_PER_MIB),
    };
  } catch {
    // rocm-smi missing (not installed, or this is actually a plain Vulkan
    // box rather than a ROCm one) -- not an error, fall back to sysfs.
    return null;
  }
}

// Per-process VRAM from `rocm-smi --showpids` -- KFD's per-PID accounting:
//   PID PROCESS NAME GPU(s) VRAM USED SDMA USED CU OCCUPANCY
//   132174 llama-server 2 31923675136 0 0
// VRAM USED is bytes (0 when the process isn't actually holding VRAM right
// now) and may read UNKNOWN on old ROCm releases / unsupported archs (a
// real "no data" answer, never fabricated). Columns are whitespace-split and
// read from the END (last three tokens are VRAM USED / SDMA USED / CU
// OCCUPANCY) so a process name containing spaces can't shift them.
async function readRocmSmiProcessVram(pid: number): Promise<GpuMemoryValue | null> {
  try {
    const { stdout } = await execFileAsync("rocm-smi", ["--showpids"], { timeout: EXEC_TIMEOUT_MS });
    let bestMib: number | null = null;
    for (const rawLine of stdout.split("\n")) {
      const tokens = rawLine.trim().split(/\s+/);
      if (tokens.length < 4) continue;
      if (tokens[0] === "PID" || !/^\d+$/.test(tokens[0])) continue; // header / prose
      if (Number(tokens[0]) !== pid) continue;
      const vramUsed = tokens[tokens.length - 3];
      if (vramUsed === "UNKNOWN" || vramUsed === "N/A") continue;
      const bytes = Number(vramUsed);
      if (!Number.isFinite(bytes)) continue;
      const mib = Math.round(bytes / BYTES_PER_MIB);
      if (bestMib == null || mib > bestMib) bestMib = mib;
    }
    return bestMib != null ? reading(bestMib, "exact", "process_gpu_usage") : null;
  } catch {
    // rocm-smi missing -- fall back to amdgpu fdinfo (see readRocmGpuMemory).
    return null;
  }
}
