import { BYTES_PER_MIB, EXEC_TIMEOUT_MS, execFileAsync, reading, type GpuMemoryReading } from "./common.js";

// Metal / Apple Silicon: no discrete VRAM at all -- the GPU draws from
// unified system memory up to a dynamic ceiling (Metal's
// recommendedMaxWorkingSetSize), so unlike every other backend here "total"
// is defined as total *system* memory (sysctl hw.memsize), per the spec's
// own explicit "use total unified memory" instruction for this backend --
// not the GPU's own allocation ceiling, which isn't obtainable from a shell
// command at all. "In use system memory" (bytes) inside ioreg's
// IOAccelerator "PerformanceStatistics" dict is the same figure community
// tools (asitop, stats.app) read for GPU memory usage. Not run live this
// session -- no macOS hardware available -- verify against a real Metal
// worker before fully trusting.
const IOREG_IN_USE_RE = /"In use system memory"\s*=\s*(\d+)/;

// The GPU's own share of that pool (Metal's working-set limit) is a separate
// figure -- hardware.gpu[].vram_listed_total_mb, read from the OS (metalLimit.ts)
// and from llama.cpp's --list-devices -- so this total stays the whole pool.
export async function readDarwinGpuMemory(): Promise<GpuMemoryReading> {
  const [totalBytes, usedBytes] = await Promise.all([readDarwinTotalMemoryBytes(), readDarwinGpuUsedBytes()]);
  return {
    total: reading(
      totalBytes != null ? Math.round(totalBytes / BYTES_PER_MIB) : null,
      "estimated",
      "unified_memory_estimate"
    ),
    used: reading(
      usedBytes != null ? Math.round(usedBytes / BYTES_PER_MIB) : null,
      "estimated",
      "unified_memory_estimate"
    ),
  };
}

async function readDarwinTotalMemoryBytes(): Promise<number | null> {
  try {
    const { stdout } = await execFileAsync("sysctl", ["-n", "hw.memsize"], { timeout: EXEC_TIMEOUT_MS });
    const bytes = Number(stdout.trim());
    return Number.isFinite(bytes) ? bytes : null;
  } catch {
    return null;
  }
}

async function readDarwinGpuUsedBytes(): Promise<number | null> {
  try {
    const { stdout } = await execFileAsync("ioreg", ["-r", "-d", "1", "-c", "IOAccelerator"], {
      timeout: EXEC_TIMEOUT_MS,
    });
    const match = IOREG_IN_USE_RE.exec(stdout);
    if (!match) return null;
    const bytes = Number(match[1]);
    return Number.isFinite(bytes) ? bytes : null;
  } catch {
    return null;
  }
}
