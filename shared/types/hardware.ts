// A machine's hardware and which of its GPUs a backend can use.

import type { Backend } from "./backends.js";
import type { GpuMemoryAccuracyLevel, GpuMemoryMeasurementSource } from "./measurement.js";

export interface HardwareInfo {
  platform: string;
  arch: string;
  cpu: { manufacturer: string; brand: string; flags: string[]; cores: number; physical_cores?: number };
  // Per-core topology for the optimization flow's thread step (shared/
  // threadPlan.ts). Absent on workers predating detection or when the OS
  // query failed.
  cpu_topology?: import("../threadPlan.js").CpuTopology;
  // vram_mb/vram_dynamic -- see app/worker/src/hardware.ts's detectHardware
  // (si.graphics().controllers[].vram/vramDynamic) for what these mean.
  // Optional for the same cross-version reason as mem_total_bytes below.
  //
  // vram_usable_mb / vram_listed_total_mb come from llama.cpp's own
  // `--list-devices` (app/worker/src/binary-probe.ts), matched to this entry by
  // device description: "max usable VRAM" = what that device reports FREE
  // (after the OS/desktop/other apps took their share), and the listed total
  // is the same device's total as llama.cpp sees it (preferred over vram_mb
  // when present -- it is the number a load is actually checked against).
  // Both absent when no build is installed / lists devices / no device
  // matched this GPU, and for shared-memory GPUs (vram_dynamic).
  gpu: {
    vendor: string;
    model: string;
    vram_mb?: number | null;
    vram_dynamic?: boolean;
    vram_usable_mb?: number | null;
    vram_listed_total_mb?: number | null;
    // Largest Vulkan buffer this GPU allows (app/worker/src/vulkanLimit.ts), MiB.
    // Absent when vulkaninfo is missing. On the Vulkan backend, weights above
    // it stay in RAM (FitSimInput.maxTensorMib).
    vulkan_max_buffer_mib?: number;
  }[];
  // Operating system as a person would name it: `family` is "Windows" /
  // "macOS" / "Linux" (or the raw platform string when unrecognised), `name`
  // the exact edition/version, e.g. "Windows 10 Pro N (10.0.19045)" or
  // "Ubuntu 22.04". Optional -- older workers only report `platform`.
  os?: { family: string; name: string } | null;
  // System RAM type + speed when the platform reports it, e.g. "DDR4-3200".
  // Null/absent when unknown (common on Linux without root, VMs).
  mem_type?: string | null;
  // True when the CPU and GPU share one memory pool (Apple Silicon, typically)
  // -- the client then shows "unified memory" rather than a RAM type and no
  // separate VRAM figure.
  unified_memory?: boolean;
  // Total system RAM in bytes (on Apple Silicon, total *unified* memory --
  // shared with the GPU, not a separate pool) -- see app/worker/src/hardware.ts's
  // detectHardware, si.mem().total. Optional so a worker process still
  // running old code (hasn't been restarted since this field was added)
  // keeps reporting a valid snapshot, just without this one value -- see
  // that same file's /hardware handler for why a restart is required at all.
  mem_total_bytes?: number;
  // Best-effort NVIDIA driver probe (nvidia-smi's banner, see app/worker/src/
  // hardware.ts) -- present only on boxes with an NVIDIA GPU where the probe
  // succeeded. `cuda_version` is the MAXIMUM CUDA toolkit version this
  // DRIVER can run (not what's installed system-wide) -- exactly the figure
  // needed to pick between llama.cpp's cuda-12.x/cuda-13.x build variants,
  // since a CUDA build only runs if its toolkit version is <= what the
  // driver supports. Optional so older workers keep validating.
  nvidia_driver?: { version: string; cuda_version: string } | null;
  // Whether the active llama.cpp build attends through K/V row lists on this
  // machine (b13156+, pooled sparse attention): llama.cpp's own answer, probed
  // by the worker (app/worker/src/kvRows.ts). Absent: not probed yet, or a build
  // that predates it. Picks FitSimInput.pooledAttention (shared/pooledAttention.ts).
  kv_rows?: boolean;
}

// Which of a worker's detected GPUs (HardwareInfo.gpu) a given backend build
// can actually address as a --main-gpu/-mg target (see app/worker/src/bench.ts's
// buildArgs, which forwards a picked index straight through as `-mg
// <index>`). CUDA only ever enumerates NVIDIA devices and ROCm only AMD --
// so on a mixed-vendor box (e.g. an Intel iGPU alongside an NVIDIA card),
// HardwareInfo.gpu's raw index (whatever order systeminformation happens to
// enumerate controllers in) does NOT correspond to what the backend itself
// calls index 0/1/2..., and blindly forwarding it can silently select the
// wrong physical device or an out-of-range one entirely. Every other backend
// string (vulkan, sycl, openvino, ... or anything future/unrecognized -- see
// KNOWN_BACKENDS in backends.ts, Backend accepts any string) is left unfiltered since
// this app has no specific vendor-visibility mapping for it and wrongly
// hiding a real device would be worse than not filtering at all. Used by
// both app/client/src/components/customTest/useGpuChoice.ts (building the GPU picker and the index it
// sends as main_gpu) and app/worker/src/index.ts (resolving backend_device_name
// for whatever main_gpu a run actually picked) so both sides agree on what
// index N means.
export function backendVisibleGpus<T extends { vendor: string; model: string }>(
  gpu: T[],
  backend: Backend
): T[] {
  let filtered: T[];
  if (backend === "cuda") {
    filtered = gpu.filter((g) => /nvidia/i.test(g.vendor));
  } else if (backend === "rocm") {
    filtered = gpu.filter((g) => /amd|advanced micro devices/i.test(g.vendor));
  } else {
    return gpu;
  }
  // Defensive fallback -- e.g. a GPU whose vendor string systeminformation
  // reports unexpectedly shouldn't leave a picker (or backend_device_name)
  // with zero options; better to show/target something than nothing.
  return filtered.length > 0 ? filtered : gpu;
}

// True when a GPU has no memory of its own -- an integrated GPU (or Apple
// Silicon's unified pool) whose "VRAM" is carved out of system RAM, so quoting
// a VRAM size next to it would double-count RAM and mislead. Decided from
// what the worker reported (vram_dynamic, unified_memory) plus the adapter
// name, since systeminformation's vram figure for an iGPU is only the small
// fixed BIOS carve-out (e.g. 512 MB on a Ryzen APU) or nothing at all, and its
// dynamic flag isn't reliable on every OS. Discrete cards -- including Intel
// Arc -- never match the name patterns.
const INTEGRATED_GPU_NAME_RE =
  /\b(?:uhd|hd)\s+graphics\b|\biris\b|\bxe\s+graphics\b|\bintel\(r\)\s+graphics\b|\bradeon(?:\(tm\))?\s+graphics\b|\bradeon\s+(?:vega\s+)?\d+\s*m\b|\bvega\s+\d+\s+graphics\b|\bapple\s+m\d/i;

export function isSharedMemoryGpu(
  g: { vendor?: string; model?: string; vram_dynamic?: boolean },
  unifiedMemory?: boolean
): boolean {
  if (unifiedMemory || g.vram_dynamic === true) return true;
  return INTEGRATED_GPU_NAME_RE.test(`${g.vendor ?? ""} ${g.model ?? ""}`);
}

// Cached free-VRAM reading -- app/worker/src/process/machineState.ts's collectState() computes
// this on every heartbeat/queue poll while idle (skipped while busy: not
// meaningful for pre-flight fit-checking, and avoids a second concurrent
// readGpuMemory call alongside MemorySampler's own). Server persists it on
// the worker row (workers.vram_json) and GET /api/workers/:id/vram just
// serves that cached value -- no server->worker proxy exists post-Stage-1,
// so this can be a poll-cycle stale (up to
// HEARTBEAT_INTERVAL_MS) rather than truly live. Consumed by CustomTest.tsx's
// pre-flight VRAM-fit banner (see shared/vramEstimate.ts). Deliberately NOT
// the same type as app/worker/src/sampler.ts's FreeMemoryBaseline (which this
// mirrors field-for-field) -- keeping the wire contract independent means
// sampler.ts itself needs no changes, same reasoning as HardwareInfo above
// being defined twice rather than shared across the worker/client boundary.
export interface WorkerVramInfo {
  ok: true;
  backend: Backend;
  ram_free_before_mib: number;
  vram_free_before_mib: number | null;
  vram_free_before_accuracy: GpuMemoryAccuracyLevel;
  vram_free_before_source: GpuMemoryMeasurementSource | null;
  system_memory_total_mib: number | null;
  gpu_memory_total_mib: number | null;
  gpu_memory_total_accuracy: GpuMemoryAccuracyLevel;
  gpu_memory_total_source: GpuMemoryMeasurementSource | null;
}
