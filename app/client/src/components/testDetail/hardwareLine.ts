import type { ResultRow, Test, Worker } from "../../types";

// Subheader hardware line: architecture/OS come from the worker's own
// /llama-cpp+/hardware fetch (workerInfo, best-effort -- omitted if that
// worker's unreachable). VRAM has no static-hardware equivalent (capacity
// isn't part of HardwareInfo), so it's only ever available once a result
// reports gpu_memory_total_mb -- absent for the whole time a run is still
// "running" with no item finished yet. RAM does have a static source (hw
// .mem_total_bytes, see app/worker/src/hardware.ts's detectHardware) and is
// shown immediately from that, upgrading to a result's own
// system_memory_total_mb once one exists -- same numbers either way (both
// ultimately read si.mem().total on that worker), just available sooner.
// backend_device_name is preferred over hw.gpu for the GPU label since
// it's Test's own two-tier-detected value for whatever actually ran this
// benchmark, not just whatever's currently in the box.
export function hardwareLine(run: Test | null, workerInfo: Worker | undefined, results: ResultRow[]): string[] {
  const hw = workerInfo?.hardware;
  const cpuLabel = hw?.cpu.brand || hw?.cpu.manufacturer || undefined;
  const gpuDeviceLabel =
    run?.backend_device_name || (hw?.gpu.length ? hw.gpu.map((g) => g.model).join(", ") : undefined);
  const gpuLabel = gpuDeviceLabel && run ? `${gpuDeviceLabel} (${run.llama_cpp_backend})` : gpuDeviceLabel;
  const vramTotalMib = results.find((r) => r.gpu_memory_total_mb != null)?.gpu_memory_total_mb;
  const ramTotalMib =
    results.find((r) => r.system_memory_total_mb != null)?.system_memory_total_mb ??
    (hw?.mem_total_bytes != null ? Math.round(hw.mem_total_bytes / (1024 * 1024)) : undefined);
  return [
    workerInfo?.arch,
    cpuLabel ? `${cpuLabel}${hw?.cpu.cores ? ` (${hw.cpu.cores} threads)` : ""}` : undefined,
    gpuLabel,
    vramTotalMib != null ? `${(vramTotalMib / 1024).toFixed(1)} GB VRAM` : undefined,
    ramTotalMib != null ? `${(ramTotalMib / 1024).toFixed(1)} GB RAM` : undefined,
    workerInfo?.platform,
  ].filter((v): v is string => Boolean(v));
}
