// What the worker says about itself and its machine when it starts.

import type { Backend, HardwareInfo } from "../../../../shared/types.js";
import { formatGpuEntry } from "../benchOutput.js";
import { log } from "../log.js";
import { LHM_HTTP_PORT } from "../sensors.js";
import type { WorkerConfig } from "./config.js";

export function logMachine(config: WorkerConfig, backend: Backend, detectedHardware: HardwareInfo): void {
  log.info(
    `[worker ${config.worker_name}] starting (backend=${backend}, build=${config.llama_cpp_build}, log level=${
      process.env.LOG_LEVEL ?? "info"
    })`
  );
  log.info(
    `[worker ${config.worker_name}] OS: ${detectedHardware.os?.name ?? detectedHardware.platform} (${detectedHardware.arch})`
  );
  log.info(
    `[worker ${config.worker_name}] CPU: ${
      detectedHardware.cpu.brand || detectedHardware.cpu.manufacturer || "unknown"
    }${detectedHardware.cpu.cores ? ` (${detectedHardware.cpu.cores} threads)` : ""}`
  );
  log.info(
    `[worker ${config.worker_name}] RAM: ${
      detectedHardware.mem_total_bytes != null
        ? `${Math.round(detectedHardware.mem_total_bytes / (1024 * 1024))}MiB${
            detectedHardware.unified_memory
              ? " (unified memory)"
              : detectedHardware.mem_type
                ? ` ${detectedHardware.mem_type}`
                : ""
          }`
        : "unavailable (systeminformation reported no usable total)"
    }`
  );
  log.info(
    `[worker ${config.worker_name}] GPU: ${
      detectedHardware.gpu.length > 0 ? detectedHardware.gpu.map((g) => formatGpuEntry(g)).join(", ") : "none detected"
    }`
  );

  // Windows AMD/Intel adapters have no vendor CLI for clock/temperature
  // (nvidia-smi is NVIDIA-only), so on win32 their adapter sensors come from
  // LibreHardwareMonitor alone (app/worker/src/sensors.ts's readLhmSensors): it must
  // be running elevated with its "Remote Web Server" enabled on the port below,
  // or the machine card reports "neither available on this platform". Stated
  // once at startup -- guidance, not a fault -- so the remedy is already in the
  // log when a user later wonders why clock/temp are missing.
  const lhmIsTheOnlySensorSource =
    detectedHardware.platform === "win32" &&
    backend !== "cpu" &&
    backend !== "cuda" &&
    detectedHardware.gpu.some((g) => !/nvidia/i.test(g.vendor || ""));
  if (lhmIsTheOnlySensorSource) {
    log.info(
      `[worker ${config.worker_name}] GPU clock/temperature on this Windows AMD/Intel machine are read from LibreHardwareMonitor only -- keep it running elevated (Remote Web Server on http://127.0.0.1:${LHM_HTTP_PORT}/data.json) to see them on the machine card.`
    );
  }
}
