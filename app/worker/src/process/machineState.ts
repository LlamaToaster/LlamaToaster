// The snapshot of this machine that every heartbeat and queue poll carries.

import { hostname as osHostname } from "node:os";
import {
  type InstalledBuild,
  WORKER_CAPABILITIES,
  type WorkerStatePush,
  type WorkerVramInfo,
} from "../../../../shared/types.js";
import { readCpuIsa } from "../binary-probe.js";
import { readCodeVersion } from "../codeVersion.js";
import type { DaemonManager } from "../daemon/manager.js";
import { listInstalledBuilds } from "../llama-builds.js";
import type { LocalModelCache } from "../local-cache.js";
import { getModelFilesWithState } from "../model-scanner.js";
import { captureFreeMemoryBaseline } from "../sampler.js";
import { detectSensorAvailability, type SensorAvailability } from "../sensors.js";
import type { MachineSetup } from "./activeBuild.js";
import type { Activity } from "./activity.js";
import type { WorkerConfig } from "./config.js";
import type { HardwareReport } from "./hardwareReport.js";

export function createMachineState({
  config,
  machine,
  buildsDir,
  localModelCache,
  activity,
  daemon,
  hardwareReport: { refreshListedDevices, refreshKvRows, currentHardware },
}: {
  config: WorkerConfig;
  machine: MachineSetup;
  buildsDir: string;
  localModelCache: LocalModelCache;
  activity: Activity;
  daemon: DaemonManager;
  hardwareReport: HardwareReport;
}) {
  // N6 -- the ISA the CURRENTLY-EXECUTING build dispatches on, parsed once per
  // binary identity when a benchmark job resolves its build (see
  // binary-probe.ts). Recorded on this run's result rows so a > 2x PP gap
  // between two machines on the same build tag has an explanation attached.
  let detectedCpuIsa: string | null = null;
  // Read once (see codeVersion.ts); the promise is shared by every beat.
  const codeVersion = readCodeVersion();

  async function readBuildCpuIsa(benchPath: string): Promise<string | null> {
    detectedCpuIsa = await readCpuIsa(benchPath).catch(() => null);
    return detectedCpuIsa;
  }
  // M6 -- declared on every heartbeat so a machine card can say "clock · temp
  // available" up front. See collectState(): a positive detection
  // latches, a negative one is retried on this cadence -- bounded so each
  // heartbeat doesn't pay a fresh probe cost indefinitely.
  let sensorAvailability: SensorAvailability | null = null;
  let sensorProbedAtMs = 0;
  const SENSOR_PROBE_BACKOFF_MS = 10 * 60 * 1000;

  function toInstalledBuildList(): InstalledBuild[] {
    return listInstalledBuilds(buildsDir).map((b) => ({
      tag: b.tag,
      asset_name: b.asset_name,
      installed_at: b.installed_at,
      active: machine.activeBuild?.tag === b.tag,
      bench_path: b.bench_path,
      server_path: b.server_path,
      fit_params_path: b.fit_params_path,
    }));
  }

  // One self-reported snapshot sent on every heartbeat/queue poll -- replaces
  // the old live GET /health + GET /llama-cpp + GET /hardware fan-out.
  // n_layer/mtp_layers are deliberately NOT read per
  // file here -- that would mean a GGUF header parse for potentially hundreds
  // of files on every 10s heartbeat. The common case (a model downloaded
  // through this app) already has n_layer/mtp_layers on the MODEL's own
  // registered metadata, set once at download time (see
  // executeDownloadModelJob) -- this per-file list is only consulted as a
  // fallback for models registered another way, and for those it correctly
  // reports "unknown" rather than paying that cost on every heartbeat.
  //
  // vram is read fresh here too (see shared/types.ts's WorkerVramInfo doc
  // comment) -- there's no more server->worker proxy to serve CustomTest.tsx's
  // pre-flight VRAM-fit banner on demand, so this
  // heartbeat is the only place that reading happens. Skipped entirely while
  // busy: not meaningful for pre-flight fit-checking against a machine that's
  // already running something, and avoids a second concurrent readGpuMemory
  // call alongside MemorySampler's own (see captureFreeMemoryBaseline).
  async function collectState(): Promise<WorkerStatePush> {
    // A loaded model is treated like a running job here: its buffers would read as
    // "used" for a fit banner, and the Windows GPU counter query disturbs inference
    // timing, so these wait until it is gone. Telemetry reads memory while watched.
    const quiet = activity.busy || daemon.holdsGpu();
    if (!quiet) await refreshListedDevices();
    if (!quiet) refreshKvRows();
    const vram = quiet
      ? undefined
      : await captureFreeMemoryBaseline(machine.backend)
          .then((baseline): WorkerVramInfo => ({ ok: true, backend: machine.backend, ...baseline }))
          .catch(() => null);
    // M6/N7 -- probe availability while idle. v8 latched the FIRST result
    // forever, so a worker started while its sensor source wasn't up yet (e.g.
    // LibreHardwareMonitor launched after the service) stayed "neither available
    // on this platform" until restart. Now a POSITIVE detection sticks
    // permanently, but a negative one falls through here again after
    // SENSOR_PROBE_BACKOFF_MS so a source coming online is picked up without
    // operator intervention -- without paying for a fresh multi-source probe on
    // every heartbeat either.
    if (!quiet && !sensorAvailability && Date.now() - sensorProbedAtMs >= SENSOR_PROBE_BACKOFF_MS) {
      sensorProbedAtMs = Date.now();
      const probed = await detectSensorAvailability(machine.backend).catch(() => null);
      if (probed && (probed.clock || probed.temp)) {
        sensorAvailability = probed;
      }
    }
    return {
      machine_id: config.machine_id!,
      // Version-skew gates -- dispatch refuses to enqueue a job
      // type this worker never heard of, so what it CAN do is said out loud
      // rather than discovered mid-fleet by a crash.
      capabilities: [...WORKER_CAPABILITIES],
      // Always the object form (never null): the client distinguishes "reported,
      // unavailable" from "absent -- predates the field entirely", and this
      // worker version always reports.
      sensors: sensorAvailability ?? { clock: false, temp: false, source: null },
      cpu_isa: detectedCpuIsa,
      code_version: await codeVersion,
      hostname: osHostname(),
      backend: machine.backend,
      hardware: currentHardware(),
      installed_builds: toInstalledBuildList(),
      model_files: await getModelFilesWithState(localModelCache, config.model_dir),
      status: activity.busy ? "busy" : "idle",
      vram,
    };
  }

  return { collectState, readBuildCpuIsa };
}
