// The Serve page's model daemon as this worker runs it, and its line to the server.

import { existsSync } from "node:fs";
import { hostname as osHostname } from "node:os";
import { dirname, isAbsolute, join, relative, resolve } from "node:path";
import { spillBaselineKey } from "../../../../shared/gpuSpill.js";
import { readHelpText } from "../binary-probe.js";
import { DaemonManager } from "../daemon/manager.js";
import { pickGpu } from "../daemon/memory.js";
import { DaemonStore } from "../daemon/store.js";
import { freeMemoryFor } from "../loadPlan.js";
import { log } from "../log.js";
import { captureFreeMemoryBaseline } from "../sampler.js";
import { HttpError, postDaemonTelemetry } from "../vps-client.js";
import type { WorkerServices } from "../jobs/services.js";
import type { MachineSetup } from "./activeBuild.js";
import type { Activity } from "./activity.js";
import type { WorkerAuth } from "./auth.js";
import type { WorkerConfig } from "./config.js";
import type { HardwareReport } from "./hardwareReport.js";
import type { LocalModels } from "./localModels.js";

export function createModelDaemon({
  config,
  configPath,
  machine,
  activity,
  currentHardware,
  resolveModelPath,
  withAuth,
}: {
  config: WorkerConfig;
  configPath: string;
  machine: MachineSetup;
  activity: Activity;
  currentHardware: HardwareReport["currentHardware"];
  resolveModelPath: LocalModels["resolveModelPath"];
  withAuth: WorkerAuth["withAuth"];
}) {
  // The Serve page's model daemon. Its state file
  // sits next to config.json, with the same owner-only permissions.
  const daemonStore = new DaemonStore(join(dirname(configPath), "daemon-state.json"), (msg) => log.warn(msg));
  const daemon = new DaemonManager(
    {
      get backend() {
        return machine.backend;
      },
      hardware: () => currentHardware(),
      activeServer: () =>
        machine.activeBuild?.serverPath ? { tag: machine.activeBuild.tag, path: machine.activeBuild.serverPath } : null,
      helpText: (path) => readHelpText(path),
      resolveModelPath: (model) => resolveModelPath(model),
      resolveModelDirFile: (filename) => {
        const root = resolve(config.model_dir);
        const target = resolve(root, filename);
        const rel = relative(root, target);
        if (rel === "" || rel.startsWith("..") || isAbsolute(rel))
          throw new Error(`file resolves outside model_dir: ${filename}`);
        if (!existsSync(target)) throw new Error(`file not found in model_dir: ${filename}`);
        return target;
      },
      freeMemory: async () =>
        freeMemoryFor(currentHardware(), machine.backend, await captureFreeMemoryBaseline(machine.backend)),
      log,
      onChange: () => wakeDaemonTelemetry?.(),
    },
    daemonStore
  );

  // The daemon has no anchor load of its own, so its spill check reads what a
  // context test of the same file, backend, GPU and build measured.
  const keepSpillBaseline: WorkerServices["keepSpillBaseline"] = ({ modelPath, backend, buildTag }, baseline) =>
    daemonStore.setSpillBaseline(
      spillBaselineKey({ modelPath, backend, gpuName: pickGpu(currentHardware(), backend).name, buildTag }),
      baseline
    );

  // The Serve page's live view and usage rows. Its own call rather than more on the
  // heartbeat, which carries the model file list and leases: speeding that up for a
  // page someone happens to have open would load the server for nothing. Memory is
  // read only while watched, because a GPU read disturbs inference timing, and never
  // during a job, whose own sampler owns those readings.
  let daemonWatched = false;
  let wakeDaemonTelemetry: (() => void) | null = null;
  const DAEMON_TICK_WATCHED_MS = 3_000;
  const DAEMON_TICK_LOADED_MS = 5_000;
  const DAEMON_TICK_IDLE_MS = 15_000;
  const DAEMON_TICK_NO_SERVER_ROUTE_MS = 60_000;

  async function daemonTelemetryLoop(): Promise<void> {
    while (true) {
      let wait = daemonWatched
        ? DAEMON_TICK_WATCHED_MS
        : daemon.holdsGpu()
          ? DAEMON_TICK_LOADED_MS
          : DAEMON_TICK_IDLE_MS;
      try {
        const status = await daemon.status(daemonWatched && !activity.busy);
        const usage = daemonStore.usageBatch();
        const res = await withAuth((token) =>
          postDaemonTelemetry(config.url, token, {
            machine_id: config.machine_id!,
            hostname: osHostname(),
            config_version: daemonStore.config?.version ?? 0,
            config_model_id: daemonStore.config?.sampling_model_id ?? null,
            status,
            usage,
          })
        );
        daemonStore.ackUsage(res.acked);
        daemonStore.flushIfDirty();
        daemonWatched = res.watched;
        daemon.setWatched(res.watched);
        if (res.config) await daemon.applyConfig(res.config);
      } catch (err) {
        // An older server has no such route. Nothing here affects inference, which
        // keeps running through any outage.
        if (err instanceof HttpError && err.status === 404) wait = DAEMON_TICK_NO_SERVER_ROUTE_MS;
        log.debug(`daemon telemetry failed (non-fatal): ${err instanceof Error ? err.message : String(err)}`);
        daemonStore.flushIfDirty();
      }
      await new Promise<void>((done) => {
        const timer = setTimeout(done, wait);
        wakeDaemonTelemetry = () => {
          clearTimeout(timer);
          done();
        };
      });
      wakeDaemonTelemetry = null;
    }
  }

  return { daemon, daemonTelemetryLoop, keepSpillBaseline };
}
