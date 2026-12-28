// The machine's hardware as reported to the server: what was detected at start, plus what the active
// build says about the GPUs and about K/V row lists.

import { existsSync } from "node:fs";
import { dirname, join } from "node:path";
import type { HardwareInfo } from "../../../../shared/types.js";
import { modelLoadArgs, readListDevices } from "../binary-probe.js";
import { makeFitCaller } from "../fitMap.js";
import { mergeListedDevices } from "../hardware.js";
import { prepareHeaderModel } from "../headerFit.js";
import { getWorkerHfHeaders, hfResolveUrl } from "../hf.js";
import type { ActiveBuild } from "../jobs/services.js";
import { type KvRowsRecord, probeKvRows, readKvRowsRecord, writeKvRowsRecord } from "../kvRows.js";
import { getInstalledBuild } from "../llama-builds.js";
import { log } from "../log.js";
import type { MachineSetup } from "./activeBuild.js";
import type { WorkerConfig } from "./config.js";

export type HardwareReport = ReturnType<typeof createHardwareReport>;

export function createHardwareReport({
  config,
  machine,
  detectedHardware,
  buildsDir,
  headerCacheDir,
  kvRowsPath,
}: {
  config: WorkerConfig;
  machine: MachineSetup;
  detectedHardware: HardwareInfo;
  buildsDir: string;
  headerCacheDir: string;
  /** Read by the Chrome extension's native helper too. */
  kvRowsPath: string;
}) {
  // "Max usable VRAM" per GPU: what the active llama.cpp build's own
  // `--list-devices` reports free. Free memory is a property of the moment, so it
  // is re-read at most every LISTED_DEVICES_REFRESH_MS, only while idle (a running
  // job's own buffers would read as "used"), and again straight away when a
  // different build becomes active. A failed/empty read keeps the previous
  // figures rather than blanking a value the UI was already showing.
  const LISTED_DEVICES_REFRESH_MS = 5 * 60 * 1000;
  let listedDevices: Awaited<ReturnType<typeof readListDevices>> | null = null;
  let listedDevicesAtMs = 0;
  let listedDevicesBuildTag: string | null = null;

  async function refreshListedDevices(): Promise<void> {
    const binary = machine.activeBuild?.serverPath ?? machine.activeBuild?.path;
    if (!machine.activeBuild || !binary) return;
    const fresh =
      listedDevicesBuildTag === machine.activeBuild.tag && Date.now() - listedDevicesAtMs < LISTED_DEVICES_REFRESH_MS;
    if (fresh) return;
    listedDevicesAtMs = Date.now();
    listedDevicesBuildTag = machine.activeBuild.tag;
    const devices = await readListDevices(binary).catch(() => []);
    if (devices.length === 0) return;
    const first = listedDevices === null;
    listedDevices = devices;
    if (first) {
      log.info(
        `[worker ${config.worker_name}] llama.cpp devices: ${devices
          .map((d) => `${d.name} ${d.description} (${d.freeMib} MiB usable of ${d.totalMib} MiB)`)
          .join("; ")}`
      );
    }
  }

  // Whether the active build attends through K/V row lists here (app/worker/src/kvRows.ts):
  // probed once per build and backend while idle, kept in kv-rows.json for the
  // Chrome extension's native helper too. A failed probe is retried after an hour.
  let kvRows: KvRowsRecord | null = readKvRowsRecord(kvRowsPath);
  let kvRowsProbing = false;
  let kvRowsFailed: { build: string; atMs: number } | null = null;
  const KV_ROWS_RETRY_MS = 60 * 60 * 1000;

  function kvRowsCurrent(): boolean {
    return !!machine.activeBuild && kvRows?.build === machine.activeBuild.tag && kvRows.backend === machine.backend;
  }

  function refreshKvRows(): void {
    const build = machine.activeBuild;
    if (!build || kvRowsProbing || kvRowsCurrent()) return;
    if (kvRowsFailed?.build === build.tag && Date.now() - kvRowsFailed.atMs < KV_ROWS_RETRY_MS) return;
    kvRowsProbing = true;
    const probedBackend = machine.backend;
    probeBuildKvRows(build)
      .then((answer) => {
        kvRows = { build: build.tag, backend: probedBackend, kv_rows: answer, checked_at: new Date().toISOString() };
        kvRowsFailed = null;
        try {
          writeKvRowsRecord(kvRowsPath, kvRows);
        } catch (err) {
          log.warn(`could not write ${kvRowsPath}: ${err instanceof Error ? err.message : String(err)}`);
        }
        log.info(
          `[worker ${config.worker_name}] K/V row-list attention on build ${build.tag}: ${
            answer === null ? "not in this build" : answer ? "enabled" : "not supported"
          }`
        );
      })
      .catch((err) => {
        kvRowsFailed = { build: build.tag, atMs: Date.now() };
        log.warn(
          `K/V row-list probe failed on build ${build.tag}: ${err instanceof Error ? err.message : String(err)}`
        );
      })
      .finally(() => {
        kvRowsProbing = false;
      });
  }

  async function probeBuildKvRows(build: ActiveBuild): Promise<boolean | null> {
    const fitPath =
      getInstalledBuild(buildsDir, build.tag)?.fit_params_path ??
      ["llama-fit-params.exe", "llama-fit-params"].map((n) => join(dirname(build.path), n)).find((p) => existsSync(p));
    // Builds without llama-fit-params are far older than row-list attention.
    if (!fitPath) return null;
    return probeKvRows({
      call: makeFitCaller(fitPath, { timeoutMs: 120_000 }),
      loadArgs: await modelLoadArgs(fitPath),
      prepare: (m) =>
        prepareHeaderModel({
          dir: join(headerCacheDir, "kv-rows-probe"),
          file: m.file,
          urlFor: (f) => hfResolveUrl(m.repo, f),
          headers: getWorkerHfHeaders(),
        }),
    });
  }

  // detectedHardware plus the latest --list-devices figures, when there are any,
  // and the K/V row-list answer for the active build.
  function currentHardware(): HardwareInfo {
    const hw = listedDevices ? mergeListedDevices(detectedHardware, listedDevices) : detectedHardware;
    return kvRowsCurrent() && kvRows?.kv_rows != null ? { ...hw, kv_rows: kvRows.kv_rows } : hw;
  }

  return { refreshListedDevices, refreshKvRows, currentHardware };
}
