// The llama.cpp build and backend this machine uses, and the jobs that install, switch and delete builds.

import { existsSync } from "node:fs";
import { dirname, join } from "node:path";
import {
  type ActivateBuildJobPayload,
  type Backend,
  backendOfAsset,
  type DeleteBuildJobPayload,
  type InstallBuildJobPayload,
} from "../../../../shared/types.js";
import type { DaemonManager } from "../daemon/manager.js";
import type { ActiveBuild } from "../jobs/services.js";
import {
  deleteBuild,
  getInstalledBuild,
  installBuild,
  listInstalledBuilds,
  reconcileBuildsDir,
  validateTag,
} from "../llama-builds.js";
import { log } from "../log.js";
import type { Activity } from "./activity.js";
import type { PersistConfig, WorkerConfig } from "./config.js";

/** Both change while the worker runs, so everyone reads them from here at the moment of use. */
export interface MachineSetup {
  // Mutable: activating a build of another backend switches the machine to it
  // (executeActivateBuildJob), since every test picks its build by this value.
  backend: Backend;
  // The active build is mutable at runtime (via an activate_build job) so a
  // version switch from the web UI takes effect on the next benchmark job
  // without restarting this process. It starts from config.json but is
  // persisted back to config.json on every switch so a restart doesn't revert
  // it.
  activeBuild: ActiveBuild | null;
}

// Only used by configuredBuild -- a build activated via
// the installed-build registry already carries its own server_path (see
// app/worker/src/llama-builds.ts's findServerBinary), found the same way at
// install time. This covers a llama_bench_path pinned by hand, predating
// that registry.
function deriveServerPath(benchPath: string): string | null {
  const dir = dirname(benchPath);
  for (const name of ["llama-server.exe", "llama-server"]) {
    const candidate = join(dir, name);
    if (existsSync(candidate)) return candidate;
  }
  return null;
}

/** The build config.json names, if its files are there. */
export function configuredBuild(config: WorkerConfig): ActiveBuild | null {
  const activeBuild: ActiveBuild | null =
    config.llama_bench_path && existsSync(config.llama_bench_path)
      ? {
          tag: config.llama_cpp_build,
          path: config.llama_bench_path,
          serverPath:
            (config.llama_server_path && existsSync(config.llama_server_path)
              ? config.llama_server_path
              : deriveServerPath(config.llama_bench_path)) ?? undefined,
        }
      : null;

  if (!activeBuild) {
    log.warn(
      `no active llama-bench build (llama_bench_path missing or not found: ` +
        `${config.llama_bench_path}). Install one via the Workers page before triggering a run.`
    );
  }
  return activeBuild;
}

// On load: check what llama.cpp builds are already present on disk so the
// Workers page reflects reality from the very first heartbeat -- including
// builds dropped into the folder by hand (no manifest yet), which
// reconcileBuildsDir adopts by synthesizing one. listInstalledBuilds then
// re-scans on every heartbeat, but doing this once up front (with logs)
// makes the startup state explicit in the worker's own console too.
export function scanBuildsDir(buildsDir: string, machine: MachineSetup): void {
  try {
    const imported = reconcileBuildsDir(buildsDir);
    const builds = listInstalledBuilds(buildsDir);
    if (builds.length === 0) {
      log.info(`llama.cpp builds dir ${buildsDir}: no builds installed yet`);
    } else {
      const activeTag = machine.activeBuild?.tag;
      log.info(
        `llama.cpp builds dir ${buildsDir}: ${builds.length} build(s) -- ` +
          builds
            .map((b) => `${b.tag}${b.cudart_name ? " (+cudart)" : ""}${b.tag === activeTag ? " [active]" : ""}`)
            .join(", ")
      );
      if (imported.length > 0) {
        log.info(`adopted ${imported.length} hand-dropped build(s): ${imported.map((b) => b.tag).join(", ")}`);
      }
    }
  } catch (err) {
    log.warn(`llama.cpp builds dir scan failed: ${err instanceof Error ? err.message : String(err)}`);
  }
}

export function createBuildJobs({
  machine,
  buildsDir,
  persistConfig,
  updateJobReport,
  daemon,
}: {
  machine: MachineSetup;
  buildsDir: string;
  persistConfig: PersistConfig;
  updateJobReport: Activity["updateJobReport"];
  daemon: DaemonManager;
}) {
  async function executeInstallBuildJob(payload: InstallBuildJobPayload): Promise<void> {
    updateJobReport({ phase: "downloading", detail: payload.asset_name, bytes: 0 });
    log.info(
      `installing llama.cpp build ${payload.tag} (${payload.asset_name})` +
        (payload.cudart_url ? ` + CUDA runtime ${payload.cudart_name}` : "")
    );
    const installed = await installBuild({
      buildsDir,
      tag: payload.tag,
      assetName: payload.asset_name,
      downloadUrl: payload.download_url,
      sizeBytes: payload.size_bytes,
      cudartName: payload.cudart_name,
      cudartUrl: payload.cudart_url,
      cudartSizeBytes: payload.cudart_size_bytes,
      // Byte-level progress rides the serial job's own ActiveJobReport (the
      // same channel a benchmark's phase ticks use) -- the heartbeat loop
      // drops to its fast 2s cadence while this phase is live, and the
      // Workers page renders it exactly like the Models page renders model
      // download progress.
      onProgress: (p) =>
        updateJobReport({
          phase: p.phase,
          bytes: p.bytes,
          ...(p.total_bytes !== undefined ? { total_bytes: p.total_bytes } : {}),
          detail: p.detail,
        }),
    });
    log.info(`installed llama.cpp build ${payload.tag} -> ${installed.bench_path}`);
  }

  async function executeActivateBuildJob(payload: ActivateBuildJobPayload): Promise<void> {
    validateTag(payload.tag);
    const build = getInstalledBuild(buildsDir, payload.tag);
    if (!build) throw new Error(`build ${payload.tag} is not installed`);
    machine.activeBuild = { tag: build.tag, path: build.bench_path, serverPath: build.server_path };
    // Tests pick their build by the machine's backend, so choosing a build of
    // another one has to switch it or the choice would do nothing. An imported
    // build's name says nothing about its backend: that leaves it alone.
    const buildBackend = backendOfAsset(build.asset_name);
    const switched = buildBackend != null && buildBackend !== machine.backend;
    if (switched) machine.backend = buildBackend;
    persistConfig({
      llama_cpp_build: build.tag,
      llama_bench_path: build.bench_path,
      llama_server_path: build.server_path,
      ...(switched ? { backend: buildBackend } : {}),
    });
    log.info(
      `activated llama.cpp build ${machine.activeBuild.tag}${switched ? `, switching this machine to the ${buildBackend} backend` : ""}`
    );
  }

  async function executeDeleteBuildJob(payload: DeleteBuildJobPayload): Promise<void> {
    validateTag(payload.tag);
    if (machine.activeBuild?.tag === payload.tag) {
      throw new Error("cannot delete the active build -- activate a different one first");
    }
    if (daemon.isServing(null, getInstalledBuild(buildsDir, payload.tag)?.server_path ?? null)) {
      throw new Error("the served model is running on this build -- unload it on the Serve page first");
    }
    deleteBuild(buildsDir, payload.tag);
    log.info(`deleted llama.cpp build ${payload.tag}`);
  }

  return { executeInstallBuildJob, executeActivateBuildJob, executeDeleteBuildJob };
}
