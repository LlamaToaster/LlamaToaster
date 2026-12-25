import { mkdirSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { settleSetAsides } from "./downloadVerify.js";
import { detectBackend, detectHardware } from "./hardware.js";
import { sleep, type WorkerServices } from "./jobs/services.js";
import { createLocalModelCache } from "./local-cache.js";
import { configureLogging, log } from "./log.js";
import { runStartupReconciliation } from "./model-scanner.js";
import { assertSafeFileStem } from "./modelPath.js";
import { killProcessesUnder } from "./orphans.js";
import { configuredBuild, createBuildJobs, type MachineSetup, scanBuildsDir } from "./process/activeBuild.js";
import { createActivity } from "./process/activity.js";
import { createWorkerAuth } from "./process/auth.js";
import { openConfig } from "./process/config.js";
import { startDebugEndpoint } from "./process/debugEndpoint.js";
import { createDownloadPool } from "./process/downloads.js";
import { createJobExecutor } from "./process/executeJob.js";
import { createHardwareReport } from "./process/hardwareReport.js";
import { createHeartbeat } from "./process/heartbeat.js";
import { createLocalModels } from "./process/localModels.js";
import { createMachineState } from "./process/machineState.js";
import { createModelDaemon } from "./process/modelDaemon.js";
import { runQueueLoop } from "./process/queueLoop.js";
import { pruneRawJson } from "./process/rawJson.js";
import { createServerReports } from "./process/serverReports.js";
import { logMachine } from "./process/startupLog.js";
import { ensureDefaultQualityCorpus } from "./qualityCorpus.js";
import { readGpuMemory } from "./vram.js";
import { getRocmSupport } from "./vps-client.js";

// Starts the worker: the steps below run in order, and each part gets what it
// needs from the ones before it. The parts themselves are in process/, the
// jobs in jobs/.

const __dirname = dirname(fileURLToPath(import.meta.url));
// resolve(), not join(): join() concatenates segments literally, so an
// ABSOLUTE WORKER_CONFIG value (e.g. a device-flow-enrolled config living
// outside this repo checkout entirely, MULTIUSER_PLAN.md §6.0) got silently
// nested under process.cwd() instead of used as-is -- resolve() treats a
// later absolute argument as an override, same as every shell's own path
// semantics, while still resolving a relative value against cwd() exactly
// as before.
const configPath = process.env.WORKER_CONFIG
  ? resolve(process.cwd(), process.env.WORKER_CONFIG)
  : join(__dirname, "..", "config.json");

const { config, persistConfig } = openConfig(configPath);

const buildsDir = resolve(config.llama_cpp_builds_dir ?? join(__dirname, "..", "llama-builds"));

// docs/plans/HEADER_FIT_PLAN.md: header placeholders for sizing a model that is
// not on this machine (worker/src/headerFit.ts). In the OS temp folder, never
// inside model_dir, so no scan or download ever takes one for a model; emptied
// at startup in case a crash left one behind, and after every use. Named per
// machine id: two workers on one box must not sweep each other's files.
const headerCacheDir = resolve(join(tmpdir(), `llamatoaster-header-cache-${config.machine_id}`));
try {
  rmSync(headerCacheDir, { recursive: true, force: true });
} catch {
  // A locked leftover is retried by the next job's own cleanup.
}

const logDir = resolve(config.log_dir ?? join(__dirname, "..", "logs"));
configureLogging(logDir, process.env.LOG_LEVEL);

// Initialize local model cache
const localModelCache = await createLocalModelCache(config.model_dir);

// One dedicated, structured log file per run (see setRunLogFile/
// executeBenchmarkJob), separate from the shared daily worker-*.log
// above -- pushed to the server on completion (pushTestLogIfPresent) and
// served back via GET /api/tests/:id/log, surfaced in the UI next to the CSV
// export whenever a run has a failed test (see TestDetail.tsx).
const runLogsDir = join(logDir, "runs");
try {
  mkdirSync(runLogsDir, { recursive: true });
} catch (err) {
  log.error(
    `could not create run-logs dir ${runLogsDir}: ${err instanceof Error ? err.message : String(err)} ` +
      `(per-run log files will be unavailable)`
  );
}

// N4 -- ships the bundled default quality corpus into corpora/ so a quality
// run never needs a manually placed dataset for the common case.
ensureDefaultQualityCorpus(join(config.model_dir, "corpora"), join(__dirname, "..", "assets", "default-corpus.txt"), log);

// run_id is always a uuid (server/src/routes/tests/trigger.ts's uuid()), but it also
// names files on this machine (the run log here, raw dumps in vps-client.ts's
// writeRawJson), so a bad one from a buggy or compromised server must not
// reach a path. Every job handler builds this path first, inside executeJob,
// so the throw fails that job instead of writing anywhere.
function runLogFilePath(runId: string): string {
  return join(runLogsDir, `${assertSafeFileStem(runId, "run id")}.log`);
}

const detectedHardware = await detectHardware();

// backend is optional in config.json -- when unset, detect it live from
// this machine's actual GPU rather than requiring it be hardcoded. An
// explicit value in config.json always wins (e.g. to force `cpu` on a box
// that does have a GPU).
//
// Whether an AMD GPU gets `rocm` or `vulkan` depends on AMD's support list,
// which the server refreshes daily from AMD's docs -- fetched here only when it
// can matter (no pinned backend, an AMD GPU present). If the server can't be
// reached, detectBackend falls back to its built-in snapshot of that list.
const needsRocmList =
  !config.backend && detectedHardware.gpu.some((g) => /amd|advanced micro devices/i.test(g.vendor));
const rocmSupport = needsRocmList ? await getRocmSupport(config.url) : null;
// Mutable: activating a build of another backend switches the machine to it
// (executeActivateBuildJob), since every test picks its build by this value.
const machine: MachineSetup = {
  backend: config.backend ?? detectBackend(detectedHardware.platform, detectedHardware.gpu, rocmSupport ?? undefined),
  activeBuild: null,
};
if (!config.backend) {
  log.info(`no backend set in config.json -- auto-detected "${machine.backend}" from hardware`);
}

logMachine(config, machine.backend, detectedHardware);

// Best-effort warm-up of the VRAM-reading path (worker/src/vram.ts). On
// Windows the generic backend's free/used reading spawns `powershell.exe`
// running Get-Counter against the "GPU Adapter Memory" category -- confirmed
// live that the *very first* invocation of that pipeline in a freshly
// started worker process pays real PowerShell-startup + performance-counter
// -provider cold-start cost that reliably exceeds vram.ts's own
// EXEC_TIMEOUT_MS (5s), silently returning "unavailable" for that one call
// only (a run's item 0's vram_free_before, specifically -- every later item
// succeeds instantly once the provider is warm). Firing this once here,
// before any real job can plausibly be claimed, means the first genuine
// captureFreeMemoryBaseline call (sampler.ts, used by runSweepItem/
// runSweepItemViaServer) already hits a warm path instead of paying
// that cost itself. Fire-and-forget and swallow all errors.
void readGpuMemory(machine.backend, undefined).catch(() => {});

machine.activeBuild = configuredBuild(config);

// Local port the worker binds llama-server to for MTP benchmarking (see
// worker/src/serverBench.ts). Only one job ever runs at a time per worker
// (the pull loop is strictly serial), so a fixed port carries no real
// collision risk -- config.mtp_server_port overrides it if needed.
const DEFAULT_MTP_SERVER_PORT = 8899;

const activity = createActivity();
const auth = createWorkerAuth({ config, persistConfig, detectedHardware });
const { withAuth, authToken } = auth;
const { resolveModelPath, resolveDownloadTarget, modelPathOrHeader } = createLocalModels({
  config,
  headerCacheDir,
  localModelCache,
});
const hardwareReport = createHardwareReport({
  config,
  machine,
  detectedHardware,
  buildsDir,
  headerCacheDir,
  kvRowsPath: join(__dirname, "..", "kv-rows.json"),
});
const { daemon, daemonTelemetryLoop, keepSpillBaseline } = createModelDaemon({
  config,
  configPath,
  machine,
  activity,
  currentHardware: hardwareReport.currentHardware,
  resolveModelPath,
  withAuth,
});
const { collectState, readBuildCpuIsa } = createMachineState({
  config,
  machine,
  buildsDir,
  localModelCache,
  activity,
  daemon,
  hardwareReport,
});
const reports = createServerReports({ config, withAuth, runLogFilePath });
const heartbeat = createHeartbeat({ config, activity, collectState, withAuth });

const services: WorkerServices = {
  url: config.url,
  machineId: config.machine_id!,
  workerName: config.worker_name,
  hardware: detectedHardware,
  buildsDir,
  modelDir: config.model_dir,
  rawJsonDir: config.raw_json_dir ?? join(config.model_dir, "raw"),
  benchTimeoutMs: config.bench_timeout_ms,
  serverPort: config.mtp_server_port ?? DEFAULT_MTP_SERVER_PORT,
  probeMaxLoads: heartbeat.probeMaxLoads,
  vramDiscrepancyPolicy: heartbeat.vramDiscrepancyPolicy,
  daemonHoldsGpu: () => daemon.holdsGpu(),
  readCpuIsa: readBuildCpuIsa,
  resolveModelPath,
  modelPathOrHeader,
  runLogFilePath,
  withAuth,
  keepSpillBaseline,
  sendTick: reports.sendTick,
  sendProbeAttemptTick: reports.sendProbeAttemptTick,
  safeItemTerminal: reports.safeItemTerminal,
  updateJobReport: activity.updateJobReport,
  pushTestLogIfPresent: reports.pushTestLogIfPresent,
};

const downloads = createDownloadPool({
  config,
  activity,
  localModelCache,
  authToken,
  resolveDownloadTarget,
  reports,
  kickHeartbeatSoon: heartbeat.kickHeartbeatSoon,
});
const jobs = createJobExecutor({
  config,
  services,
  daemon,
  buildJobs: createBuildJobs({
    machine,
    buildsDir,
    persistConfig,
    updateJobReport: activity.updateJobReport,
    daemon,
  }),
  localModelCache,
  resolveDownloadTarget,
  updateJobReport: activity.updateJobReport,
  authToken,
});

startDebugEndpoint(config, activity, machine);

// Once at startup (covers a worker that's restarted often enough that a
// periodic timer alone might rarely fire) and then daily -- a long-lived
// pm2-managed process is the common case, but there's no need for this to
// run any more often than that for a "delete stuff older than N days" check.
const RAW_JSON_PRUNE_INTERVAL_MS = 24 * 60 * 60 * 1000;
pruneRawJson(config);
setInterval(() => pruneRawJson(config), RAW_JSON_PRUNE_INTERVAL_MS).unref();

// A download that died with a different file set aside (downloadVerify.ts) left
// it hidden from the scanners; settled before the scan below sees the folder
// (audit 2026-11-15 F6). Nothing is downloading yet at this point.
{
  const settled = settleSetAsides(config.model_dir, resolve(config.raw_json_dir ?? join(config.model_dir, "raw")));
  for (const path of settled.restored) log.warn(`put back ${path}, set aside by a download that never finished`);
  for (const path of settled.dropped) log.warn(`removed ${path}: a finished download had already replaced it`);
  for (const { path, error } of settled.failed) log.warn(`couldn't settle ${path}: ${error}`);
}

// Run startup reconciliation after authentication is established
// This runs in the background and doesn't block startup
await auth.ensureAuthCredential();
await auth.ensureMachineKeyRegistered();

// Now start the reconciliation with the auth token
void runStartupReconciliation(
  config.model_dir,
  localModelCache,
  config.url,
  authToken,
  config.raw_json_dir
).catch((err) => {
  log.error(`Startup reconciliation failed: ${err instanceof Error ? err.message : String(err)}`);
});

scanBuildsDir(buildsDir, machine);

// llama.cpp processes left behind by a previous run of this worker that was
// killed outright (see orphans.ts) -- ended before claiming any job, so the
// next run doesn't measure beside them.
try {
  const ended = await killProcessesUnder(buildsDir);
  for (const p of ended) log.warn(`ended leftover llama.cpp process ${p.pid} from a previous worker run: ${p.path}`);
} catch (err) {
  log.warn(`could not check for leftover llama.cpp processes: ${err instanceof Error ? err.message : String(err)}`);
}

await daemon.start().catch((err) => log.warn(`daemon start failed: ${err instanceof Error ? err.message : String(err)}`));
heartbeat.startHeartbeatLoop();
void daemonTelemetryLoop();
void runQueueLoop({
  config,
  activity,
  daemon,
  collectState,
  withAuth,
  downloads,
  jobs,
  reportJobOutcome: reports.reportJobOutcome,
  kickHeartbeatSoon: heartbeat.kickHeartbeatSoon,
  shutdown,
});

// Ctrl+C / SIGTERM: take the llama.cpp children down too rather than leaving
// them holding VRAM (audit 2026-10-11 N10). Bounded, so a stuck process
// listing can't keep the worker from exiting.
let shuttingDown = false;
async function shutdown(signal: string, exitCode = 0): Promise<void> {
  if (shuttingDown) return;
  shuttingDown = true;
  log.info(`received ${signal}, shutting down...`);
  activity.currentJob?.kill();
  await Promise.race([daemon.shutdown().catch(() => undefined), sleep(3_000)]);
  await Promise.race([killProcessesUnder(buildsDir).catch(() => []), sleep(5_000)]);
  process.exit(exitCode);
}

// A stray throw or rejection would already end the process (Node's default).
// These make sure the reason reaches the log first, and that llama.cpp children
// don't outlive it holding VRAM (audit 2026-10-25 B5). The supervisor restarts it.
function crash(what: string, err: unknown): void {
  log.error(`${what} -- exiting: ${err instanceof Error ? (err.stack ?? err.message) : String(err)}`);
  void shutdown(what, 1).catch(() => process.exit(1));
}
process.on("uncaughtException", (err) => crash("uncaught exception", err));
process.on("unhandledRejection", (reason) => crash("unhandled rejection", reason));

process.on("SIGINT", () => void shutdown("SIGINT"));
process.on("SIGTERM", () => void shutdown("SIGTERM"));
