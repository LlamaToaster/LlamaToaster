import { createServer } from "node:http";
import { existsSync, rmSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join, resolve, relative, isAbsolute, sep, basename } from "node:path";
import { assertSafeFileStem, chooseModelPath, resolveInsideRoot } from "./modelPath.js";
import { KeyedLock } from "./keyedLock.js";
import { dropSetAside, finishPart, keepExistingTarget, restoreSetAside, setAsidePath, settleSetAsides } from "./downloadVerify.js";
import {
  readFileSync,
  writeFileSync,
  renameSync,
  mkdirSync,
  createWriteStream,
  createReadStream,
  unlinkSync,
  readdirSync,
  statSync,
  chmodSync,
} from "node:fs";
import { createHash, randomUUID } from "node:crypto";
import { generateMachineKey, signReenrol } from "./machine-key.js";
import { gzipSync } from "node:zlib";
import { hostname as osHostname, tmpdir } from "node:os";
import { pipeline } from "node:stream/promises";
import { Readable, Transform } from "node:stream";
// N1/N2/N5 -- the {engine:"server", spec:"off"} execution paths.
import { PROBE_MAX_LOADS } from "../../shared/probeLadder.js";
import { modelLoadArgs, readListDevices } from "./binary-probe.js";
import { captureFreeMemoryBaseline } from "./sampler.js";
import { readGpuMemory } from "./vram.js";
import {
  postTestItemUpdate,
  postModelDownloadResult,
  postHeartbeat,
  pollQueue,
  reportJobResult,
  pushTestLog,
  startDeviceEnrolment,
  pollDeviceToken,
  refreshWorkerSession,
  requestDeviceChallenge,
  registerMachineKey,
  HttpError,
  postProbeAttempt,
  getRocmSupport,
  postDaemonTelemetry,
} from "./vps-client.js";
import { makeFitCaller } from "./fitMap.js";
import { prepareHeaderModel, shardNames } from "./headerFit.js";
import { probeKvRows, readKvRowsRecord, writeKvRowsRecord, type KvRowsRecord } from "./kvRows.js";
import { killProcessesUnder } from "./orphans.js";
import { log, configureLogging, ansi, paint, colorsEnabled } from "./log.js";
import { DaemonManager, DaemonLoadCancelled, MAX_LOAD_JOB_AGE_MS } from "./daemon/manager.js";
import { DaemonStore } from "./daemon/store.js";
import type { DaemonLoadJobPayload } from "../../shared/daemonTypes.js";
import {
  listInstalledBuilds,
  getInstalledBuild,
  installBuild,
  deleteBuild,
  validateTag,
  reconcileBuildsDir,
} from "./llama-builds.js";
import { detectHardware, detectBackend, mergeListedDevices } from "./hardware.js";
import { readGgufInfo } from "./gguf.js";
import { formatGpuEntry, rawJsonSubdir } from "./benchOutput.js";
import { fetchExpectedSha256, getWorkerHfHeaders, hfResolveUrl, validateHfFile, validateHfRepo } from "./hf.js";
import { JobControl } from "./jobControl.js";
import { executeFitCheckJob } from "./jobs/fitCheck.js";
import { executeFitMapJob } from "./jobs/fitMap.js";
import { executeRunProbeJob } from "./jobs/probe.js";
import { executeMeasureQualityJob } from "./jobs/quality.js";
import { sleep, type ActiveBuild, type PreparedModel, type WorkerServices } from "./jobs/services.js";
import { executeBenchmarkJob } from "./jobs/sweep.js";
import { createLocalModelCache } from "./local-cache.js";
import { runStartupReconciliation, getModelFilesWithState, lookupHashes } from "./model-scanner.js";
import {
  type Model,
  type Backend,
  type InstalledBuild,
  type TestItemTickInput,
  type TestItemTerminalInput,
  type ModelDownloadCallbackInput,
  type WorkerStatePush,
  type ActiveJobReport,
  type QueueJob,
  type InstallBuildJobPayload,
  type ActivateBuildJobPayload,
  type DeleteBuildJobPayload,
  type DownloadModelJobPayload,
  type WorkerVramInfo,
  isVramDiscrepancyPolicy,
  type VramDiscrepancyPolicy,
  isValidProbeMaxLoads,
  WORKER_CAPABILITIES,
  backendOfAsset,
  type ProbeAttemptReport,
} from "../../shared/types.js";
import { detectSensorAvailability, LHM_HTTP_PORT, type SensorAvailability } from "./sensors.js";
import { readCpuIsa, readHelpText } from "./binary-probe.js";
import { ensureDefaultQualityCorpus } from "./qualityCorpus.js";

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

interface WorkerConfig {
  worker_name: string;
  // Optional on purpose -- omit it and the worker auto-detects a sensible
  // value from live hardware at startup (see the detectBackend call below).
  // Set it explicitly only to pin/override that (e.g. force `cpu` on a box
  // that does have a GPU).
  backend?: Backend;
  llama_cpp_build: string;
  llama_bench_path: string;
  model_dir: string;
  url: string;
  // Stable id this worker persists locally, generated once on first boot and
  // reused across restarts -- this, not worker_name, is what identifies this
  // machine to the server (MULTIUSER_PLAN.md §1.2). Self-announced: the
  // first heartbeat/queue-poll carrying a machine_id the server has never
  // seen creates its `workers` row.
  machine_id?: string;
  // Stage 1 (legacy, still supported): a single shared secret authenticating
  // every worker, checked as a Bearer token on every pull-queue call. Kept
  // working unchanged for an already-deployed worker whose config.json was
  // never migrated -- only consulted when session_token below is absent (see
  // ensureAuthCredential and server/src/worker-auth.ts's dual-mode
  // authenticateWorker, MULTIUSER_PLAN.md §1.15/§3.5).
  worker_shared_token?: string;
  // Stage 3: this worker's own per-worker session, normally obtained once via
  // device-code enrolment (see ensureAuthCredential below) and persisted back
  // here so a restart doesn't re-enrol. Takes priority over
  // worker_shared_token when both happen to be present.
  session_token?: string;
  // Rotates alongside session_token (see refreshWorkerSession) -- presented
  // only to POST /api/auth/refresh, never to any other route.
  refresh_token?: string;
  // Ed25519 machine identity (worker/src/machine-key.ts), generated once on
  // first boot. The server learns the public half at enrolment; signing a
  // server nonce with the private half is what lets this machine re-enrol
  // without a human re-approving it. Never logged.
  machine_public_key?: string;
  machine_private_key?: string;
  raw_json_dir?: string;
  bench_timeout_ms?: number;
  llama_cpp_builds_dir?: string;
  log_dir?: string;
  // llama-server sibling of llama_bench_path, used only for MTP benchmarking
  // (see worker/src/serverBench.ts). Auto-derived from llama_bench_path's
  // own directory if unset -- only needed here at all to support a manually
  // pinned llama_bench_path that predates the installed-build registry (see
  // deriveServerPath below); a build installed via the Workers page already
  // gets its server_path recorded in that registry directly.
  llama_server_path?: string;
  // Fixed local port the worker binds llama-server to for MTP benchmarking.
  // Only one job ever runs at a time per worker (the pull loop is strictly
  // serial), so a fixed port is simpler than allocating one dynamically and
  // has no collision risk in practice.
  mtp_server_port?: number;
  // How long to keep raw stdout/stderr dumps (see writeRawJson below) before
  // a periodic janitor deletes them -- see pruneRawJson. Split in two since
  // a failed item's raw output is the main reason these files are worth
  // keeping at all (see the app's own results table for successful numbers),
  // so it defaults to a much longer/indefinite retention than a successful
  // item's, which is mostly redundant with what's already in the DB.
  raw_json_retention_days?: number;
  // Unset (the default) means "never auto-delete failed items' raw output."
  raw_json_retention_days_failed?: number;
  // Optional, off by default -- a local-only diagnostic endpoint
  // (127.0.0.1-bound /health), NOT used for dispatch: the worker needs no
  // inbound HTTP at all under the pull model (MULTIUSER_PLAN.md §1.11).
  debug_port?: number;
  // How many download_model jobs this worker runs concurrently -- everything
  // else (benchmark, install_build, ...) stays strictly serial regardless of
  // this value (see workerMain's downloadJobPool). Defaults to 2 if unset;
  // a local, per-machine resource tuning knob, same posture as backend/
  // llama_bench_path above -- no server-side UI to set it, edit config.json.
  max_concurrent_downloads?: number;
}

function loadConfig(): WorkerConfig {
  const raw = readFileSync(configPath, "utf8");
  const parsed = JSON.parse(raw) as WorkerConfig & { vps_url?: string };
  // Back-compat for a config.json written before the vps_url -> url rename --
  // persistConfig below re-serializes under the new key on next write, so
  // this only ever matters for the very first load after upgrading.
  if (parsed.url === undefined && parsed.vps_url !== undefined) {
    parsed.url = parsed.vps_url;
  }
  delete parsed.vps_url;
  return parsed;
}

const config = loadConfig();

// Best-effort -- chmod is a no-op on Windows (systeminformation-detected
// platform, not checked here directly) for the POSIX mode bits used, but the
// call itself doesn't throw for a plain 0o600, so this stays safe to call
// unconditionally on every platform. config.json holds a 90-day bearer
// credential once session_token is populated (MULTIUSER_PLAN.md §3.5), same
// as the shared secret it replaces, so this runs regardless of which auth
// mode is active.
function secureConfigFile(): void {
  try {
    chmodSync(configPath, 0o600);
  } catch (err) {
    log.debug(`could not chmod config.json to 0600: ${err instanceof Error ? err.message : String(err)}`);
  }
}

function persistConfig(patch: Partial<WorkerConfig>): void {
  const merged = { ...config, ...patch };
  const tmp = `${configPath}.tmp`;
  // Owner-only from the moment it exists: this holds the session and refresh
  // tokens and the machine's private key, and a rename keeps the temp file's mode
  // (audit 2026-09-27 L5). A leftover temp file keeps its old mode on rewrite,
  // hence the chmod as well. Both are no-ops for the bits used on Windows.
  writeFileSync(tmp, JSON.stringify(merged, null, 2), { encoding: "utf8", mode: 0o600 });
  chmodSync(tmp, 0o600);
  renameSync(tmp, configPath);
  secureConfigFile();
  Object.assign(config, patch);
}

secureConfigFile(); // lock down permissions even if this run never calls persistConfig

if (!config.machine_id) {
  const generated = randomUUID();
  persistConfig({ machine_id: generated });
  // The id itself is not logged: worker logs get pasted into public bug
  // reports, and machine_id is a lookup key into the server (C1).
  log.info("generated new machine_id");
}
if (!config.machine_public_key || !config.machine_private_key) {
  const key = generateMachineKey();
  persistConfig({ machine_public_key: key.publicKeyPem, machine_private_key: key.privateKeyPem });
  log.info("generated new machine key");
}
// No hard requirement on worker_shared_token/session_token here anymore --
// see ensureAuthCredential below, called once hardware detection has run
// (device enrolment needs platform/arch): neither being set is the normal
// state for a fresh install and triggers enrolment rather than failing.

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
// executeBenchmarkJob below), separate from the shared daily worker-*.log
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

// run_id is always a uuid (server/src/routes/tests.ts's uuid()), but it also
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
let backend: Backend =
  config.backend ?? detectBackend(detectedHardware.platform, detectedHardware.gpu, rocmSupport ?? undefined);
if (!config.backend) {
  log.info(`no backend set in config.json -- auto-detected "${backend}" from hardware`);
}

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
          detectedHardware.unified_memory ? " (unified memory)" : detectedHardware.mem_type ? ` ${detectedHardware.mem_type}` : ""
        }`
      : "unavailable (systeminformation reported no usable total)"
  }`
);
log.info(
  `[worker ${config.worker_name}] GPU: ${
    detectedHardware.gpu.length > 0
      ? detectedHardware.gpu.map((g) => formatGpuEntry(g)).join(", ")
      : "none detected"
  }`
);

// Windows AMD/Intel adapters have no vendor CLI for clock/temperature
// (nvidia-smi is NVIDIA-only), so on win32 their adapter sensors come from
// LibreHardwareMonitor alone (worker/src/sensors.ts's readLhmSensors): it must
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
// runSweepItemViaServer below) already hits a warm path instead of paying
// that cost itself. Fire-and-forget and swallow all errors.
void readGpuMemory(backend, undefined).catch(() => {});

// The active build is mutable at runtime (via an activate_build job) so a
// version switch from the web UI takes effect on the next benchmark job
// without restarting this process. It starts from config.json but is
// persisted back to config.json on every switch so a restart doesn't revert
// it.

// Only used for the config.json-seeded path below -- a build activated via
// the installed-build registry already carries its own server_path (see
// worker/src/llama-builds.ts's findServerBinary), found the same way at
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

let activeBuild: ActiveBuild | null =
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

// Resolves a registered Model to a concrete file path under model_dir, by what
// the local model cache knows the file to be before where it sits (see
// chooseModelPath). A hand-dropped file commonly lives at a
// different path than the canonical HF one -- e.g. "Qwen3.5-9B-PRISM-DQ.gguf"
// at the repo root while its HF filename is "Qwen3.5-9B/Qwen3.5-9B-PRISM-DQ.gguf"
// (subfolder) -- and resolving straight from hf_file alone is what produced
// the "model file not found at F:\...\Qwen3.5-9B\Qwen3.5-9B-PRISM-DQ.gguf"
// benchmark failure. Throws when the file at that path is known to be another
// one; a model with no file at all gets its own path back, for the caller's
// "not found" message.
async function resolveModelPath(model: Model): Promise<string> {
  const { choice, name, root, direct } = await chooseLocalModel(model, {});
  if (choice.kind === "different") {
    throw new Error(
      `the file at ${name} is not this model: it hashes to ${choice.actual}, not ${model.id}. Remove or rename it, or refresh this machine's models if it was just replaced.`
    );
  }
  if (choice.kind === "none") return direct;
  if (choice.path !== name) {
    log.info(`model ${model.id}: resolved to ${choice.path} (model_dir-relative), not its own path ${name}`);
  }
  return resolve(root, choice.path);
}

// The containment rule, then chooseModelPath over this machine's file cache.
async function chooseLocalModel(model: Model, opts: { exactOnly?: boolean }) {
  const name = model.source === "local" ? model.filename : model.hf_file ?? model.filename;
  if (!name) {
    throw new Error(`model ${model.id} has no filename to resolve (source=${model.source})`);
  }
  const root = resolve(config.model_dir);
  const direct = resolve(root, name);
  const rel = relative(root, direct);
  if (rel.startsWith("..") || isAbsolute(rel)) {
    throw new Error(`model filename resolves outside model_dir: ${name}`);
  }
  const entries = await localModelCache.getAll();
  const choice = chooseModelPath(model, name.split(sep).join("/"), entries, (p) => existsSync(resolve(root, p)), opts);
  if (choice.kind === "found") {
    const chosen = relative(root, resolve(root, choice.path));
    if (chosen.startsWith("..") || isAbsolute(chosen)) {
      throw new Error(`model file resolves outside model_dir: ${choice.path}`);
    }
  }
  return { choice, name, root, direct };
}

// Same containment rule as resolveModelPath, applied to a raw filename
// coming from a download/delete job rather than a registered Model.
function resolveDownloadTarget(hfFile: string): string {
  const resolved = resolveInsideRoot(config.model_dir, hfFile);
  if (!resolved) throw new Error(`hf_file must name a file inside model_dir: ${hfFile}`);
  return resolved;
}

const DEFAULT_RAW_JSON_RETENTION_DAYS_OK = 14;

// Deletes files older than retentionDays from one raw-json bucket (ok/ or
// failed/) by mtime -- best-effort, a file that vanishes mid-scan (e.g. a
// concurrent write, vanishingly unlikely here since nothing else touches
// this directory) or can't be stat'd is just skipped, not fatal.
function pruneRawJsonDir(dir: string, retentionDays: number): void {
  if (!existsSync(dir)) return;
  const cutoff = Date.now() - retentionDays * 24 * 60 * 60 * 1000;
  let deleted = 0;
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    if (!entry.isFile()) continue;
    const full = join(dir, entry.name);
    try {
      if (statSync(full).mtimeMs < cutoff) {
        unlinkSync(full);
        deleted++;
      }
    } catch {
      // vanished or unreadable between listing and stat/unlink -- skip it
    }
  }
  if (deleted > 0) {
    log.info(`pruned ${deleted} raw JSON file(s) from ${dir} (older than ${retentionDays}d)`);
  }
}

// Successful items default to a bounded retention (their numbers are
// already durably in the DB -- the raw dump is only useful for a short
// window of "let me double-check something"). Failed items default to
// never auto-pruned (raw_json_retention_days_failed unset): they're the
// main reason these files exist at all, and failures are the exception,
// not the rule, so they don't grow unbounded the way successful-run dumps
// would over months of active benchmarking.
function pruneRawJson(): void {
  const rawDir = resolve(config.raw_json_dir ?? join(config.model_dir, "raw"));
  pruneRawJsonDir(rawJsonSubdir(rawDir, "ok"), config.raw_json_retention_days ?? DEFAULT_RAW_JSON_RETENTION_DAYS_OK);
  if (config.raw_json_retention_days_failed != null) {
    pruneRawJsonDir(rawJsonSubdir(rawDir, "failed"), config.raw_json_retention_days_failed);
  }
}

// Hashes a file already fully on disk, streamed rather than read whole into
// memory (models are often multiple GB). Used by executeDownloadModelJob
// AFTER the download completes, not inline during the write -- a Range-
// resumed download only streams the NEW bytes, so hashing inline would only
// ever cover the tail written in this particular process run, not bytes
// written by an earlier attempt before a pause/restart. One full sequential
// read of the file is a bounded, known cost regardless of how many times a
// download was paused and resumed.
function hashFile(path: string): Promise<{ sha256: string; byteLength: number }> {
  return new Promise((resolve, reject) => {
    const hash = createHash("sha256");
    let byteLength = 0;
    const rs = createReadStream(path);
    rs.on("data", (chunk: Buffer) => {
      hash.update(chunk);
      byteLength += chunk.length;
    });
    rs.on("end", () => resolve({ sha256: hash.digest("hex"), byteLength }));
    rs.on("error", reject);
  });
}

// Local port the worker binds llama-server to for MTP benchmarking (see
// worker/src/serverBench.ts). Only one job ever runs at a time per worker
// (the pull loop is strictly serial), so a fixed port carries no real
// collision risk -- config.mtp_server_port overrides it if needed.
const DEFAULT_MTP_SERVER_PORT = 8899;

// Whether a job is currently executing -- drives WorkerStatePush.status
// (collectState below). Set/cleared only by workerMain's own loop.
let busy = false;

// Stop and pause for the job running right now (see jobControl.ts), null between
// jobs. Driven by the heartbeat's control response; the executors are handed the
// object itself rather than reading this.
let currentJob: JobControl | null = null;

// What the heartbeat loop reports as ActiveJobReport while a job is running
// -- job_id is set once when a job is claimed (workerMain) and never
// undefined while `busy` is true. Phase/detail/item_idx/bytes are updated by
// whichever job executor is currently running (updateJobReport below).
let currentJobReport: ActiveJobReport | null = null;

function updateJobReport(patch: Partial<Omit<ActiveJobReport, "job_id">>): void {
  if (!currentJobReport) return;
  Object.assign(currentJobReport, patch);
}

// Concurrently-running download_model jobs -- separate from currentJobReport
// above, which stays reserved for the ONE serial (benchmark/build) job slot.
// Keyed by job_id. workerMain's downloadJobPool adds/removes entries as
// downloads start and finish; the heartbeat loop reports Array.from(...) of
// this on every beat (postHeartbeat's activeDownloads param) regardless of
// whether the worker is otherwise idle or busy.
const activeDownloadReports = new Map<string, ActiveJobReport>();
// One AbortController per active download, used by requestDownloadStop
// (delivered via the heartbeat's cancel_job_ids, same channel requestStop
// uses for the serial job) to cancel a specific in-flight fetch -- keyed
// alongside activeDownloadReports rather than merged into it since
// AbortController isn't JSON-serializable state.
const activeDownloadControllers = new Map<string, AbortController>();

function updateDownloadReport(jobId: string, patch: Partial<Omit<ActiveJobReport, "job_id">>): void {
  const cur = activeDownloadReports.get(jobId);
  if (cur) Object.assign(cur, patch);
}

// Delivered on the heartbeat's cancel_job_ids -- the download equivalent of
// requestStop below. No-ops if jobId doesn't name a download this worker is
// currently tracking (e.g. a stale/duplicate signal after it already
// finished on its own).
// The reason is what a job stopped while still waiting for another download of
// its file reports (runDownloadJob); a running one reports its own.
function requestDownloadStop(jobId: string, reason = "paused by user"): void {
  activeDownloadControllers.get(jobId)?.abort(new Error(reason));
}

// Job ids the server has told this worker to discard (Cancel Download,
// server/src/routes/workers.ts's cancel route -> heartbeat's
// discard_job_ids), as opposed to merely pause (cancel_job_ids alone) --
// executeDownloadModelJob checks this on abort to decide whether to delete
// the .part file or keep it for resume. Cleared in runDownloadJob's finally
// alongside activeDownloadReports/activeDownloadControllers.
const discardRequestedJobIds = new Set<string>();

function requestDownloadDiscard(jobId: string): void {
  discardRequestedJobIds.add(jobId);
  requestDownloadStop(jobId, "cancelled by user");
}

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
  const binary = activeBuild?.serverPath ?? activeBuild?.path;
  if (!activeBuild || !binary) return;
  const fresh = listedDevicesBuildTag === activeBuild.tag && Date.now() - listedDevicesAtMs < LISTED_DEVICES_REFRESH_MS;
  if (fresh) return;
  listedDevicesAtMs = Date.now();
  listedDevicesBuildTag = activeBuild.tag;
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

// Whether the active build attends through K/V row lists here (worker/src/kvRows.ts):
// probed once per build and backend while idle, kept in kv-rows.json for the
// Chrome extension's native helper too. A failed probe is retried after an hour.
const kvRowsPath = join(__dirname, "..", "kv-rows.json");
let kvRows: KvRowsRecord | null = readKvRowsRecord(kvRowsPath);
let kvRowsProbing = false;
let kvRowsFailed: { build: string; atMs: number } | null = null;
const KV_ROWS_RETRY_MS = 60 * 60 * 1000;

function kvRowsCurrent(): boolean {
  return !!activeBuild && kvRows?.build === activeBuild.tag && kvRows.backend === backend;
}

function refreshKvRows(): void {
  const build = activeBuild;
  if (!build || kvRowsProbing || kvRowsCurrent()) return;
  if (kvRowsFailed?.build === build.tag && Date.now() - kvRowsFailed.atMs < KV_ROWS_RETRY_MS) return;
  kvRowsProbing = true;
  const probedBackend = backend;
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
      log.warn(`K/V row-list probe failed on build ${build.tag}: ${err instanceof Error ? err.message : String(err)}`);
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
function currentHardware(): typeof detectedHardware {
  const hw = listedDevices ? mergeListedDevices(detectedHardware, listedDevices) : detectedHardware;
  return kvRowsCurrent() && kvRows?.kv_rows != null ? { ...hw, kv_rows: kvRows.kv_rows } : hw;
}

function toInstalledBuildList(): InstalledBuild[] {
  return listInstalledBuilds(buildsDir).map((b) => ({
    tag: b.tag,
    asset_name: b.asset_name,
    installed_at: b.installed_at,
    active: activeBuild?.tag === b.tag,
    bench_path: b.bench_path,
    server_path: b.server_path,
    fit_params_path: b.fit_params_path,
  }));
}

// The Serve page's model daemon (docs/plans/MODEL_DAEMON_PLAN.md). Its state file
// sits next to config.json, with the same owner-only permissions.
const daemonStore = new DaemonStore(join(dirname(configPath), "daemon-state.json"), (msg) => log.warn(msg));
const daemon = new DaemonManager(
  {
    get backend() {
      return backend;
    },
    hardware: () => currentHardware(),
    activeServer: () => (activeBuild?.serverPath ? { tag: activeBuild.tag, path: activeBuild.serverPath } : null),
    helpText: (path) => readHelpText(path),
    resolveModelPath: (model) => resolveModelPath(model),
    resolveModelDirFile: (filename) => {
      const root = resolve(config.model_dir);
      const target = resolve(root, filename);
      const rel = relative(root, target);
      if (rel === "" || rel.startsWith("..") || isAbsolute(rel)) throw new Error(`file resolves outside model_dir: ${filename}`);
      if (!existsSync(target)) throw new Error(`file not found in model_dir: ${filename}`);
      return target;
    },
    log,
    onChange: () => wakeDaemonTelemetry?.(),
  },
  daemonStore
);

// One self-reported snapshot sent on every heartbeat/queue poll -- replaces
// the old live GET /health + GET /llama-cpp + GET /hardware fan-out
// (MULTIUSER_PLAN.md §1.5). n_layer/mtp_layers are deliberately NOT read per
// file here -- that would mean a GGUF header parse for potentially hundreds
// of files on every 10s heartbeat. The common case (a model downloaded
// through this app) already has n_layer/mtp_layers on the MODEL's own
// registered metadata, set once at download time (see
// executeDownloadModelJob) -- this per-file list is only consulted as a
// fallback for models registered another way, and for those it correctly
// reports "unknown" rather than paying that cost on every heartbeat.
//
// vram is read fresh here too (see shared/types.ts's WorkerVramInfo doc
// comment) -- there's no more server->worker proxy to serve NewRun.tsx's
// pre-flight VRAM-fit banner on demand (MULTIUSER_PLAN.md §1.11), so this
// heartbeat is the only place that reading happens. Skipped entirely while
// busy: not meaningful for pre-flight fit-checking against a machine that's
// already running something, and avoids a second concurrent readGpuMemory
// call alongside MemorySampler's own (see captureFreeMemoryBaseline).
async function collectState(): Promise<WorkerStatePush> {
  // A loaded model is treated like a running job here: its buffers would read as
  // "used" for a fit banner, and the Windows GPU counter query disturbs inference
  // timing, so these wait until it is gone. Telemetry reads memory while watched.
  const quiet = busy || daemon.holdsGpu();
  if (!quiet) await refreshListedDevices();
  if (!quiet) refreshKvRows();
  const vram = quiet
    ? undefined
    : await captureFreeMemoryBaseline(backend)
        .then((baseline): WorkerVramInfo => ({ ok: true, backend, ...baseline }))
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
    const probed = await detectSensorAvailability(backend).catch(() => null);
    if (probed && (probed.clock || probed.temp)) {
      sensorAvailability = probed;
    }
  }
  return {
    machine_id: config.machine_id!,
    // §0.7/N1/N2/N4 version-skew gates -- dispatch refuses to enqueue a job
    // type this worker never heard of, so what it CAN do is said out loud
    // rather than discovered mid-fleet by a crash.
    capabilities: [...WORKER_CAPABILITIES],
    // Always the object form (never null): the client distinguishes "reported,
    // unavailable" from "absent -- predates the field entirely", and this
    // worker version always reports.
    sensors: sensorAvailability ?? { clock: false, temp: false, source: null },
    cpu_isa: detectedCpuIsa,
    hostname: osHostname(),
    backend,
    hardware: currentHardware(),
    installed_builds: toInstalledBuildList(),
    model_files: await getModelFilesWithState(localModelCache, config.model_dir),
    status: busy ? "busy" : "idle",
    vram,
  };
}

// N6 -- the ISA the CURRENTLY-EXECUTING build dispatches on, parsed once per
// binary identity when a benchmark job resolves its build (see
// binary-probe.ts). Recorded on this run's result rows so a > 2x PP gap
// between two machines on the same build tag has an explanation attached.
let detectedCpuIsa: string | null = null;

async function readBuildCpuIsa(benchPath: string): Promise<string | null> {
  detectedCpuIsa = await readCpuIsa(benchPath).catch(() => null);
  return detectedCpuIsa;
}
// M6 -- declared on every heartbeat so a machine card can say "clock · temp
// available" up front. See collectState() above: a positive detection
// latches, a negative one is retried on this cadence -- bounded so each
// heartbeat doesn't pay a fresh probe cost indefinitely.
let sensorAvailability: SensorAvailability | null = null;
let sensorProbedAtMs = 0;
const SENSOR_PROBE_BACKOFF_MS = 10 * 60 * 1000;

const ITEM_RETRY_DELAYS_MS = [2000, 4000, 8000, 16000, 32000];

// classifyFailure and its OOM_STDERR_PATTERN now live in bench.ts (imported
// above), so the runtime-server/probe path in jobs/probe.ts can
// classify a crash through the exact same rule instead of a second inline
// regex copy.

// The worker has no local record of a run once it's dispatched -- the server
// is the only place run/item status lives. If a terminal update can't reach
// it, retry with backoff rather than silently dropping the outcome and
// leaving that item (and potentially the whole run) stuck "running" forever
// with no way to recover it short of manual DB surgery.
async function safeItemTerminal(
  runId: string,
  idx: number,
  payload: TestItemTerminalInput
): Promise<void> {
  for (let attempt = 0; ; attempt++) {
    try {
      await withAuth((token) => postTestItemUpdate(config.url, token, runId, idx, payload, 10_000));
      log.info(`item update ok for run ${runId} item ${idx} (status=${payload.status}, attempt ${attempt + 1})`);
      return;
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      if (attempt >= ITEM_RETRY_DELAYS_MS.length) {
        log.error(
          `item update failed for run ${runId} item ${idx} after ${attempt + 1} attempts, giving up: ${message}`
        );
        return;
      }
      const delay = ITEM_RETRY_DELAYS_MS[attempt];
      log.warn(
        `item update attempt ${attempt + 1} failed for run ${runId} item ${idx}, retrying in ${delay}ms: ${message}`
      );
      await sleep(delay);
    }
  }
}

// Reports a finished job's outcome, retrying on its own -- separately from
// executing the job, so a network blip while reporting success can never be
// turned into an ok:false that fails a job (and for install_build, its whole
// run) that actually worked (audit 2026-10-11 N5). The job stays this
// worker's active one meanwhile, so heartbeats keep its lease alive. If
// every attempt fails, the server requeues the job once the lease runs out;
// the re-run skips finished items (BenchmarkJob.completed_idx) and repeated
// item reports are no-ops. A 4xx (e.g. the job is no longer ours) isn't
// worth retrying.
async function reportJobOutcome(jobId: string, outcome: { ok: true } | { ok: false; error: string }): Promise<void> {
  for (let attempt = 0; ; attempt++) {
    try {
      await withAuth((token) => reportJobResult(config.url, token, config.machine_id!, jobId, outcome));
      return;
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      const clientError = err instanceof HttpError && err.status >= 400 && err.status < 500 && err.status !== 408 && err.status !== 429;
      if (clientError || attempt >= ITEM_RETRY_DELAYS_MS.length) {
        log.error(`could not report job ${jobId} ${outcome.ok ? "completion" : "failure"} to the server, giving up: ${message}`);
        return;
      }
      const delay = ITEM_RETRY_DELAYS_MS[attempt];
      log.warn(`reporting job ${jobId} failed (attempt ${attempt + 1}), retrying in ${delay}ms: ${message}`);
      await sleep(delay);
    }
  }
}

// Fire-and-forget: losing one tick is harmless (the next tick or the
// terminal update above catches the server up), so this deliberately doesn't
// retry or block the caller on the network round trip.
function sendTick(runId: string, idx: number, tick: TestItemTickInput): void {
  withAuth((token) => postTestItemUpdate(config.url, token, runId, idx, tick, 3000)).catch((err) => {
    log.debug(
      `tick failed for run ${runId} item ${idx} (non-fatal): ${err instanceof Error ? err.message : String(err)}`
    );
  });
}

// N2 live progress -- same fire-and-forget posture as sendTick above: losing
// one rung's tick is harmless (the final postProbeResult call at the end of
// the ladder still reports everything through replaceForRun), so this
// deliberately doesn't retry or block the ladder loop on the round trip.
function sendProbeAttemptTick(runId: string, seq: number, attempt: ProbeAttemptReport): void {
  withAuth((token) => postProbeAttempt(config.url, token, runId, seq, attempt)).catch((err) => {
    log.debug(
      `probe attempt tick failed for run ${runId} seq ${seq} (non-fatal): ${err instanceof Error ? err.message : String(err)}`
    );
  });
}

// Same retry-with-backoff posture as safeItemTerminal above -- this is the
// only thing that gets a completed download registered as a Model
// server-side, so losing it silently would leave a fully downloaded file on
// disk the app never learns about. Returns whether delivery ultimately
// succeeded so callers can distinguish that from a silently-swallowed
// failure -- see executeDownloadModelJob's success path, which used to
// report the job as complete even when this returned false.
async function safeReportDownloadResult(payload: ModelDownloadCallbackInput): Promise<boolean> {
  const key = `${payload.hf_repo}/${payload.hf_file}`;
  for (let attempt = 0; ; attempt++) {
    try {
      await withAuth((token) => postModelDownloadResult(config.url, token, payload, 10_000));
      log.info(`download callback ok for ${key} (ok=${payload.ok}, attempt ${attempt + 1})`);
      return true;
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      if (attempt >= ITEM_RETRY_DELAYS_MS.length) {
        log.error(`download callback failed for ${key} after ${attempt + 1} attempts, giving up: ${message}`);
        return false;
      }
      const delay = ITEM_RETRY_DELAYS_MS[attempt];
      log.warn(`download callback attempt ${attempt + 1} failed for ${key}, retrying in ${delay}ms: ${message}`);
      await sleep(delay);
    }
  }
}

// Operator-set action for VRAM discrepancies (shared/types.ts's
// VramDiscrepancyPolicy), refreshed from HeartbeatResponse.app_settings on
// every beat -- flipping it on the supervise dashboard reaches an in-flight
// run within one ~10s interval, applying from the next item onward.
let vramDiscrepancyPolicy: VramDiscrepancyPolicy = "warn";

// Operator-set hard cap on real model loads per N2 probe run (shared/
// types.ts's AppSettings.probeMaxLoads), refreshed from HeartbeatResponse.
// app_settings on every beat exactly like vramDiscrepancyPolicy above.
// Seeded from shared/probeLadder.ts's own PROBE_MAX_LOADS rather than a
// second hardcoded default, so the two can never drift apart before the
// first heartbeat lands -- the live value from the server takes over on the
// very first successful beat either way.
let probeMaxLoads: number = PROBE_MAX_LOADS;

// Best-effort push of a completed run's log to the server (MULTIUSER_PLAN.md
// §1.10) -- gzipped, identified by X-Machine-Id. Called from
// executeBenchmarkJob's finally block regardless of outcome (stopped/failed
// runs still get a log). A failure here is logged but never thrown -- losing
// the log is unfortunate, not a reason to fail the whole job when every item
// already reported its own outcome individually.
async function pushTestLogIfPresent(runId: string): Promise<void> {
  try {
    const path = runLogFilePath(runId);
    if (!existsSync(path)) return;
    const text = readFileSync(path, "utf8");
    const gzipped = gzipSync(Buffer.from(text, "utf8"));
    await withAuth((token) => pushTestLog(config.url, token, config.machine_id!, runId, gzipped));
    log.info(`run ${runId}: log pushed (${gzipped.length}B gzipped)`);
  } catch (err) {
    log.warn(`run ${runId}: failed to push log (non-fatal): ${err instanceof Error ? err.message : String(err)}`);
  }
}

// A path llama-fit-params can size: the model file when this machine has it,
// else a sparse placeholder holding its real header (worker/src/headerFit.ts).
async function modelPathOrHeader(model: Model, slot: string, opts: { exactOnly?: boolean } = {}): Promise<PreparedModel> {
  // A file that is known or suspected to be some other file doesn't count as
  // this model when its header can answer instead.
  const { choice, name, root, direct } = await chooseLocalModel(model, opts);
  const hasHfSource = !!model.hf_repo && !!model.hf_file;
  if (choice.kind === "found" && (choice.proven || !opts.exactOnly || !hasHfSource)) {
    const local = resolve(root, choice.path);
    // A split model is only here when every shard is; otherwise fit would fail on
    // the missing ones when the headers can answer.
    const localDir = dirname(local);
    const complete = shardNames(basename(local)).every((f) => existsSync(join(localDir, f)));
    if (complete || !hasHfSource) {
      return { path: local, source: "local", fetchedBytes: 0, cleanup: async () => {} };
    }
  }
  if (!model.hf_repo || !model.hf_file) {
    if (choice.kind === "different") {
      throw new Error(`the file at ${name} is not this model, and the model has no Hugging Face source to size it from`);
    }
    throw new Error(`model file not found at ${direct}, and the model has no Hugging Face source to size it from`);
  }
  validateHfRepo(model.hf_repo);
  validateHfFile(model.hf_file);
  const repoId = model.hf_repo;
  const hm = await prepareHeaderModel({
    dir: join(headerCacheDir, slot.replace(/[^A-Za-z0-9_-]/g, "_")),
    file: model.hf_file,
    urlFor: (f) => hfResolveUrl(repoId, f),
    headers: getWorkerHfHeaders(),
  });
  return { path: hm.path, source: "header", fetchedBytes: hm.fetchedBytes, cleanup: hm.cleanup };
}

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
  activeBuild = { tag: build.tag, path: build.bench_path, serverPath: build.server_path };
  // Tests pick their build by the machine's backend, so choosing a build of
  // another one has to switch it or the choice would do nothing. An imported
  // build's name says nothing about its backend: that leaves it alone.
  const buildBackend = backendOfAsset(build.asset_name);
  const switched = buildBackend != null && buildBackend !== backend;
  if (switched) backend = buildBackend;
  persistConfig({
    llama_cpp_build: build.tag,
    llama_bench_path: build.bench_path,
    llama_server_path: build.server_path,
    ...(switched ? { backend: buildBackend } : {}),
  });
  log.info(`activated llama.cpp build ${activeBuild.tag}${switched ? `, switching this machine to the ${buildBackend} backend` : ""}`);
}

async function executeDeleteBuildJob(payload: DeleteBuildJobPayload): Promise<void> {
  validateTag(payload.tag);
  if (activeBuild?.tag === payload.tag) {
    throw new Error("cannot delete the active build -- activate a different one first");
  }
  if (daemon.isServing(null, getInstalledBuild(buildsDir, payload.tag)?.server_path ?? null)) {
    throw new Error("the served model is running on this build -- unload it on the Serve page first");
  }
  deleteBuild(buildsDir, payload.tag);
  log.info(`deleted llama.cpp build ${payload.tag}`);
}

// jobId identifies this download in activeDownloadReports (workerMain's
// downloadJobPool sets up the initial entry before calling this, and cleans
// it -- and the AbortController this reacts to on pause -- up afterward,
// regardless of outcome). Reporting goes through updateDownloadReport, never
// the serial-job updateJobReport/currentJobReport, since several of these
// can be running at once.
async function executeDownloadModelJob(
  jobId: string,
  payload: DownloadModelJobPayload,
  signal: AbortSignal
): Promise<void> {
  validateHfRepo(payload.hf_repo);
  validateHfFile(payload.hf_file);
  const target = resolveDownloadTarget(payload.hf_file);
  const partPath = `${target}.part`;
  mkdirSync(dirname(target), { recursive: true });
  const progressKey = `${payload.hf_repo}/${payload.hf_file}`;
  const downloadStartedAt = Date.now();
  updateDownloadReport(jobId, { phase: "downloading", bytes: 0, detail: progressKey });

  // Obtain expected SHA256 BEFORE download (spec: Before download obtain expected SHA256)
  let expectedSha256: string | null = null;
  try {
    // The server resolves it at enqueue time (and enforces it on the
    // callback); an older server doesn't, so fall back to asking HF.
    expectedSha256 = payload.expected_sha256 ?? (await fetchExpectedSha256(payload.hf_repo, payload.hf_file));
    if (expectedSha256) log.info(`expected SHA256 for ${progressKey}: ${expectedSha256}`);
    else log.info(`no expected SHA256 available for ${progressKey} (non-LFS or HF lookup failed)`);
  } catch {
    // leave as null -> post-hash fallback to index existence check
  }

  try {
    // A .part left over from an earlier attempt (paused, crashed, or a
    // transient network drop) is resumed via an HTTP Range request rather
    // than restarted from byte 0 -- see the 206 handling below. If the
    // target itself already exists, the transfer is already done (e.g. this
    // job is a fresh re-queue of a download whose earlier attempt finished
    // downloading but never got registered -- see the "already present"
    // branch below); either way, hashing/metadata/registration always still
    // run afterward, since "the bytes are on disk" and "the catalog knows
    // about it" are two different things.
    let resumeFrom = 0;
    // Left by an attempt that died before it could put the file back.
    restoreSetAside(target);
    const hadTarget = existsSync(target);
    if (hadTarget) updateDownloadReport(jobId, { phase: "finalizing", detail: "hashing" });
    let hashed = await keepExistingTarget(target, expectedSha256, hashFile);
    if (hashed) {
      log.info(`${progressKey} already present at ${target}, skipping re-download`);
    } else {
      if (hadTarget) {
        log.warn(`${progressKey}: the file at ${target} isn't the one wanted -- set aside as ${setAsidePath(target)} until the download is verified`);
        updateDownloadReport(jobId, { phase: "downloading", detail: progressKey });
      }
      try {
        resumeFrom = statSync(partPath).size;
      } catch {
        resumeFrom = 0;
      }
      if (resumeFrom > 0) log.info(`resuming ${progressKey} from byte ${resumeFrom} (${partPath})`);
      else log.info(`downloading ${progressKey} -> ${target}`);

      const sourceUrl = hfResolveUrl(payload.hf_repo, payload.hf_file);
      // Resolver bucket benefits from HF_TOKEN (3000->5000 anonymous->free,
      // PRO 12000, Team 20000 etc) and benefits from precise RateLimit t= retry
      // (mirrors huggingface_hub 1.2.0+ smart retry for downloads).
      const baseHeaders: Record<string, string> = { "user-agent": "llamatoaster-worker" };
      if (resumeFrom > 0) baseHeaders.range = `bytes=${resumeFrom}-`;
      const headers = getWorkerHfHeaders(baseHeaders);
      let upstream = await fetch(sourceUrl, { headers, redirect: "follow", signal });
      // Smart 429 retry: parse RateLimit t= like huggingface_hub does for resolvers.
      if (upstream.status === 429) {
        const tRaw = upstream.headers.get("ratelimit") ?? upstream.headers.get("RateLimit") ?? "";
        const tm = tRaw.match(/t\s*=\s*(\d+)/i) ?? upstream.headers.get("retry-after")?.match(/(\d+)/);
        const waitSec = tm ? Number(tm[1]) : 15;
        const waitMs = Number.isFinite(waitSec) && waitSec > 0 && waitSec <= 300 ? waitSec * 1000 : 15000;
        log.warn(`[hf] download 429 for ${progressKey} (resolvers bucket) -- retrying after ${Math.ceil(waitMs / 1000)}s`);
        await new Promise((r) => setTimeout(r, waitMs));
        upstream = await fetch(sourceUrl, { headers, redirect: "follow", signal });
      }
      if (!upstream.body || (!upstream.ok && upstream.status !== 206)) {
        throw new Error(`download failed: ${upstream.status} ${upstream.statusText}`);
      }

      // Some CDN edges/mirrors don't honor Range and just return 200 with
      // the full body -- appending that on top of existing bytes would
      // corrupt the file, so treat it as a fresh download instead of
      // trusting our own resumeFrom.
      const resumed = upstream.status === 206;
      if (resumeFrom > 0 && !resumed) {
        log.warn(`${progressKey}: server ignored the Range request, restarting from byte 0`);
        resumeFrom = 0;
      }

      const contentLength = Number(upstream.headers.get("content-length"));
      const totalBytes = Number.isFinite(contentLength) && contentLength > 0 ? contentLength + resumeFrom : undefined;
      if (totalBytes) updateDownloadReport(jobId, { total_bytes: totalBytes });
      updateDownloadReport(jobId, { bytes: resumeFrom });

      const tracker = new Transform({
        transform(chunk: Buffer, _enc, cb) {
          const cur = activeDownloadReports.get(jobId);
          updateDownloadReport(jobId, { bytes: (cur?.bytes ?? resumeFrom) + chunk.length });
          cb(null, chunk);
        },
      });
      await pipeline(
        Readable.fromWeb(upstream.body as any),
        tracker,
        createWriteStream(partPath, { flags: resumed ? "a" : "w" })
      );
      const elapsedMs = Date.now() - downloadStartedAt;
      log.info(`downloaded ${progressKey} -> ${partPath} in ${elapsedMs}ms`);
      updateDownloadReport(jobId, { phase: "finalizing", detail: "hashing" });
      hashed = await finishPart(partPath, target, expectedSha256, hashFile);
      try {
        if (dropSetAside(target)) log.warn(`${progressKey}: replaced the different file that was at ${target}`);
      } catch (err) {
        log.warn(`${progressKey}: couldn't remove ${setAsidePath(target)}: ${err instanceof Error ? err.message : String(err)}`);
      }
    }
    const { sha256, byteLength } = hashed!;

    // Download verification: compare expected vs actual (spec: After download calculate SHA256, compare, detect corruption)
    let verificationState: "verified" | "unknown" = "unknown";
    if (expectedSha256) {
      // keepExistingTarget/finishPart let nothing else this far.
      verificationState = "verified";
      log.info(`Download verified: ${progressKey} hash matches expected ${expectedSha256}`);
    } else {
      // Fallback: check HF index existence (covers mirrored/cached expected unavailable)
      try {
        const hashes = await lookupHashes(config.url, authToken, [sha256]);
        const match = hashes.get(sha256);
        if (match) {
          verificationState = "verified";
          log.info(`Download verified via HF index: ${progressKey} matches ${match.repo_id}/${match.filename}`);
        } else {
          verificationState = "unknown";
          log.info(`Download hash not found in HF index: ${progressKey}`);
        }
      } catch (err) {
        log.warn(`Hash lookup failed for ${progressKey}: ${err instanceof Error ? err.message : String(err)}`);
        verificationState = "unknown";
      }
    }

    updateDownloadReport(jobId, { detail: "reading GGUF metadata" });
    const {
      n_layer,
      mtp_layers,
      quant,
      param_count,
      trained_ctx,
      n_head_kv,
      head_dim_k,
      head_dim_v,
      n_embd,
      n_head,
      sliding_window,
      sliding_window_pattern,
      shared_kv_layers,
      kv_layout,
      debugReason,
    } = await readGgufInfo(target);
    log.info(
      `gguf metadata for ${progressKey}: n_layer=${n_layer ?? "unknown"} mtp_layers=${mtp_layers ?? "unknown"} ` +
        `quant=${quant ?? "unknown"} ` +
        `param_count=${param_count ?? "unknown"} trained_ctx=${trained_ctx ?? "unknown"} ` +
        `n_head_kv=${n_head_kv ?? "unknown"} head_dim_k=${head_dim_k ?? "unknown"} ` +
        `head_dim_v=${head_dim_v ?? "unknown"} sliding_window=${sliding_window ?? "none"} ` +
        `sliding_window_pattern=${sliding_window_pattern ?? "unknown"} shared_kv_layers=${shared_kv_layers ?? "none"}` +
        `${debugReason ? ` (${debugReason})` : ""}`
    );

    // Update local cache with the new file info. Identity (hf_model_id) and
    // integrity (state) are recorded independently: this file came from
    // payload.hf_repo/payload.hf_file by construction, so that provenance is
    // stamped even when the hash couldn't be verified against anything yet
    // (no expected SHA + not indexed) -- previously an "unknown"-state
    // download lost its identity until a much later scan re-derived it. GGUF
    // header metadata is stamped here too (with gguf_checked_at so a later
    // reconciliation's backfillGgufMetadata doesn't re-read it) -- the same
    // fields go to the server's catalog via the callback below, and keeping
    // a copy in the cache means this file's heartbeat reports them even if
    // the callback registration raced a scan.
    await localModelCache.upsert({
      path: payload.hf_file,
      size: byteLength,
      mtime: statSync(target).mtimeMs,
      sha256,
      hf_model_id: `${payload.hf_repo}/${payload.hf_file}`,
      // This upsert *is* a fresh identity stamp -- stamping hf_checked_at now
      // means the entry won't look stale (and trigger a redundant re-lookup)
      // until the usual 24h re-verify window elapses.
      hf_checked_at: Date.now(),
      n_layer: n_layer ?? undefined,
      mtp_layers: mtp_layers ?? undefined,
      quant: quant ?? undefined,
      param_count: param_count ?? undefined,
      trained_ctx: trained_ctx ?? undefined,
      n_head_kv: n_head_kv ?? undefined,
      head_dim_k: head_dim_k ?? undefined,
      head_dim_v: head_dim_v ?? undefined,
      n_embd: n_embd ?? undefined,
      n_head: n_head ?? undefined,
      sliding_window: sliding_window ?? undefined,
      sliding_window_pattern: sliding_window_pattern ?? undefined,
      shared_kv_layers: shared_kv_layers ?? undefined,
      kv_layout: kv_layout ?? undefined,
      gguf_checked_at: Date.now(),
      last_verified: Date.now(),
      state: verificationState,
    });

    // No explicit "refresh" call needed here: collectState reads model_files
    // straight from localModelCache on every heartbeat/queue poll
    // (getModelFilesWithState), so the upsert above is visible to the server
    // within one beat.

    const reported = await safeReportDownloadResult({
      worker: config.worker_name,
      machine_id: config.machine_id,
      hf_repo: payload.hf_repo,
      hf_file: payload.hf_file,
      ok: true,
      sha256,
      size_bytes: byteLength,
      n_layer,
      mtp_layers,
      quant,
      param_count,
      trained_ctx,
      n_head_kv,
      head_dim_k,
      head_dim_v,
      n_embd,
      n_head,
      sliding_window,
      sliding_window_pattern,
      shared_kv_layers,
      kv_layout,
    });
    if (!reported) {
      // The file is on disk and hashed, but the server never learned about
      // it -- surface this as a real job failure instead of letting
      // workerMain report {ok: true} for a download the catalog never
      // registered (see server/src/routes/workers.ts's registerModel call).
      throw new Error(`downloaded ${progressKey} but the completion callback never got through`);
    }
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    try {
      restoreSetAside(target);
    } catch (restoreErr) {
      log.warn(`${progressKey}: couldn't put ${setAsidePath(target)} back: ${restoreErr instanceof Error ? restoreErr.message : String(restoreErr)}`);
    }
    const discard = signal.aborted && discardRequestedJobIds.has(jobId);
    if (discard) {
      // Cancel Download (routes/workers.ts's cancel route ->
      // requestDownloadDiscard) -- unlike a plain pause, the .part is
      // deleted: there's nothing to resume, this download is being thrown
      // away outright.
      try {
        unlinkSync(partPath);
        log.info(`model download cancelled for ${progressKey} (.part deleted)`);
      } catch (unlinkErr) {
        log.warn(
          `model download cancelled for ${progressKey}, but couldn't delete .part: ${
            unlinkErr instanceof Error ? unlinkErr.message : String(unlinkErr)
          }`
        );
      }
    } else if (signal.aborted) {
      // Paused (routes/workers.ts's pause route -> requestDownloadStop) --
      // the .part file is deliberately left in place so a fresh
      // download_model job for the same file resumes instead of restarting.
      // Still reported as a job failure (worker_jobs.status='failed', same
      // posture as a user-stopped benchmark job -- see requestStop's own
      // comment) since nothing further will happen for THIS job.
      const keptBytes = (() => {
        try {
          return statSync(partPath).size;
        } catch {
          return 0;
        }
      })();
      log.info(`model download paused for ${progressKey} (${keptBytes} bytes kept for resume)`);
    } else {
      log.error(`model download failed for ${progressKey}: ${message}`);
    }
    await safeReportDownloadResult({
      worker: config.worker_name,
      machine_id: config.machine_id,
      hf_repo: payload.hf_repo,
      hf_file: payload.hf_file,
      ok: false,
      error: discard ? "cancelled by user" : signal.aborted ? "paused by user" : message,
    });
    throw err; // also mark the worker_jobs row itself failed
  }
}

// Only asks: workerMain exits once this job's outcome has been reported. A fixed
// delay here could beat a slow report, and the job would then be handed out
// again and stop the worker's next run as well (audit 2026-10-18 A10).
let exitAfterJob = false;
async function executeShutdownWorkerJob(): Promise<void> {
  log.info("shutdown requested from server -- exiting once that's reported");
  exitAfterJob = true;
}

async function executeDeleteModelFileJob(payload: { filename: string }): Promise<void> {
  validateHfFile(payload.filename);
  const target = resolveDownloadTarget(payload.filename);
  if (daemon.isServing(target, null)) {
    throw new Error("this file is being served -- unload it on the Serve page first");
  }
  if (!existsSync(target)) {
    // Already absent -- the desired end state already holds, so this is
    // treated as a harmless success (idempotent) rather than a failure.
    log.warn(`delete_model_file: file already absent, nothing to do: ${payload.filename}`);
    return;
  }
  unlinkSync(target);
  log.info(`deleted model file ${payload.filename}`);
}

async function executeRefreshModelsJob(): Promise<void> {
  log.info("Starting model directory refresh via job queue");
  await runStartupReconciliation(
    config.model_dir,
    localModelCache,
    config.url,
    () => authToken,
    config.raw_json_dir
  );
  log.info("Model directory refresh completed");
}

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
  probeMaxLoads: () => probeMaxLoads,
  vramDiscrepancyPolicy: () => vramDiscrepancyPolicy,
  daemonHoldsGpu: () => daemon.holdsGpu(),
  readCpuIsa: readBuildCpuIsa,
  resolveModelPath,
  modelPathOrHeader,
  runLogFilePath,
  withAuth,
  sendTick,
  sendProbeAttemptTick,
  safeItemTerminal,
  updateJobReport,
  pushTestLogIfPresent,
};

// download_model is deliberately NOT handled here -- workerMain's
// downloadJobPool intercepts and dispatches it before a job ever reaches
// this function (see the loop below), so the type excludes it: a stray call
// with one would be a real bug, not something to silently execute serially.
type SerialQueueJob = Exclude<QueueJob, { type: "download_model" }>;

async function executeJob(control: JobControl, job: SerialQueueJob): Promise<void> {
  switch (job.type) {
    case "benchmark":
      return executeBenchmarkJob(services, control, job.payload);
    case "install_build":
      return executeInstallBuildJob(job.payload);
    case "activate_build":
      return executeActivateBuildJob(job.payload);
    case "delete_build":
      return executeDeleteBuildJob(job.payload);
    case "delete_model_file":
      return executeDeleteModelFileJob(job.payload);
    case "run_probe":
      return executeRunProbeJob(services, control, job.payload);
    case "measure_quality":
      return executeMeasureQualityJob(services, control, job.payload);
    case "fit_map":
      return executeFitMapJob(services, control, job.payload);
    case "refresh_models":
      return executeRefreshModelsJob();
    case "shutdown_worker":
      return executeShutdownWorkerJob();
    case "fit_check":
      return executeFitCheckJob(services, control, job.payload);
    case "daemon_load":
      return executeDaemonLoadJob(control, job.payload);
    case "daemon_unload":
      return daemon.unload();
  }
}

// Does this job measure the machine or fill its GPU? A loaded model next to it
// would make a benchmark silently wrong, so these unload it first. A Record over
// the union, so a new job type cannot be added without answering the question.
const JOB_NEEDS_GPU_TO_ITSELF: Record<SerialQueueJob["type"], boolean> = {
  benchmark: true,
  run_probe: true,
  measure_quality: true,
  fit_map: true,
  // Answers with a clear error while a model is loaded (DAEMON_FIT_REFUSAL) rather
  // than unloading someone's model to answer a question about another.
  fit_check: false,
  install_build: false,
  activate_build: false,
  delete_build: false,
  delete_model_file: false,
  refresh_models: false,
  shutdown_worker: false,
  // Stops whatever is loaded by itself.
  daemon_load: false,
  daemon_unload: false,
};

async function executeDaemonLoadJob(job: JobControl, payload: DaemonLoadJobPayload): Promise<void> {
  if (Date.now() - payload.requested_at > MAX_LOAD_JOB_AGE_MS) {
    throw new Error("this load was requested too long ago, so it was skipped");
  }
  await daemon.applyConfig(payload.config, { onlyIfNewer: true });
  updateJobReport({ phase: "loading", detail: `Loading ${payload.spec.model_name}` });
  try {
    await daemon.load(payload.spec, {
      onSpawn: (proc) => job.attach(proc),
      isCancelled: () => job.stopped,
    });
  } catch (err) {
    if (err instanceof DaemonLoadCancelled) throw new Error("load cancelled");
    throw err;
  } finally {
    // The process now belongs to the daemon: a later Stop on some other job must
    // not reach it through this variable.
    job.detach();
  }
}

function jobInitialPhase(type: QueueJob["type"]): ActiveJobReport["phase"] {
  return type === "download_model"
    ? "downloading"
    : type === "fit_check"
      ? "benchmarking"
      : "loading";
}

// Delivered on the heartbeat's control.cancel_job_ids -- ignored unless it
// names the job actually running right now (a stale or mismatched signal,
// e.g. one arriving just after this job already finished on its own,
// naturally no-ops here rather than killing an unrelated process).
function requestStop(jobId: string): void {
  if (currentJob?.jobId !== jobId) return;
  currentJob.requestStop();
  log.info(`job ${jobId}: stop requested via heartbeat control`);
}

// Resolved once by ensureAuthCredential (called near the bottom of this
// file, after hardware detection) and mutated in place by refreshAuth on a
// 401 -- every outbound authenticated call reads these fresh via withAuth
// rather than capturing a value, so a mid-process refresh takes effect on
// the very next call without restarting anything.
let authToken!: string;
let refreshToken: string | undefined;
// True once this worker is authenticating via a per-worker session (Stage
// 3) rather than the legacy shared secret (Stage 1) -- only a session can be
// refreshed; a 401 under the shared-secret path just means static
// misconfiguration (wrong/rotated WORKER_SHARED_TOKEN), nothing to retry.
let sessionAuth = false;

// Device-code enrolment (MULTIUSER_PLAN.md §3.1 step 2-3, §3.5) -- called
// only when this worker holds neither a session nor the legacy shared
// secret, i.e. a genuinely fresh install. Blocks until a human approves the
// printed code (or it expires), since there is nothing useful this worker
// can do before it has a credential.
// Starts a device enrolment, signing a fresh server challenge with this
// machine's key so an owned machine is approved without a human (security
// finding C1). A machine the server doesn't know yet, or whose key the owner
// revoked, simply gets a normal code to approve. A challenge failure (e.g. an
// older server without the route) falls back to an unsigned start.
async function startSignedEnrolment() {
  let proof: { nonce: string; signature: string } | undefined;
  try {
    const { nonce } = await requestDeviceChallenge(config.url, config.machine_id!);
    proof = { nonce, signature: signReenrol(config.machine_private_key!, nonce, config.machine_id!) };
  } catch (err) {
    log.warn(`[worker ${config.worker_name}] could not get a reconnect challenge (${err instanceof Error ? err.message : String(err)}) -- asking for approval instead`);
  }
  return startDeviceEnrolment(config.url, {
    machine_id: config.machine_id!,
    hostname: osHostname(),
    platform: detectedHardware.platform,
    arch: detectedHardware.arch,
    hardware: detectedHardware,
    public_key: config.machine_public_key,
    ...proof,
  });
}

function adoptSession(sessionToken: string, refresh: string): void {
  persistConfig({ session_token: sessionToken, refresh_token: refresh });
  authToken = sessionToken;
  refreshToken = refresh;
  sessionAuth = true;
}

// Called when the refresh token itself is dead (long offline, or revoked).
// Reconnects with the machine key when the server still trusts it, so a
// machine that sat offline past its refresh window comes back on its own.
// When it doesn't (the owner revoked the machine), this shows THAT attempt's
// code and waits for the owner, exactly like a first enrolment -- rather than
// returning and letting the heartbeat/queue loops retry every 10s, which
// would mint a fresh, never-shown code each time. Both loops await the same
// refreshInFlight promise, so they pause together while it waits.
async function reconnectAfterLostSession(): Promise<void> {
  const start = await startSignedEnrolment();
  if (start.approved) {
    const poll = await pollDeviceToken(config.url, start.device_code);
    if (poll.state === "approved") {
      adoptSession(poll.session_token, poll.refresh_token);
      log.info(`[worker ${config.worker_name}] reconnected with this machine's key`);
      return;
    }
  }
  log.warn(`[worker ${config.worker_name}] this machine's session was revoked -- its owner has to approve it again`);
  await awaitHumanApproval(start);
}

// Registers this machine's key with the server once, for a machine enrolled
// before keys existed (trust on first use). Harmless to repeat: the server
// keeps the first key it gets and reports anything else as a conflict.
async function ensureMachineKeyRegistered(): Promise<void> {
  if (!sessionAuth || !config.machine_public_key) return;
  try {
    const result = await withAuth((token) => registerMachineKey(config.url, token, config.machine_public_key!));
    if (result === "registered") log.info(`[worker ${config.worker_name}] machine key registered with the server`);
    if (result === "conflict") {
      log.warn(
        `[worker ${config.worker_name}] the server has a different key on file for this machine -- ` +
          `if it ever needs to reconnect, its owner will be asked to approve it`
      );
    }
  } catch (err) {
    // An older server (404) or a transient failure -- retried next start.
    log.warn(`[worker ${config.worker_name}] could not register machine key: ${err instanceof Error ? err.message : String(err)}`);
  }
}

async function enrolDevice(): Promise<void> {
  log.info(`[worker ${config.worker_name}] no credential configured -- starting device enrolment`);
  const start = await startSignedEnrolment();
  if (start.approved) {
    const poll = await pollDeviceToken(config.url, start.device_code);
    if (poll.state === "approved") {
      adoptSession(poll.session_token, poll.refresh_token);
      log.info(`[worker ${config.worker_name}] reconnected with this machine's key -- no approval needed`);
      return;
    }
  }
  await awaitHumanApproval(start);
}

// Shows the code from an enrolment start and polls until a human approves it
// (or it expires).
async function awaitHumanApproval(start: Awaited<ReturnType<typeof startDeviceEnrolment>>): Promise<void> {
  log.info(
    `[worker ${config.worker_name}] to connect this machine, open the LlamaToaster site -> Workers page -> "Add a machine" (${config.url}${start.verification_uri})`
  );
  // A one-time credential buried in a stream of INFO lines is easy to miss
  // -- boxed banner so it's unmissable in both the console and the daily log
  // file, plus the instruction of where the code actually goes. On an
  // interactive terminal the critical pieces are highlighted (bold-yellow
  // header, bold-bright-green code); log files and piped output get the same
  // text with the escape sequences stripped out by worker/src/log.ts.
  const color = colorsEnabled();
  const border = "=".repeat(66);
  const codeBanner = [
    "",
    paint(color, `${ansi.cyan}${ansi.bold}`, border),
    paint(color, `${ansi.bold}${ansi.yellow}`, "  ACTION REQUIRED -- CONNECT THIS MACHINE TO LLAMATOASTER"),
    "",
    '  Enter this code on the Workers page ("Add a machine"):',
    "",
    `            ${paint(color, `${ansi.bold}\x1b[92m`, start.user_code)}`,
    "",
    paint(color, ansi.dim, `  (opens at: ${config.url}${start.verification_uri})`),
    paint(color, ansi.dim, `  (expires in ${Math.round(start.expires_in / 60)} minutes)`),
    paint(color, `${ansi.cyan}${ansi.bold}`, border),
  ].join("\n");
  log.info(`[worker ${config.worker_name}]${codeBanner}`);

  const deadline = Date.now() + start.expires_in * 1000;
  while (Date.now() < deadline) {
    await sleep(start.interval * 1000);
    const poll = await pollDeviceToken(config.url, start.device_code);
    if (poll.state === "approved") {
      adoptSession(poll.session_token, poll.refresh_token);
      log.info(`[worker ${config.worker_name}] device approved -- connected`);
      return;
    }
    if (poll.state === "expired") {
      throw new Error("device enrolment code expired before it was approved -- restart the worker to try again");
    }
    // pending -- a human hasn't approved it yet, keep polling.
  }
  throw new Error("device enrolment timed out waiting for approval -- restart the worker to try again");
}

// Resolves which credential this worker authenticates with, preferring an
// existing per-worker session, falling back to the legacy shared secret for
// an already-deployed Stage 1 worker, and only running the interactive
// enrolment flow above when neither is configured at all (a fresh install).
async function ensureAuthCredential(): Promise<void> {
  if (config.session_token) {
    authToken = config.session_token;
    refreshToken = config.refresh_token;
    sessionAuth = true;
    return;
  }
  if (config.worker_shared_token) {
    authToken = config.worker_shared_token;
    sessionAuth = false;
    log.info(
      `[worker ${config.worker_name}] using legacy worker_shared_token auth -- remove it from config.json and restart to switch to per-worker device enrolment`
    );
    return;
  }
  await enrolDevice();
}

// Shared by every concurrent refreshAuth call (see below) so the heartbeat
// loop and workerMain's queue loop -- which run concurrently and can both
// hit a 401 around the same moment, e.g. right after a session is revoked
// from Settings -- never each present the refresh token independently. A
// refresh token is single-use (server/src/db/repo.ts's sessionRepo.rotate);
// the second caller to present an already-rotated-away one would trip the
// server's replay detection and get the WHOLE session revoked (server/src/
// routes/sessions.ts) -- worse than either caller just waiting for the
// other's in-flight refresh to finish.
let refreshInFlight: Promise<void> | null = null;

// Rotates this worker's session and swaps authToken/refreshToken in place --
// called reactively on a 401 from any session-authenticated call (see
// withAuth below), never on a timer (see refreshWorkerSession's own doc
// comment for why a fixed schedule isn't needed). Persists the rotated pair
// immediately: the server's refresh-replay detection revokes the whole
// session if a stale refresh token is ever presented again (server/src/
// routes/sessions.ts), so a crash between rotating here and persisting would
// strand this worker on a refresh token the server no longer accepts.
async function refreshAuth(): Promise<void> {
  if (!sessionAuth || !refreshToken) throw new Error("session expired and no refresh token is available");
  if (refreshInFlight) return refreshInFlight;
  refreshInFlight = (async () => {
    let rotated;
    try {
      rotated = await refreshWorkerSession(config.url, refreshToken!);
    } catch (err) {
      // The refresh token itself is dead (expired after a long time offline,
      // or revoked): reconnect with the machine key, or -- if the owner
      // revoked this machine -- show a code and wait for their approval.
      if (err instanceof HttpError && err.status === 401) return reconnectAfterLostSession();
      throw err;
    }
    persistConfig({ session_token: rotated.session_token, refresh_token: rotated.refresh_token });
    authToken = rotated.session_token;
    refreshToken = rotated.refresh_token;
    log.info(`[worker ${config.worker_name}] session refreshed`);
  })();
  try {
    await refreshInFlight;
  } finally {
    refreshInFlight = null;
  }
}

// Wraps every session-authenticated outbound call with a single transparent
// retry after refreshing on a 401 -- so a session that went stale while this
// process was asleep/offline (past its sliding-expiry window, see
// refreshWorkerSession's doc comment) self-heals on the very next call
// instead of failing forever. A no-op passthrough under the Stage 1
// shared-token path (sessionAuth false), where a 401 has nothing to refresh.
async function withAuth<T>(fn: (token: string) => Promise<T>): Promise<T> {
  try {
    return await fn(authToken);
  } catch (err) {
    if (sessionAuth && err instanceof HttpError && err.status === 401) {
      await refreshAuth();
      return await fn(authToken);
    }
    throw err;
  }
}

const HEARTBEAT_INTERVAL_MS = 10_000;
// While a download is active, this is the only channel that carries its
// progress to the server (see activeDownloadReports/updateDownloadReport
// above and the client's poll comment in Models.tsx) -- 10s made the
// progress bar sit at 0 for up to 10s after a download starts and made
// speed look like it's stalling/spiking, since the client's 2s poll was
// mostly re-reading the same stale sample. A short cadence specifically
// while downloads are in flight fixes both without changing the idle-worker
// heartbeat rate (and its server-load characteristics) at all.
const HEARTBEAT_INTERVAL_ACTIVE_DOWNLOAD_MS = 2_000;
// How soon kickHeartbeatSoon() (called the instant a download job is
// claimed) fires an out-of-cycle heartbeat -- short enough that the client's
// first 2s progress poll after starting a download has real data to show,
// long enough to not race the fetch() that's still resolving headers/status.
const HEARTBEAT_KICK_DELAY_MS = 300;

let heartbeatTimer: ReturnType<typeof setTimeout> | undefined;

// Runs forever, independent of job execution (MULTIUSER_PLAN.md §1.9) --
// this is what lets the server see this worker as "busy" with live progress
// for the whole duration of a job, and what delivers cancel/pause control
// directives with a worst-case ~10s latency (or ~2s while a download is
// active -- see HEARTBEAT_INTERVAL_ACTIVE_DOWNLOAD_MS above). A
// self-rescheduling setTimeout rather than setInterval so the delay can
// react to activeDownloadReports each tick, and so kickHeartbeatSoon() below
// can pull the next tick forward instead of waiting on a fixed schedule.
async function heartbeatTick(): Promise<void> {
  try {
    const state = await collectState();
    const res = await withAuth((token) =>
      postHeartbeat(config.url, token, state, currentJobReport, Array.from(activeDownloadReports.values()), 10_000)
    );
    // discard_job_ids is a subset of cancel_job_ids -- mark discards FIRST
    // so executeDownloadModelJob's abort handler (which may run
    // synchronously off the abort() call inside requestDownloadStop) sees
    // discardRequestedJobIds already populated for this job.
    for (const jobId of res.control.discard_job_ids) requestDownloadDiscard(jobId);
    for (const jobId of res.control.cancel_job_ids) {
      requestStop(jobId);
      requestDownloadStop(jobId);
    }
    currentJob?.setPaused(res.control.pause);
    // Settings propagation channel (see HeartbeatResponse.app_settings) --
    // an unrecognized/absent value keeps whatever policy is current, so an
    // older server or a bad row can never reset a running worker to
    // anything unexpected.
    if (isVramDiscrepancyPolicy(res.app_settings?.workerVramDiscrepancyPolicy)) {
      const next = res.app_settings.workerVramDiscrepancyPolicy;
      if (next !== vramDiscrepancyPolicy) {
        vramDiscrepancyPolicy = next;
        // Self-explanatory on its own -- the raw "updated from heartbeat:
        // fail" line read like an error and sent people digging through
        // source to learn what it even controls.
        const policyMeaning: Record<typeof next, string> = {
          warn: "results with a hard VRAM fallback keep a warning attached",
          retry_once_then_fail: "hard VRAM fallback items are re-run once before failing",
          fail: "items with a hard VRAM fallback are marked failed with no results recorded",
        };
        log.info(
          `vram_discrepancy_policy updated from heartbeat: ${next} (${policyMeaning[next]})`
        );
      }
    }
    // Same propagation channel/shape as vramDiscrepancyPolicy just above --
    // an unrecognized/absent value keeps whatever cap is current, so an
    // older server or a bad row can never reset a running worker's ladder
    // budget to something unexpected.
    if (isValidProbeMaxLoads(res.app_settings?.probeMaxLoads)) {
      const next = res.app_settings.probeMaxLoads;
      if (next !== probeMaxLoads) {
        probeMaxLoads = next;
        log.info(`probe_max_loads updated from heartbeat: ${next} (at most ${next} real model loads per N2 probe run)`);
      }
    }
  } catch (err) {
    // Transient -- the server's lease is 6 heartbeats wide (LEASE_MS), so
    // one or two missed heartbeats in a row is recoverable without any
    // action here.
    log.debug(`heartbeat failed (non-fatal): ${err instanceof Error ? err.message : String(err)}`);
  } finally {
    // Fast lane while anything byte-progress-shaped is live: the concurrent
    // model downloads (activeDownloadReports) AND a serial install_build in
    // its downloading/extracting phases -- both feed client progress bars
    // that read stale samples as stalling/spiking at the idle 10s cadence.
    const fastLane =
      activeDownloadReports.size > 0 ||
      currentJobReport?.phase === "downloading" ||
      currentJobReport?.phase === "extracting";
    const delay = fastLane ? HEARTBEAT_INTERVAL_ACTIVE_DOWNLOAD_MS : HEARTBEAT_INTERVAL_MS;
    heartbeatTimer = setTimeout(heartbeatTick, delay).unref();
  }
}

function startHeartbeatLoop(): void {
  heartbeatTimer = setTimeout(heartbeatTick, HEARTBEAT_INTERVAL_MS).unref();
}

// Pulls the next heartbeat forward instead of leaving a freshly-started
// download waiting on whatever's left of the current (possibly ~10s, idle)
// interval -- called the moment runDownloadJob claims a job. Harmless no-op
// if called before startHeartbeatLoop has run once.
function kickHeartbeatSoon(): void {
  if (!heartbeatTimer) return;
  clearTimeout(heartbeatTimer);
  heartbeatTimer = setTimeout(heartbeatTick, HEARTBEAT_KICK_DELAY_MS).unref();
}

// Comfortably above the server's own ~25s long-poll window (LONG_POLL_MS,
// server/src/routes/queue.ts) so this never aborts a poll that was about to
// return 204 on its own.
const QUEUE_POLL_TIMEOUT_MS = 35_000;

function maxConcurrentDownloads(): number {
  const n = config.max_concurrent_downloads;
  return Number.isInteger(n) && (n as number) > 0 ? (n as number) : 2;
}

// One promise per in-flight download, keyed by job_id -- purely a pool-size
// gate for workerMain's loop below (Promise.race lets it wake up as soon as
// any one slot frees, rather than polling on a timer). Distinct from
// activeDownloadReports (progress) and activeDownloadControllers (abort) --
// this one only tracks "is a slot occupied."
const activeDownloadJobs = new Map<string, Promise<void>>();

// One download per target file at a time (audit 2026-11-15 F5): a second job
// for a file shares its .part and set-aside copy, so it waits for the first --
// a Resume queued while the paused job is still letting go of the file, or a
// duplicate from an older server that didn't join them. Keyed by the resolved
// path, case-folded where the file system is.
const downloadTargets = new KeyedLock();
function downloadTargetKey(hfFile: string): string {
  const path = resolveInsideRoot(config.model_dir, hfFile) ?? hfFile;
  return process.platform === "win32" || process.platform === "darwin" ? path.toLowerCase() : path;
}

// Executes one download_model job to completion and reports the outcome --
// the download equivalent of workerMain's serial try/executeJob/
// reportJobResult block below, but scoped to this one job's own state
// (activeDownloadReports/activeDownloadControllers) rather than the shared
// busy/currentJobReport globals, since several of these run concurrently.
async function runDownloadJob(job: { job_id: string; payload: DownloadModelJobPayload }): Promise<void> {
  const controller = new AbortController();
  activeDownloadControllers.set(job.job_id, controller);
  activeDownloadReports.set(job.job_id, { job_id: job.job_id, phase: "downloading" });
  kickHeartbeatSoon();
  log.info(`claimed job ${job.job_id} (download_model)`);
  try {
    let outcome: { ok: true } | { ok: false; error: string };
    try {
      await downloadTargets.run(
        downloadTargetKey(job.payload.hf_file),
        () => executeDownloadModelJob(job.job_id, job.payload, controller.signal),
        {
          signal: controller.signal,
          onWait: () => {
            log.info(`job ${job.job_id}: ${job.payload.hf_file} is already downloading in another job -- waiting for it`);
            updateDownloadReport(job.job_id, { detail: `waiting for another download of ${job.payload.hf_file}` });
          },
        }
      );
      log.info(`job ${job.job_id} (download_model) completed`);
      outcome = { ok: true };
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      log.error(`job ${job.job_id} (download_model) failed: ${message}`);
      outcome = { ok: false, error: message };
    }
    await reportJobOutcome(job.job_id, outcome);
  } finally {
    activeDownloadReports.delete(job.job_id);
    activeDownloadControllers.delete(job.job_id);
    discardRequestedJobIds.delete(job.job_id);
  }
}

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
    let wait = daemonWatched ? DAEMON_TICK_WATCHED_MS : daemon.holdsGpu() ? DAEMON_TICK_LOADED_MS : DAEMON_TICK_IDLE_MS;
    try {
      const status = await daemon.status(daemonWatched && !busy);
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

// The main loop: pull one job at a time, execute it to completion, report
// the outcome, repeat forever -- EXCEPT download_model jobs, which are
// dispatched into a bounded concurrent pool (activeDownloadJobs,
// maxConcurrentDownloads) instead of being awaited inline, so the loop can
// go straight back to polling rather than blocking for the whole transfer.
// Every other job type stays exactly as serial as before: the loop still
// only polls for a NEW job once nothing else is being awaited here, so e.g.
// a benchmark job claimed while downloads are already running won't itself
// start until any job ahead of it in this loop finishes -- only downloads
// get to run alongside one another. Only ever polls the queue while able to
// act on what it might get back (MULTIUSER_PLAN.md §1.3) -- heartbeating
// (busy or idle, and carrying every active download's own progress) is
// entirely the separate loop above.
async function workerMain(): Promise<void> {
  while (true) {
    try {
      if (activeDownloadJobs.size >= maxConcurrentDownloads()) {
        // Every download slot is full -- wait for one to free rather than
        // claim a job (of any type) we can't act on yet, which would
        // otherwise just sit 'claimed' un-executed until its lease expires.
        void daemon.restoreIfPending();
        await Promise.race(activeDownloadJobs.values());
        continue;
      }

      const state = await collectState();
      const job = await withAuth((token) => pollQueue(config.url, token, state, QUEUE_POLL_TIMEOUT_MS));
      if (!job) {
        // The queue ran dry. Restoring only now means a batch of tests does not
        // reload the served model between each one.
        void daemon.restoreIfPending();
        continue;
      }

      if (job.type === "download_model") {
        const p = runDownloadJob(job).finally(() => activeDownloadJobs.delete(job.job_id));
        activeDownloadJobs.set(job.job_id, p);
        continue; // not awaited -- poll again immediately, this one runs in the background
      }

      busy = true;
      currentJobReport = { job_id: job.job_id, phase: jobInitialPhase(job.type) };
      const control = new JobControl(job.job_id);
      currentJob = control;
      log.info(`claimed job ${job.job_id} (${job.type})`);
      // Same instant-visibility kick a download job gets: without it the
      // first progress beat (and the client's busy/progress banner) waits on
      // whatever's left of the current idle heartbeat interval.
      kickHeartbeatSoon();
      try {
        let outcome: { ok: true } | { ok: false; error: string };
        try {
          if (JOB_NEEDS_GPU_TO_ITSELF[job.type]) await daemon.suspendForJob(job.type);
          await executeJob(control, job);
          log.info(`job ${job.job_id} (${job.type}) completed`);
          outcome = { ok: true };
        } catch (err) {
          const message = err instanceof Error ? err.message : String(err);
          log.error(`job ${job.job_id} (${job.type}) failed: ${message}`);
          outcome = { ok: false, error: message };
        }
        await reportJobOutcome(job.job_id, outcome);
        if (exitAfterJob) await shutdown("shutdown_worker job");
      } finally {
        busy = false;
        currentJobReport = null;
        currentJob = null;
        // Same instant-visibility kick as claiming a job above -- several job
        // types (delete_model_file, refresh_models, delete_build,
        // activate_build) change state a heartbeat reports (model_files,
        // llama.cpp builds), and without this the server's cached view stays
        // stale for up to a full idle HEARTBEAT_INTERVAL_MS after the job is
        // actually done.
        kickHeartbeatSoon();
      }
    } catch (err) {
      log.error(`worker loop error: ${err instanceof Error ? err.message : String(err)}`);
      // With the server unreachable no job can be claimed, so nothing is ahead of a
      // model waiting to come back, and agents depend on this machine alone.
      void daemon.restoreIfPending();
      await sleep(10_000);
    }
  }
}

// Optional, off by default (config.debug_port unset) -- a purely local
// diagnostic endpoint, never used for dispatch (MULTIUSER_PLAN.md §1.11).
if (config.debug_port) {
  const debugServer = createServer((req, res) => {
    if (req.url === "/health") {
      res.setHeader("content-type", "application/json");
      res.end(
        JSON.stringify({
          ok: true,
          // No machine_id: it is the key a machine enrols with, and anything
          // that can reach this port could read it (security finding C1).
          busy,
          backend,
          active_build: activeBuild?.tag ?? null,
          active_job: currentJobReport,
        })
      );
      return;
    }
    res.statusCode = 404;
    res.end(JSON.stringify({ error: "not found" }));
  });
  debugServer.listen(config.debug_port, "127.0.0.1", () => {
    log.info(
      `[worker ${config.worker_name}] debug endpoint listening on 127.0.0.1:${config.debug_port} (local troubleshooting only)`
    );
  });
}

// Once at startup (covers a worker that's restarted often enough that a
// periodic timer alone might rarely fire) and then daily -- a long-lived
// pm2-managed process is the common case, but there's no need for this to
// run any more often than that for a "delete stuff older than N days" check.
const RAW_JSON_PRUNE_INTERVAL_MS = 24 * 60 * 60 * 1000;
pruneRawJson();
setInterval(pruneRawJson, RAW_JSON_PRUNE_INTERVAL_MS).unref();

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
await ensureAuthCredential();
await ensureMachineKeyRegistered();

// Now start the reconciliation with the auth token
void runStartupReconciliation(
  config.model_dir,
  localModelCache,
  config.url,
  () => authToken,
  config.raw_json_dir
).catch((err) => {
  log.error(`Startup reconciliation failed: ${err instanceof Error ? err.message : String(err)}`);
});

// On load: check what llama.cpp builds are already present on disk so the
// Workers page reflects reality from the very first heartbeat -- including
// builds dropped into the folder by hand (no manifest yet), which
// reconcileBuildsDir adopts by synthesizing one. listInstalledBuilds then
// re-scans on every heartbeat, but doing this once up front (with logs)
// makes the startup state explicit in the worker's own console too.
try {
  const imported = reconcileBuildsDir(buildsDir);
  const builds = listInstalledBuilds(buildsDir);
  if (builds.length === 0) {
    log.info(`llama.cpp builds dir ${buildsDir}: no builds installed yet`);
  } else {
    const activeTag = activeBuild?.tag;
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
startHeartbeatLoop();
void daemonTelemetryLoop();
void workerMain();

// Ctrl+C / SIGTERM: take the llama.cpp children down too rather than leaving
// them holding VRAM (audit 2026-10-11 N10). Bounded, so a stuck process
// listing can't keep the worker from exiting.
let shuttingDown = false;
async function shutdown(signal: string, exitCode = 0): Promise<void> {
  if (shuttingDown) return;
  shuttingDown = true;
  log.info(`received ${signal}, shutting down...`);
  currentJob?.kill();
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
