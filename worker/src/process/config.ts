// The worker's config.json: what may be in it, and reading and writing it.

import { randomUUID } from "node:crypto";
import { chmodSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import type { Backend } from "../../../shared/types.js";
import { log } from "../log.js";
import { generateMachineKey } from "../machine-key.js";

export interface WorkerConfig {
  worker_name: string;
  // Optional on purpose -- omit it and the worker auto-detects a sensible
  // value from live hardware at startup (see index.ts's detectBackend call).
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
  // ensureAuthCredential in auth.ts and server/src/worker-auth.ts's dual-mode
  // authenticateWorker, MULTIUSER_PLAN.md §1.15/§3.5).
  worker_shared_token?: string;
  // Stage 3: this worker's own per-worker session, normally obtained once via
  // device-code enrolment (see ensureAuthCredential) and persisted back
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
  // deriveServerPath in activeBuild.ts); a build installed via the Workers page already
  // gets its server_path recorded in that registry directly.
  llama_server_path?: string;
  // Fixed local port the worker binds llama-server to for MTP benchmarking.
  // Only one job ever runs at a time per worker (the pull loop is strictly
  // serial), so a fixed port is simpler than allocating one dynamically and
  // has no collision risk in practice.
  mtp_server_port?: number;
  // How long to keep raw stdout/stderr dumps (see vps-client.ts's writeRawJson) before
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
  // this value (see the download pool). Defaults to 2 if unset;
  // a local, per-machine resource tuning knob, same posture as backend/
  // llama_bench_path above -- no server-side UI to set it, edit config.json.
  max_concurrent_downloads?: number;
}

export type PersistConfig = (patch: Partial<WorkerConfig>) => void;

/** Reads the config, and gives this machine an id and a key if it has none yet. */
export function openConfig(configPath: string): { config: WorkerConfig; persistConfig: PersistConfig } {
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
  // see ensureAuthCredential, called once hardware detection has run
  // (device enrolment needs platform/arch): neither being set is the normal
  // state for a fresh install and triggers enrolment rather than failing.

  return { config, persistConfig };
}
