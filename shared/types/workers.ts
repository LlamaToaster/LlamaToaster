// A worker machine as the server sees it: what it reports, its heartbeat, and enrolment.

import type { Backend } from "./backends.js";
import type { InstalledBuild } from "./builds.js";
import type { HardwareInfo, WorkerVramInfo } from "./hardware.js";
import type { SensorMeasurementSource } from "./measurement.js";
import type { ModelDirFile } from "./models.js";
import type { AppSettings } from "./settings.js";

// Sentinel error message the server uses whenever it can't reach a worker at
// all (connection refused, DNS failure, timeout, ...) -- shared so the
// client can recognize it and render a clean "Inaccessible" state instead of
// displaying it as a generic error string.
export const WORKER_INACCESSIBLE_MESSAGE = "worker is inaccessible";

// "curve-v1" is the throughput-vs-context/concurrency measurement (curve_point
// and knee jobs). "probe-frontier-v1" is the context test's frontier MODE --
// a different feature that happens to draw a curve too, hence the longer name.
// "fill-curve-v1" is the Benchmark chain's sweep stage measuring prefill speed
// along one context's fill (see shared/fillCurve.ts) -- an older worker would
// run that stage's sweep as ordinary llama-bench items instead.
// "fit-map-v1" is the optimization flow's llama-fit-params job (fit map + KV
// support detection), "speed-run-v1" its baseline/confirm llama-server runs
// at the user's context, and "thread-sweep-v1" its -t/-tb sweep.
// Whether the active BUILD ships
// llama-fit-params is separate: InstalledBuild.fit_params_path.
export const WORKER_CAPABILITIES = [
  "benchmark",
  "probe-v1",
  "quality-v1",
  "curve-v1",
  "probe-frontier-v1",
  "fill-curve-v1",
  "fit-map-v1",
  "speed-run-v1",
  "thread-sweep-v1",
  // fit_check jobs, and fit maps on a model
  // that is not on the machine (sized from its header alone).
  "fit-check-v1",
  // "Will it fit?" on the Models page --
  // fit_check jobs with target_keys, answered through /api/worker/model-fit.
  "fit-check-v2",
  // The Serve page -- daemon_load/daemon_unload
  // jobs, the OpenAI-compatible gateway, POST /api/worker/daemon/telemetry.
  "daemon-v1",
  // Speed-run candidates may carry -b / -ub (the optimization flow's batch step).
  "speed-batch-v1",
] as const;
export type WorkerCapability = (typeof WORKER_CAPABILITIES)[number];

// --- Pull queue ---
//
// The worker pulls all work over one outbound connection and pushes all
// state back -- no server->worker HTTP. A machine is identified by a
// server-assigned `id` (see the `workers` table); Stage 3 layers real
// enrolment/ownership on top of the same row, so this type only carries what
// Stage 1 actually populates.

export interface Worker {
  id: string;
  // No machineId here on purpose: it is the lookup key a worker enrols
  // with, and every API response carrying it (GET /api/workers, the admin
  // listing) helped leak it. Server code that needs
  // it reads WorkerEnrolment.machineId instead.
  displayName: string;
  hostname: string | null;
  backend: Backend | null;
  platform: string | null;
  arch: string | null;
  hardware: HardwareInfo | null;
  // Version-skew gate -- what this worker binary supports
  // ("benchmark", "probe-v1", "quality-v1", "curve-v1"). Absent for workers
  // predating the column (reads as ["benchmark"] only).
  capabilities: string[];
  installedBuilds: InstalledBuild[];
  modelFiles: ModelDirFile[];
  // Last-reported free-VRAM reading (see WorkerVramInfo in hardware.ts) -- null until
  // the worker's first idle heartbeat, or if it's currently busy (not
  // recomputed while running a benchmark).
  vram: WorkerVramInfo | null;
  // M6 -- sensor availability declared up front.
  sensors?: { clock: boolean; temp: boolean; source: SensorMeasurementSource | null } | null;
  // N6 -- llama.cpp startup-banner ISA provenance.
  cpuIsa?: string | null;
  // WorkerStatePush.code_version from the latest heartbeat; null when unknown.
  codeVersion?: string | null;
  status: "offline" | "idle" | "busy"; // DERIVED, never stored -- see app/server/src/liveness.ts
  lastHeartbeatAt: number | null;
  activeJobId: string | null;
  // The two pieces of live detail a UI needs while activeJobId is set --
  // both derived from the SAME worker_jobs row (its run_id and progress_json,
  // extended on every heartbeat, see repo.ts's queueRepo.extendLeaseAndGetFlags)
  // so a card/dashboard needs no extra round trip to show "what" and "how
  // far along". Undefined whenever activeJobId is null. activeTestId is only
  // ever set for a 'benchmark' job -- an install/download job has no run to
  // point at, just activeJobProgress's phase/bytes.
  activeTestId?: string;
  activeJobProgress?: ActiveJobReport;
  // Concurrently-running download_model jobs (app/worker/src/process/downloads.ts's
  // download pool) -- separate from activeJobProgress above, which is
  // reserved for the ONE serial (benchmark/build) job slot. A worker can
  // have several of these at once (up to its configured
  // max_concurrent_downloads) while activeJobProgress is undefined (status
  // stays "idle" -- see WorkerStatePush.status's own doc comment).
  activeDownloads?: ActiveJobReport[];
  createdAt: number;
  updatedAt: number;
}

// What a worker reports of itself on every heartbeat/queue poll -- replaces
// the old live `GET /health` + `GET /llama-cpp` + `GET /hardware` fan-out
// with one self-reported snapshot. Validated and capped server-side (see
// app/server/src/validate-worker-state.ts) before being persisted or trusted.
export interface WorkerStatePush {
  machine_id: string;
  capabilities: string[];
  hostname: string;
  // The worker's own configured/detected backend (WorkerConfig.backend,
  // app/worker/src/index.ts -- explicit override or detectBackend's guess). Not
  // derivable server-side from `hardware` alone: a box with an NVIDIA GPU
  // could still be pinned to `cpu`, and this is what `workers.backend`
  // (schema.sql) actually stores.
  backend: Backend;
  hardware: HardwareInfo;
  installed_builds: InstalledBuild[];
  model_files: ModelDirFile[];
  status: "idle" | "busy";
  // M6 -- sensor availability per backend, reported up front so machine
  // cards can declare "clock · temp available" before any flag ever appears.
  // Absent for workers predating the field (reads as unavailable).
  sensors?: { clock: boolean; temp: boolean; source: SensorMeasurementSource | null } | null;
  // N6 -- llama.cpp startup-banner ISA provenance (the running build's own
  // dispatch), parsed once per binary identity. Absent for older workers.
  cpu_isa?: string | null;
  // The worker's code: `git describe` against worker-v* tags (see
  // app/worker/src/codeVersion.ts). null for an install without git; absent
  // for workers predating the field.
  code_version?: string | null;
  // See WorkerVramInfo's doc comment -- omitted (not just null) while busy,
  // since collectState() skips the read entirely rather than reporting a
  // stale/meaningless-while-busy figure.
  vram?: WorkerVramInfo | null;
}

// Reported alongside a heartbeat while a job is active -- the replacement
// for the deleted `/models/download/progress` polling route, and for the
// old worker-side `busy` health flag: this is what actually drives the run
// page's live phase/progress display now.
export interface ActiveJobReport {
  job_id: string;
  phase: "downloading" | "extracting" | "loading" | "benchmarking" | "finalizing";
  bytes?: number;
  total_bytes?: number;
  item_idx?: number;
  items_total?: number;
  detail?: string;
}

export interface HeartbeatResponse {
  worker_id: string;
  // discard_job_ids is a subset of cancel_job_ids (every discarded job is
  // also a cancelled one) -- Cancel Download vs Pause on the Models page:
  // both abort the same in-flight fetch, but only Cancel also tells the
  // worker to delete the .part file instead of keeping it for resume (see
  // app/worker/src/process/downloads.ts's discard handling).
  control: { cancel_job_ids: string[]; discard_job_ids: string[]; pause: boolean };
  lease_until: number;
  // Operator-controlled settings (see AppSettings) piggybacked on every
  // beat -- the worker's ~10s heartbeat cadence doubles as the settings
  // propagation channel, so a policy flip on the supervise dashboard takes
  // effect without touching the worker or restarting anything. Absent
  // (older server) just means "keep whatever you had".
  app_settings?: AppSettings;
}

// Multi-user Stage 3 -- RFC 8628-shaped
// device flow. Shared between app/server/src/routes/device.ts (producer) and
// app/worker/src/vps-client.ts (consumer) so both sides agree on the wire shape.
export interface DeviceStartResponse {
  device_code: string;
  user_code: string;
  verification_uri: string;
  interval: number;
  expires_in: number;
  // True when the request proved it holds the machine's key (a valid
  // signature over a POST /api/device/challenge nonce): the code is already
  // approved, so the worker can redeem it without showing it to anyone.
  approved?: boolean;
}

// POST /api/device/challenge -- a one-time nonce (60s) for the worker to
// sign with its machine key (shared/machineKey.ts's reenrolMessage).
export interface DeviceChallengeResponse {
  nonce: string;
  expires_in: number;
}

export interface DeviceTokenSuccess {
  session_token: string;
  refresh_token: string;
}

export interface DeviceTokenError {
  error: "authorization_pending" | "expired_token";
}

export interface RefreshResponse {
  session_token: string;
  refresh_token: string;
  expires_at: number;
}

// A candidate machine's `hostname` and/or hardware (CPU/GPU/RAM) look like
// another machine the same user already owns -- surfaced so the approval
// screen can offer merging into that existing worker instead of silently
// creating an indistinguishable duplicate. This is the common case after a
// user deletes a worker's install folder and re-runs setup: worker/
// config.json's machine_id (app/worker/src/process/config.ts) is generated once and lives
// ONLY in that folder, so wiping it makes the next enrolment look like a
// brand-new machine even though it's the same box -- see
// app/server/src/db/repo.ts's workerRepo.findPossibleDuplicate.
// hostnameMatch/hardwareMatch let the UI say *why* this candidate was
// flagged -- hostname alone is a weak signal (a generic default like
// "DESKTOP-XXXXXXX" collides across genuinely different machines), so a
// human deciding whether to merge benefits from knowing which signal(s) fired.
export interface PossibleDuplicateWorker {
  id: string;
  displayName: string;
  lastHeartbeatAt: number | null;
  hostnameMatch: boolean;
  hardwareMatch: boolean;
}

// GET /api/device/status?user_code=... -- the browser's own poll while the
// "Add machine"/"/device" screen waits for a
// human to look at and approve a code. `machine` is present only in the
// "pending" state -- there's nothing left to show once approved, and nothing
// resolved yet for a code that was never issued or already expired.
export type DeviceStatusResponse =
  | { state: "not_found" }
  | { state: "approved" }
  | {
      state: "pending";
      machine: { hostname: string | null; platform: string | null; arch: string | null; gpu: string | null };
      possibleDuplicate: PossibleDuplicateWorker | null;
      // Set when this code is a reconnect of a machine the caller already
      // owns (it lost or had its credentials revoked), not a new machine.
      reconnectOf?: { id: string; displayName: string } | null;
    };

// POST /api/device/approve -- normally approves outright. If the candidate
// machine looks like another machine this user already owns (see
// PossibleDuplicateWorker above) and the request passed neither
// confirm_duplicate nor merge_into, approval is held pending an explicit
// choice from the human: "add it anyway" (confirm_duplicate) or "merge it
// into <duplicateOf>" (merge_into: duplicateOf.id) instead of silently
// creating a duplicate. `merged` is only ever true on the merge path -- see
// app/server/src/db/repo.ts's workerRepo.mergeEnrolment.
export type DeviceApproveResponse =
  | { ok: true; machine: { hostname: string | null }; merged?: true }
  | { ok: false; needsConfirmation: true; duplicateOf: PossibleDuplicateWorker };
