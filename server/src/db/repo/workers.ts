// Worker machines: state, enrolment, re-enrolment and merging.

import { v4 as uuid } from "uuid";
import { getDb } from "../migrate.js";
import { deriveWorkerStatus } from "../../liveness.js";
import { hashToken } from "../../session.js";
import type {
  ActiveJobReport,
  HardwareInfo,
  PossibleDuplicateWorker,
  Worker,
  WorkerStatePush,
} from "../../../../shared/types.js";
import type { TensorLayerBreakdown } from "../../../../shared/vramEstimate.js";
import { safeParseJson } from "./json.js";

interface WorkerRow {
  id: string;
  machine_id: string;
  display_name: string;
  backend: string | null;
  platform: string | null;
  arch: string | null;
  hostname: string | null;
  hardware_json: string | null;
  installed_builds_json: string | null;
  model_files_json: string | null;
  // See WorkerVramInfo's doc comment (shared/types.ts) -- last-reported
  // free-VRAM reading, updated on every idle heartbeat. Null until the
  // worker's first idle heartbeat.
  vram_json: string | null;
  // Retired "Measure memory speed" result (feature removed 2026-11-11). The
  // column stays so existing databases need no destructive migration; it is
  // no longer read or written.
  mem_speed_json: string | null;
  last_heartbeat_at: number | null;
  active_job_id: string | null;
  capabilities_json: string | null;
  sensors_json: string | null;
  cpu_isa: string | null;
  pause_requested: number;
  created_at: number;
  updated_at: number;
  // Only present when the query joins worker_jobs on active_job_id (see
  // WORKER_SELECT_SQL below) -- null whenever active_job_id is null, or the
  // active job is a type with no run_id (install_build/download_model/delete_*).
  active_job_run_id?: string | null;
  active_job_progress_json?: string | null;
  // Multi-user Stage 3 (MULTIUSER_PLAN.md §3.3) -- device-flow enrolment.
  // Present on every row (SELECT workers.* below) but deliberately NEVER
  // copied into the public Worker shape by mapWorker: enrolment_code_hash is
  // a lookup secret like a session token hash, and user_code/expiry/approval
  // timing have no reason to leak through the general GET /api/workers
  // listing an already-approved worker's owner sees.
  user_id: string | null;
  enrolment_code_hash: string | null;
  user_code: string | null;
  enrolment_expires_at: number | null;
  approved_at: number | null;
  public_key: string | null;
  key_registered_at: number | null;
}

// Server-internal shape for the device-flow routes (routes/device.ts) --
// deliberately narrower than the public Worker type, which never exposes
// enrolment_code_hash/user_code/user_id/approved_at at all (see WorkerRow's
// own doc comment above).
export interface WorkerEnrolment {
  id: string;
  userId: string | null;
  displayName: string;
  hostname: string | null;
  platform: string | null;
  arch: string | null;
  gpuModel: string | null; // first reported GPU, for the §3.1 confirm card
  enrolmentExpiresAt: number | null;
  approvedAt: number | null;
  machineId: string;
  // Ed25519 PEM (shared/machineKey.ts) -- null until the machine has one.
  publicKey: string | null;
}

// A re-enrolment attempt for an already-owned machine (worker_reenrolments,
// schema.sql) -- see workerRepo.createReenrolment.
export interface WorkerReenrolment {
  id: string;
  workerId: string;
  publicKey: string | null;
  hostname: string | null;
  platform: string | null;
  arch: string | null;
  hardwareJson: string | null;
  userCode: string;
  expiresAt: number;
  approvedBy: string | null;
  approvedAt: number | null;
  signed: boolean;
}

interface WorkerReenrolmentRow {
  id: string;
  worker_id: string;
  public_key: string | null;
  hostname: string | null;
  platform: string | null;
  arch: string | null;
  hardware_json: string | null;
  enrolment_code_hash: string;
  user_code: string;
  expires_at: number;
  approved_by: string | null;
  approved_at: number | null;
  signed: number;
  created_at: number;
}

function mapWorkerReenrolment(row: WorkerReenrolmentRow): WorkerReenrolment {
  return {
    id: row.id,
    workerId: row.worker_id,
    publicKey: row.public_key,
    hostname: row.hostname,
    platform: row.platform,
    arch: row.arch,
    hardwareJson: row.hardware_json,
    userCode: row.user_code,
    expiresAt: row.expires_at,
    approvedBy: row.approved_by,
    approvedAt: row.approved_at,
    signed: row.signed === 1,
  };
}

// How many unapproved re-enrolment attempts one machine may have queued.
// Anyone who knows a machine_id can add one, so this bounds the table; the
// oldest is dropped first, so the owner's own attempt (the newest) survives.
export const MAX_PENDING_REENROLMENTS = 5;

// The richer shape actually stored in workers.model_files_json (see
// WorkerStatePush.model_files) -- ModelDirFile plus the optional GGUF
// metadata a worker may have read off the file header. Local to this file;
// the public Worker.modelFiles type stays the narrower ModelDirFile[].
interface ModelDirFileMeta {
  path: string;
  size_bytes: number;
  n_layer?: number | null;
  mtp_layers?: number | null;
  // Present in stored model_files_json now that the heartbeat validator
  // persists it -- see validate-worker-state.ts's parseModelFiles.
  state?: string;
  // Real per-tensor weight-byte breakdown -- see ModelMetadata.tensor_layer_bytes
  // (shared/types.ts). Read by findModelFileMeta below for the same
  // "backfill a hand-dropped file's missing catalog metadata" story as
  // n_layer/mtp_layers.
  tensor_layer_bytes?: TensorLayerBreakdown | null;
}

// Used by workerRepo.findPossibleDuplicate below to corroborate (or, in the
// future, stand in for) a hostname match with an actual hardware fingerprint
// -- hostname alone is a weak signal (a generic default like
// "DESKTOP-XXXXXXX" collides across genuinely different machines). Compares
// only the fields that are stable across reboots/reinstalls of the SAME
// physical box: CPU brand+cores, the set of GPU models (not vram/driver
// fields, which can read back slightly differently run to run), platform+
// arch, and total RAM within a small tolerance (firmware/OS-reserved amounts
// can differ by a sliver from boot to boot). Deliberately conservative: two
// genuinely different but identically-specced headless/no-GPU machines (e.g.
// two identical cloud VMs) could false-positive here -- acceptable since this
// only ever feeds a human-confirmed suggestion, never an automatic merge.
const RAM_TOLERANCE_FRACTION = 0.03;

function hardwareLooksTheSame(
  a: HardwareInfo | null,
  b: HardwareInfo | null,
  platform: string | null,
  arch: string | null
): boolean {
  if (!a || !b) return false;
  if (a.platform !== platform || a.arch !== arch || b.platform !== platform || b.arch !== arch) return false;
  if (a.cpu.brand.trim().toLowerCase() !== b.cpu.brand.trim().toLowerCase()) return false;
  if (a.cpu.cores !== b.cpu.cores) return false;
  const gpuSet = (h: HardwareInfo) => new Set(h.gpu.map((g) => g.model.trim().toLowerCase()));
  const ga = gpuSet(a);
  const gb = gpuSet(b);
  if (ga.size !== gb.size || [...ga].some((m) => !gb.has(m))) return false;
  if (a.mem_total_bytes != null && b.mem_total_bytes != null) {
    const diff = Math.abs(a.mem_total_bytes - b.mem_total_bytes);
    if (diff > a.mem_total_bytes * RAM_TOLERANCE_FRACTION) return false;
  }
  return true;
}

// Unlike the single active_job_id FK on `workers` (JOINed in via
// WORKER_SELECT_SQL above), several download_model jobs can be genuinely
// 'claimed' for the same worker at once (worker/src/process/downloads.ts's
// download pool), so this is a second, one-to-many query rather than
// another JOIN column. Small worker/job counts in practice make the N+1
// query pattern (once per mapWorker call) a non-issue here.
function getActiveDownloadReports(workerId: string): ActiveJobReport[] {
  const rows = getDb()
    .prepare(
      `SELECT progress_json FROM worker_jobs
       WHERE worker_id = ? AND status = 'claimed' AND job_type = 'download_model'
       ORDER BY created_at ASC`
    )
    .all(workerId) as { progress_json: string | null }[];
  return rows
    .map((r) => (r.progress_json ? safeParseJson<ActiveJobReport | null>(r.progress_json, null) : null))
    .filter((r): r is ActiveJobReport => r !== null);
}

function mapWorker(row: WorkerRow): Worker {
  const activeDownloads = getActiveDownloadReports(row.id);
  return {
    id: row.id,
    displayName: row.display_name,
    hostname: row.hostname,
    backend: row.backend,
    platform: row.platform,
    arch: row.arch,
    hardware: safeParseJson(row.hardware_json, null),
    installedBuilds: safeParseJson(row.installed_builds_json, []),
    modelFiles: safeParseJson(row.model_files_json, []),
    capabilities: safeParseJson<string[]>(row.capabilities_json, ["benchmark"]),
    sensors: safeParseJson<Worker["sensors"]>(row.sensors_json, null),
    cpuIsa: row.cpu_isa,
    vram: safeParseJson(row.vram_json, null),
    status: deriveWorkerStatus(row),
    lastHeartbeatAt: row.last_heartbeat_at,
    activeJobId: row.active_job_id,
    activeTestId: row.active_job_run_id ?? undefined,
    activeJobProgress: row.active_job_progress_json
      ? safeParseJson<ActiveJobReport | null>(row.active_job_progress_json, null) ?? undefined
      : undefined,
    activeDownloads: activeDownloads.length > 0 ? activeDownloads : undefined,
    createdAt: row.created_at,
    updatedAt: row.updated_at,
  };
}

function mapWorkerEnrolment(row: WorkerRow): WorkerEnrolment {
  const hardware = safeParseJson<{ gpu?: { model?: string }[] } | null>(row.hardware_json, null);
  return {
    id: row.id,
    userId: row.user_id,
    displayName: row.display_name,
    hostname: row.hostname,
    platform: row.platform,
    arch: row.arch,
    gpuModel: hardware?.gpu?.[0]?.model ?? null,
    enrolmentExpiresAt: row.enrolment_expires_at,
    approvedAt: row.approved_at,
    machineId: row.machine_id,
    publicKey: row.public_key,
  };
}

// LEFT JOIN so a worker with no active job (the common case) still returns
// its row -- active_job_run_id/active_job_progress_json are simply null
// then. Only a 'benchmark' job carries a run_id (MULTIUSER_PLAN.md §1.12's
// enqueueJob call), so install_build/download_model/etc leave
// active_job_run_id null even while genuinely active -- the client shows
// activeJobProgress's phase/bytes for those instead of a run link.
const WORKER_SELECT_SQL = `
  SELECT workers.*, wj.run_id AS active_job_run_id, wj.progress_json AS active_job_progress_json
  FROM workers
  LEFT JOIN worker_jobs wj ON wj.id = workers.active_job_id
`;

// --- Multi-user Stage 1: workers (MULTIUSER_PLAN.md §1.2/§1.5/§1.6) ---
export const workerRepo = {
  getWorker(id: string): Worker | undefined {
    const row = getDb().prepare(`${WORKER_SELECT_SQL} WHERE workers.id = ?`).get(id) as WorkerRow | undefined;
    return row ? mapWorker(row) : undefined;
  },

  // A worker's own persisted config.json (worker/src/process/config.ts) -- not
  // anything Tailscale/network-derived, unlike the old config.ts. Used by
  // routes/queue.ts to resolve a re-enrolling or re-connecting worker's
  // existing row without creating a duplicate.
  getByMachineId(machineId: string): Worker | undefined {
    const row = getDb().prepare(`${WORKER_SELECT_SQL} WHERE workers.machine_id = ?`).get(machineId) as
      | WorkerRow
      | undefined;
    return row ? mapWorker(row) : undefined;
  },

  listWorkers(): Worker[] {
    const rows = getDb().prepare(`${WORKER_SELECT_SQL} ORDER BY workers.created_at ASC`).all() as WorkerRow[];
    return rows.map(mapWorker);
  },

  // Permanently forgets a machine (routes/workers.ts's DELETE
  // /api/workers/:id -- the ownership + not-busy checks live there, this
  // is just the row removal). Deliberately NOT the same posture as
  // pruneExpiredEnrolments' "never delete a row with history" -- this IS
  // the user asking to delete it. Safe regardless: runs.worker_id is
  // `ON DELETE SET NULL` and runs.worker_name is a point-in-time snapshot
  // (COLUMN_MIGRATIONS in migrate.ts), so every past run stays fully
  // readable, just no longer linked to a live worker row. worker_jobs rows
  // (`ON DELETE CASCADE`) go with it -- correct, since the caller already
  // refused to delete a busy machine, so there's nothing queued/in-flight
  // to lose. If this machine reconnects later, its machine_id is gone from
  // this table too, so the server treats it as a brand-new enrolment.
  deleteWorker(id: string): void {
    getDb().prepare(`DELETE FROM workers WHERE id = ?`).run(id);
  },

  // Cosmetic, user-controlled rename -- the DB column's own comment
  // ("user-editable; defaults to the reported hostname") anticipated this,
  // and reissueEnrolment above already takes care not to clobber it across
  // a re-enrolment; this was simply the write path that never got built.
  // Ownership is checked by the route (assertOwnsWorker), same as every
  // other per-worker action -- this just does the update.
  renameWorker(id: string, displayName: string): Worker | undefined {
    getDb().prepare(`UPDATE workers SET display_name = ?, updated_at = ? WHERE id = ?`).run(displayName, Date.now(), id);
    return this.getWorker(id);
  },

  // Multi-user Stage 4 (MULTIUSER_PLAN.md §4.6) -- the caller's own
  // machines only, for the AI context snapshot (routes/ai.ts's
  // hardwareSummary). A separate function rather than listWorkers(userId?)
  // so the common global-listing call site (the Workers page's own
  // GET /api/workers, still unscoped -- a user manages only their own
  // machines in practice via ownership checks elsewhere, but nothing here
  // needs a second, filtered listing of everyone else's) isn't forced to
  // pass an always-undefined argument.
  listWorkersForUser(userId: string): Worker[] {
    const rows = getDb()
      .prepare(`${WORKER_SELECT_SQL} WHERE workers.user_id = ? ORDER BY workers.created_at ASC`)
      .all(userId) as WorkerRow[];
    return rows.map(mapWorker);
  },

  // Searches every worker's cached model_files_json (from its last
  // heartbeat, see WorkerStatePush.model_files) for a matching filename --
  // replaces the old live "ask every worker" fan-out (server/src/routes/
  // models.ts's findGgufInfoFromWorkers) now that there's no outbound HTTP
  // to workers at all. The stored JSON is the richer WorkerStatePush shape
  // (path + size_bytes + n_layer/mtp_layers), even though the public
  // Worker.modelFiles type only promises plain ModelDirFile -- this is the
  // one place that reads the extra fields back out, so the cast stays
  // contained here rather than leaking into route code.
  // Multi-user Stage 4 (MULTIUSER_PLAN.md §4.5): scoped to the caller's own
  // machines once authenticated -- every machine in single-tenant mode
  // (userId undefined), unchanged from before this scoping existed.
  findModelFileMeta(
    userId: string | undefined,
    filename: string
  ):
    | { n_layer: number | null; mtp_layers: number | null; tensor_layer_bytes: TensorLayerBreakdown | null }
    | undefined {
    const rows = getDb()
      .prepare(`SELECT model_files_json FROM workers WHERE (? IS NULL OR user_id = ?)`)
      .all(userId ?? null, userId ?? null) as { model_files_json: string | null }[];
    for (const row of rows) {
      if (!row.model_files_json) continue;
      const files = safeParseJson<(ModelDirFileMeta)[]>(row.model_files_json, []);
      // state "missing" entries are kept by the worker's cache for
      // re-download bookkeeping after the file was deleted -- their stale
      // n_layer/mtp_layers must not satisfy a lookup for a live file.
      const match = files.find((f) => f.path === filename && f.state !== "missing");
      if (
        match &&
        (typeof match.n_layer === "number" || typeof match.mtp_layers === "number" || match.tensor_layer_bytes)
      ) {
        return {
          n_layer: match.n_layer ?? null,
          mtp_layers: match.mtp_layers ?? null,
          tensor_layer_bytes: match.tensor_layer_bytes ?? null,
        };
      }
    }
    return undefined;
  },

  // Self-announce: a worker identifies itself purely by the machine_id it
  // persists locally -- the FIRST heartbeat/queue-poll from a machine_id
  // the server has never seen creates its `workers` row (MULTIUSER_PLAN.md
  // §1.2). Stage 3 replaces this shared-secret-plus-self-announce identity
  // with real enrolment; this function's `getByMachineId` reuse is exactly
  // what lets that later transition happen with no migration of existing
  // rows (§3.4).
  getOrCreateByMachineId(machineId: string, hostname: string): Worker {
    const existing = this.getByMachineId(machineId);
    if (existing) return existing;
    const now = Date.now();
    const id = uuid();
    getDb()
      .prepare(
        `INSERT INTO workers (id, machine_id, display_name, created_at, updated_at)
         VALUES (?, ?, ?, ?, ?)`
      )
      .run(id, machineId, hostname, now, now);
    return this.getWorker(id)!;
  },

  // Called on every heartbeat/queue poll (MULTIUSER_PLAN.md §1.5).
  // activeJobId is null while idle -- the caller (routes/queue.ts) derives
  // it from the ActiveJobReport it received, if any, not from anything
  // stored here previously.
  recordHeartbeat(workerId: string, state: WorkerStatePush, activeJobId: string | null): void {
    getDb()
      .prepare(
        `UPDATE workers SET
           backend = ?, platform = ?, arch = ?, hostname = ?,
           hardware_json = ?, installed_builds_json = ?, model_files_json = ?,
           vram_json = COALESCE(?, vram_json),
           capabilities_json = ?, sensors_json = COALESCE(?, sensors_json), cpu_isa = COALESCE(?, cpu_isa),
           last_heartbeat_at = ?, active_job_id = ?, updated_at = ?
         WHERE id = ?`
      )
      .run(
        state.backend,
        state.hardware.platform,
        state.hardware.arch,
        state.hostname,
        JSON.stringify(state.hardware),
        JSON.stringify(state.installed_builds),
        JSON.stringify(state.model_files),
        state.vram !== undefined ? JSON.stringify(state.vram) : null,
        JSON.stringify(state.capabilities ?? []),
        state.sensors !== undefined ? JSON.stringify(state.sensors) : null,
        state.cpu_isa ?? null,
        Date.now(),
        activeJobId,
        Date.now(),
        workerId
      );
  },

  // MULTIUSER_PLAN.md §1.14: POST /api/runs/:id/pause|resume flips this
  // per-WORKER (not per-job) flag; the heartbeat handler reads it on every
  // poll to build HeartbeatResponse.control.pause. Persists until an
  // explicit resume -- unlike a job's one-shot cancel_requested, pause is
  // a standing state, matching the worker's own existing
  // pause/resume semantics (worker/src/jobControl.ts).
  setPauseRequested(workerId: string, paused: boolean): void {
    const database = getDb();
    const now = Date.now();
    database
      .prepare(
        `UPDATE workers SET pause_requested = ?,
           pause_requested_at = CASE WHEN ? = 0 THEN NULL WHEN pause_requested = 1 THEN pause_requested_at ELSE ? END
         WHERE id = ?`
      )
      .run(paused ? 1 : 0, paused ? 1 : 0, now, workerId);
    // Time spent paused isn't a stall: the stall clock restarts on resume.
    if (!paused) {
      database.prepare(`UPDATE worker_jobs SET progress_at = ? WHERE worker_id = ? AND status = 'claimed'`).run(now, workerId);
    }
  },

  // When the machine's current pause started, if it is paused.
  getPausedSince(workerId: string): number | null {
    const row = getDb().prepare(`SELECT pause_requested, pause_requested_at FROM workers WHERE id = ?`).get(workerId) as
      | { pause_requested: number; pause_requested_at: number | null }
      | undefined;
    return row?.pause_requested === 1 ? row.pause_requested_at : null;
  },

  getPauseRequested(workerId: string): boolean {
    const row = getDb().prepare(`SELECT pause_requested FROM workers WHERE id = ?`).get(workerId) as
      | { pause_requested: number }
      | undefined;
    return row?.pause_requested === 1;
  },

  // --- Multi-user Stage 3: device-flow enrolment (MULTIUSER_PLAN.md §3.3/§3.4) ---

  getEnrolmentById(id: string): WorkerEnrolment | undefined {
    const row = getDb().prepare(`SELECT * FROM workers WHERE id = ?`).get(id) as WorkerRow | undefined;
    return row ? mapWorkerEnrolment(row) : undefined;
  },

  // The human-facing lookup -- used by both GET /api/device/status (any
  // state) and POST /api/device/approve (must still be pending). Not
  // scoped by state itself; callers check approvedAt/enrolmentExpiresAt.
  getByUserCode(userCode: string): WorkerEnrolment | undefined {
    const row = getDb().prepare(`SELECT * FROM workers WHERE user_code = ?`).get(userCode) as WorkerRow | undefined;
    return row ? mapWorkerEnrolment(row) : undefined;
  },

  // The worker-held lookup -- POST /api/device/token polls by this, never
  // by user_code (that's the human's code, not the machine's).
  getByEnrolmentCodeHash(hash: string): WorkerEnrolment | undefined {
    const row = getDb().prepare(`SELECT * FROM workers WHERE enrolment_code_hash = ?`).get(hash) as
      | WorkerRow
      | undefined;
    return row ? mapWorkerEnrolment(row) : undefined;
  },

  // First enrolment of a brand-new machine (§3.1 step 2) -- display_name
  // defaults to the reported hostname (§3.3's own naming rule: no
  // generated names, no identity-derived names). user_id/approved_at stay
  // NULL until a human approves it (§3.4).
  createPending(opts: {
    machineId: string;
    hostname: string;
    platform: string;
    arch: string;
    deviceCode: string;
    userCode: string;
    expiresAt: number;
    // Not yet known from a heartbeat (there's been none) -- carried
    // straight from the worker's own POST /api/device/start body instead,
    // so findPossibleDuplicate below has something to compare against
    // before this machine is even approved. Optional purely for a
    // not-yet-updated worker binary; a normal fresh install always sends it.
    hardware?: HardwareInfo;
    // The install's Ed25519 public key -- becomes the machine's key when a
    // human approves this row. Absent from a pre-key worker binary.
    publicKey?: string;
  }): WorkerEnrolment {
    const now = Date.now();
    const id = uuid();
    getDb()
      .prepare(
        `INSERT INTO workers
           (id, machine_id, display_name, hostname, platform, arch, hardware_json,
            enrolment_code_hash, user_code, enrolment_expires_at, public_key, created_at, updated_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
      )
      .run(
        id,
        opts.machineId,
        opts.hostname,
        opts.hostname,
        opts.platform,
        opts.arch,
        opts.hardware ? JSON.stringify(opts.hardware) : null,
        hashToken(opts.deviceCode),
        opts.userCode,
        opts.expiresAt,
        opts.publicKey ?? null,
        now,
        now
      );
    return this.getEnrolmentById(id)!;
  },

  // Re-enrolment of a known machine that NOBODY OWNS yet -- a pending
  // first enrolment retrying after an abandoned attempt, or a Stage 1
  // shared-token machine moving to device enrolment. It still needs a
  // human's approval afterwards. An OWNED machine never comes through
  // here: before security finding C1, reusing its row kept approved_at and
  // let anyone who knew the machine_id mint a session for the owner.
  // Owned machines go through createReenrolment below instead, which
  // leaves the live row alone; the WHERE clause enforces that even if a
  // caller gets it wrong. Deliberately does NOT touch display_name.
  reissueEnrolment(
    workerId: string,
    opts: {
      hostname: string;
      platform: string;
      arch: string;
      deviceCode: string;
      userCode: string;
      expiresAt: number;
      hardware?: HardwareInfo;
      publicKey?: string;
    }
  ): WorkerEnrolment {
    // public_key is replaced, not COALESCEd: it belongs to whichever
    // install holds the code a human is about to approve, and code + key
    // are always written together.
    getDb()
      .prepare(
        `UPDATE workers SET
           hostname = ?, platform = ?, arch = ?, hardware_json = COALESCE(?, hardware_json),
           enrolment_code_hash = ?, user_code = ?, enrolment_expires_at = ?, public_key = ?, updated_at = ?
         WHERE id = ? AND user_id IS NULL`
      )
      .run(
        opts.hostname,
        opts.platform,
        opts.arch,
        opts.hardware ? JSON.stringify(opts.hardware) : null,
        hashToken(opts.deviceCode),
        opts.userCode,
        opts.expiresAt,
        opts.publicKey ?? null,
        Date.now(),
        workerId
      );
    return this.getEnrolmentById(workerId)!;
  },

  // Bug fix: worker/config.json's machine_id (worker/src/process/config.ts) is
  // generated once with randomUUID() and lives ONLY in that file -- there's
  // no other on-disk or OS-level trace of it. So a user who deletes a
  // worker's install folder and re-runs setup gets a fresh machine_id;
  // getByMachineId above always misses, and createPending would otherwise
  // silently insert a second, indistinguishable `workers` row (same
  // hostname/platform/arch/owner) with no history and no link to the old
  // one. Matches on EITHER self-reported hostname OR a hardware fingerprint
  // (hardwareLooksTheSame above) against the user's OWN already-approved
  // machines (never another user's, and never a still-pending one) --
  // hostname alone is a weak signal (a generic default like
  // "DESKTOP-XXXXXXX" collides across genuinely different machines), so
  // hardware corroborates or, when the hostname was actually changed,
  // stands in for it. Takes the CANDIDATE's own worker id (rather than a
  // bare hostname) so it can pull hostname/platform/arch/hardware_json for
  // that row itself -- both call sites (GET /api/device/status, POST
  // /api/device/approve) already have this id at hand. A soft signal, not
  // a uniqueness constraint: used to ask before creating a duplicate (or to
  // offer merging into the match, see mergeEnrolment below), never to block
  // outright.
  findPossibleDuplicate(userId: string, candidateWorkerId: string): PossibleDuplicateWorker | undefined {
    const candidate = getDb()
      .prepare(`SELECT hostname, platform, arch, hardware_json FROM workers WHERE id = ?`)
      .get(candidateWorkerId) as
      | { hostname: string | null; platform: string | null; arch: string | null; hardware_json: string | null }
      | undefined;
    if (!candidate) return undefined;
    const candidateHardware = safeParseJson<HardwareInfo | null>(candidate.hardware_json, null);
    const rows = getDb()
      .prepare(
        `SELECT id, display_name, last_heartbeat_at, hostname, hardware_json FROM workers
         WHERE user_id = ? AND approved_at IS NOT NULL AND id != ?
         ORDER BY last_heartbeat_at DESC`
      )
      .all(userId, candidateWorkerId) as {
      id: string;
      display_name: string;
      last_heartbeat_at: number | null;
      hostname: string | null;
      hardware_json: string | null;
    }[];
    for (const row of rows) {
      const hostnameMatch = candidate.hostname != null && row.hostname === candidate.hostname;
      const hardwareMatch = hardwareLooksTheSame(
        candidateHardware,
        safeParseJson<HardwareInfo | null>(row.hardware_json, null),
        candidate.platform,
        candidate.arch
      );
      if (hostnameMatch || hardwareMatch) {
        return { id: row.id, displayName: row.display_name, lastHeartbeatAt: row.last_heartbeat_at, hostnameMatch, hardwareMatch };
      }
    }
    return undefined;
  },

  // Re-points an EXISTING approved worker row onto a freshly-enrolling
  // machine's identity, instead of approving the pending row as a second,
  // disconnected one -- the actual fix for findPossibleDuplicate's warning
  // above, called once a human confirms "yes, this is the same machine"
  // (routes/device.ts's POST /api/device/approve, `merge_into`).
  // Deliberately preserves the target's id/display_name/user_id/
  // approved_at/created_at (that continuity -- same worker id, same
  // history, same human-assigned name -- is the whole point) and instead
  // transplants the PENDING row's machine_id/hostname/platform/arch/
  // hardware_json plus its enrolment_code_hash/user_code/
  // enrolment_expires_at, so the connecting worker's next POST
  // /api/device/token poll (which looks itself up by that hash) finds the
  // target row -- already approved, so it succeeds immediately. The pending
  // row is deleted FIRST, in the same transaction: machine_id is UNIQUE NOT
  // NULL, so its value has to be freed before the target row can take it.
  mergeEnrolment(pendingWorkerId: string, targetWorkerId: string): Worker {
    const database = getDb();
    const tx = database.transaction(() => {
      const pending = database
        .prepare(
          `SELECT machine_id, hostname, platform, arch, hardware_json,
                  enrolment_code_hash, user_code, enrolment_expires_at, public_key
           FROM workers WHERE id = ?`
        )
        .get(pendingWorkerId) as {
        machine_id: string;
        hostname: string | null;
        platform: string | null;
        arch: string | null;
        hardware_json: string | null;
        enrolment_code_hash: string | null;
        user_code: string | null;
        enrolment_expires_at: number | null;
        public_key: string | null;
      };
      database.prepare(`DELETE FROM workers WHERE id = ?`).run(pendingWorkerId);
      // The target's old key belonged to the install being merged away
      // from; it's replaced by the connecting install's key (or cleared if
      // that install has none), and re-enrolment attempts queued against
      // the old identity are dropped.
      database.prepare(`DELETE FROM worker_reenrolments WHERE worker_id = ?`).run(targetWorkerId);
      database
        .prepare(
          `UPDATE workers SET
             machine_id = ?, hostname = ?, platform = ?, arch = ?, hardware_json = ?,
             enrolment_code_hash = ?, user_code = ?, enrolment_expires_at = ?,
             public_key = ?, key_registered_at = ?, updated_at = ?
           WHERE id = ?`
        )
        .run(
          pending.machine_id,
          pending.hostname,
          pending.platform,
          pending.arch,
          pending.hardware_json,
          pending.enrolment_code_hash,
          pending.user_code,
          pending.enrolment_expires_at,
          pending.public_key,
          pending.public_key ? Date.now() : null,
          Date.now(),
          targetWorkerId
        );
    });
    tx();
    return this.getWorker(targetWorkerId)!;
  },

  // The ONLY place workers.user_id is ever set (§3.1 step 5) -- the
  // approval click IS the identity binding, not a rubber stamp on a
  // decision made earlier (§3.1's own point). Deliberately leaves
  // enrolment_code_hash/user_code in place -- the worker's own
  // /api/device/token poll still needs to find this row by hash to redeem
  // its session; clearEnrolmentCode below is the actual one-shot
  // consumption point, called once that redemption succeeds, not here.
  approve(workerId: string, userId: string): void {
    getDb()
      .prepare(
        `UPDATE workers SET user_id = ?, approved_at = ?, updated_at = ?,
           key_registered_at = CASE WHEN public_key IS NOT NULL THEN ? ELSE key_registered_at END
         WHERE id = ?`
      )
      .run(userId, Date.now(), Date.now(), Date.now(), workerId);
  },

  // Called once POST /api/device/token successfully issues a session for
  // this worker -- the true single-use consumption point (see approve's
  // own comment for why it isn't done there instead). Clears BOTH codes:
  // enrolment_code_hash so the device_code can never be redeemed a second
  // time (replay protection), and user_code so it stops occupying the
  // partial-unique "no two pending enrolments collide" index and can't be
  // guessed against a now-meaningless target.
  clearEnrolmentCode(workerId: string): void {
    getDb()
      .prepare(
        `UPDATE workers SET enrolment_code_hash = NULL, user_code = NULL, enrolment_expires_at = NULL, updated_at = ? WHERE id = ?`
      )
      .run(Date.now(), workerId);
  },

  // §1.7's own maintenance-sweep spec: "expired-enrolment pruning".
  //
  // A row that only ever came from POST /api/device/start (it has a hostname
  // from that body, but nobody approved it and it never sent a heartbeat) has
  // nothing to lose, and is deleted. That route is public, so keeping these
  // let anyone with no account grow this table forever (audit 2026-11-01 E1).
  //
  // Any other expired enrolment only has its code fields cleared. A Stage 1
  // legacy machine upgrading to device-flow enrolment reuses its existing
  // (historied) row via reissueEnrolment, and if that attempt expires
  // unapproved, deleting the row would destroy a real machine's identity.
  // Clearing frees the idx_workers_user_code_pending unique-index slot and
  // retires a now-dead code (defense in depth -- /api/device/approve's own
  // expiry check already rejects it).
  pruneExpiredEnrolments(): number {
    const now = Date.now();
    const deleted = getDb()
      .prepare(
        `DELETE FROM workers
         WHERE user_id IS NULL AND approved_at IS NULL AND last_heartbeat_at IS NULL AND hostname IS NOT NULL
           AND (enrolment_expires_at IS NULL OR enrolment_expires_at < ?)
           AND NOT EXISTS (SELECT 1 FROM runs WHERE runs.worker_id = workers.id)`
      )
      .run(now).changes;
    return deleted + getDb()
      .prepare(
        `UPDATE workers SET user_code = NULL, enrolment_code_hash = NULL, enrolment_expires_at = NULL
         WHERE approved_at IS NULL AND enrolment_expires_at IS NOT NULL AND enrolment_expires_at < ?`
      )
      .run(now).changes;
  },

  // First-time enrolments still waiting for a human, across everyone.
  countPendingEnrolments(): number {
    return (
      getDb()
        .prepare(
          `SELECT COUNT(*) AS n FROM workers
           WHERE approved_at IS NULL AND last_heartbeat_at IS NULL AND enrolment_expires_at >= ?`
        )
        .get(Date.now()) as { n: number }
    ).n;
  },

  // --- Security finding C1: machine keys, re-enrolment, revocation ---

  // A user_code must be unique across first enrolments AND re-enrolments,
  // since GET /api/device/status and POST /api/device/approve look it up
  // in both.
  isUserCodeTaken(userCode: string): boolean {
    const db = getDb();
    return (
      db.prepare(`SELECT 1 FROM workers WHERE user_code = ?`).get(userCode) !== undefined ||
      db.prepare(`SELECT 1 FROM worker_reenrolments WHERE user_code = ?`).get(userCode) !== undefined
    );
  },

  // Trust-on-first-use for a machine enrolled before keys existed: its
  // worker registers a key over its own session, once. Never replaces an
  // existing key -- after that, only a human approval can.
  registerKey(workerId: string, publicKeyPem: string): boolean {
    return (
      getDb()
        .prepare(
          `UPDATE workers SET public_key = ?, key_registered_at = ?, updated_at = ? WHERE id = ? AND public_key IS NULL`
        )
        .run(publicKeyPem, Date.now(), Date.now(), workerId).changes === 1
    );
  },

  // An attempt to reconnect an OWNED machine. Nothing about the live
  // workers row changes here -- an attempt only takes effect when it is
  // redeemed (redeemReenrolment), and only once approved: either right
  // away by a valid key signature (`signed`) or later by the owner.
  createReenrolment(opts: {
    workerId: string;
    ownerId: string;
    publicKey?: string;
    hostname: string;
    platform: string;
    arch: string;
    hardware?: HardwareInfo;
    deviceCode: string;
    userCode: string;
    expiresAt: number;
    signed: boolean;
  }): WorkerReenrolment {
    const database = getDb();
    const id = uuid();
    const now = Date.now();
    database.transaction(() => {
      if (!opts.signed) {
        // Bound the unapproved queue per machine (MAX_PENDING_REENROLMENTS).
        const stale = database
          .prepare(
            `SELECT id FROM worker_reenrolments WHERE worker_id = ? AND approved_at IS NULL
             ORDER BY created_at DESC, rowid DESC LIMIT -1 OFFSET ?`
          )
          .all(opts.workerId, MAX_PENDING_REENROLMENTS - 1) as { id: string }[];
        for (const row of stale) database.prepare(`DELETE FROM worker_reenrolments WHERE id = ?`).run(row.id);
      }
      database
        .prepare(
          `INSERT INTO worker_reenrolments
             (id, worker_id, public_key, hostname, platform, arch, hardware_json,
              enrolment_code_hash, user_code, expires_at, approved_by, approved_at, signed, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
        )
        .run(
          id,
          opts.workerId,
          opts.publicKey ?? null,
          opts.hostname,
          opts.platform,
          opts.arch,
          opts.hardware ? JSON.stringify(opts.hardware) : null,
          hashToken(opts.deviceCode),
          opts.userCode,
          opts.expiresAt,
          opts.signed ? opts.ownerId : null,
          opts.signed ? now : null,
          opts.signed ? 1 : 0,
          now
        );
    })();
    return this.getReenrolmentById(id)!;
  },

  getReenrolmentById(id: string): WorkerReenrolment | undefined {
    const row = getDb().prepare(`SELECT * FROM worker_reenrolments WHERE id = ?`).get(id) as
      | WorkerReenrolmentRow
      | undefined;
    return row ? mapWorkerReenrolment(row) : undefined;
  },

  getReenrolmentByUserCode(userCode: string): WorkerReenrolment | undefined {
    const row = getDb().prepare(`SELECT * FROM worker_reenrolments WHERE user_code = ?`).get(userCode) as
      | WorkerReenrolmentRow
      | undefined;
    return row ? mapWorkerReenrolment(row) : undefined;
  },

  getReenrolmentByCodeHash(hash: string): WorkerReenrolment | undefined {
    const row = getDb().prepare(`SELECT * FROM worker_reenrolments WHERE enrolment_code_hash = ?`).get(hash) as
      | WorkerReenrolmentRow
      | undefined;
    return row ? mapWorkerReenrolment(row) : undefined;
  },

  // The owner's click. The caller (routes/device.ts) has already checked
  // that approverId owns the machine; the WHERE clause keeps a
  // double-approve from rewriting who approved it.
  approveReenrolment(id: string, approverId: string): boolean {
    return (
      getDb()
        .prepare(`UPDATE worker_reenrolments SET approved_by = ?, approved_at = ? WHERE id = ? AND approved_at IS NULL`)
        .run(approverId, Date.now(), id).changes === 1
    );
  },

  // Redeems an approved attempt in one transaction: the machine's old
  // worker sessions end, its self-reported details refresh, and -- for a
  // HUMAN-approved attempt -- the connecting install's key becomes the
  // machine's key (a signed attempt proved it already holds the current
  // one). The attempt row is consumed; a human-approved redemption also
  // drops every other queued attempt for the machine. Returns false if the
  // attempt is gone or unapproved (e.g. a concurrent redemption won).
  redeemReenrolment(id: string): boolean {
    const database = getDb();
    return database.transaction((): boolean => {
      const row = database.prepare(`SELECT * FROM worker_reenrolments WHERE id = ?`).get(id) as
        | WorkerReenrolmentRow
        | undefined;
      if (!row || row.approved_at == null) return false;
      const now = Date.now();
      database.prepare(`DELETE FROM sessions WHERE worker_id = ? AND is_worker = 1`).run(row.worker_id);
      database
        .prepare(
          `UPDATE workers SET hostname = ?, platform = ?, arch = ?, hardware_json = COALESCE(?, hardware_json),
             updated_at = ? WHERE id = ?`
        )
        .run(row.hostname, row.platform, row.arch, row.hardware_json, now, row.worker_id);
      if (row.signed === 1) {
        database.prepare(`DELETE FROM worker_reenrolments WHERE id = ?`).run(id);
      } else {
        database
          .prepare(`UPDATE workers SET public_key = ?, key_registered_at = ? WHERE id = ?`)
          .run(row.public_key, row.public_key ? now : null, row.worker_id);
        database.prepare(`DELETE FROM worker_reenrolments WHERE worker_id = ?`).run(row.worker_id);
      }
      return true;
    })();
  },

  // The single revocation rule: the machine's worker sessions end, its key
  // is forgotten, and queued re-enrolment attempts are dropped -- so the
  // only way back is the owner approving it again. Every place that
  // revokes a worker goes through here (routes/sessions.ts,
  // routes/workers.ts).
  revokeTrust(workerId: string): void {
    const database = getDb();
    database.transaction(() => {
      database.prepare(`DELETE FROM sessions WHERE worker_id = ? AND is_worker = 1`).run(workerId);
      database.prepare(`DELETE FROM worker_reenrolments WHERE worker_id = ?`).run(workerId);
      database
        .prepare(`UPDATE workers SET public_key = NULL, key_registered_at = NULL, updated_at = ? WHERE id = ?`)
        .run(Date.now(), workerId);
    })();
  },

  // Reaper sweep: expired, unredeemed attempts.
  pruneExpiredReenrolments(): number {
    return getDb().prepare(`DELETE FROM worker_reenrolments WHERE expires_at < ?`).run(Date.now()).changes;
  },

  createChallenge(machineId: string, nonce: string, expiresAt: number): void {
    getDb()
      .prepare(`INSERT INTO device_challenges (nonce_hash, machine_id, expires_at, created_at) VALUES (?, ?, ?, ?)`)
      .run(hashToken(nonce), machineId, expiresAt, Date.now());
  },

  // Single use: consuming deletes the row, so a nonce can never verify
  // twice. False for an unknown, expired, or other-machine nonce.
  consumeChallenge(machineId: string, nonce: string): boolean {
    return (
      getDb()
        .prepare(`DELETE FROM device_challenges WHERE nonce_hash = ? AND machine_id = ? AND expires_at >= ?`)
        .run(hashToken(nonce), machineId, Date.now()).changes === 1
    );
  },

  pruneExpiredChallenges(): number {
    return getDb().prepare(`DELETE FROM device_challenges WHERE expires_at < ?`).run(Date.now()).changes;
  },
};
