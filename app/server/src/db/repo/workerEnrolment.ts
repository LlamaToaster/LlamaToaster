// Device-flow enrolment of worker machines: pending codes, approval,
// re-enrolment of owned machines, merging, and the reconnect challenges.

import { v4 as uuid } from "uuid";
import { getDb } from "../migrate.js";
import { hashToken } from "../../session.js";
import type { HardwareInfo, PossibleDuplicateWorker, Worker } from "../../../../../shared/types.js";
import { safeParseJson } from "./json.js";
import { getWorkerById, type WorkerRow } from "./workerRows.js";

// Server-internal shape for the device-flow routes (routes/device.ts) --
// deliberately narrower than the public Worker type, which never exposes
// enrolment_code_hash/user_code/user_id/approved_at at all (see WorkerRow's
// own doc comment in workerRows.ts).
export interface WorkerEnrolment {
  id: string;
  userId: string | null;
  displayName: string;
  hostname: string | null;
  platform: string | null;
  arch: string | null;
  gpuModel: string | null; // first reported GPU, for the confirm card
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

export const enrolmentRepo = {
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
      WorkerRow | undefined;
    return row ? mapWorkerEnrolment(row) : undefined;
  },

  // First enrolment of a brand-new machine -- display_name
  // defaults to the reported hostname (the naming rule: no
  // generated names, no identity-derived names). user_id/approved_at stay
  // NULL until a human approves it.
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
    return enrolmentRepo.getEnrolmentById(id)!;
  },

  // Re-enrolment of a known machine that NOBODY OWNS yet -- a pending
  // first enrolment retrying after an abandoned attempt, or a machine
  // recorded before device enrolment existed. It still needs a
  // human's approval afterwards. An OWNED machine never comes through
  // here: reusing its row once kept approved_at and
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
    return enrolmentRepo.getEnrolmentById(workerId)!;
  },

  // Bug fix: app/worker/config.json's machine_id (app/worker/src/process/config.ts) is
  // generated once with randomUUID() and lives ONLY in that file -- there's
  // no other on-disk or OS-level trace of it. So a user who deletes a
  // worker's install folder and re-runs setup gets a fresh machine_id;
  // getByMachineId (workers.ts) always misses, and createPending would otherwise
  // silently insert a second, indistinguishable `workers` row (same
  // hostname/platform/arch/owner) with no history and no link to the old
  // one. Matches on EITHER self-reported hostname OR a hardware fingerprint
  // (hardwareLooksTheSame above) against the user's OWN already-approved
  // machines (never another user's, and never a still-pending one; with
  // userId undefined -- a server without logins -- every approved machine) --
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
  findPossibleDuplicate(userId: string | undefined, candidateWorkerId: string): PossibleDuplicateWorker | undefined {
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
         WHERE (? IS NULL OR user_id = ?) AND approved_at IS NOT NULL AND id != ?
         ORDER BY last_heartbeat_at DESC`
      )
      .all(userId ?? null, userId ?? null, candidateWorkerId) as {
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
        return {
          id: row.id,
          displayName: row.display_name,
          lastHeartbeatAt: row.last_heartbeat_at,
          hostnameMatch,
          hardwareMatch,
        };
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
    return getWorkerById(targetWorkerId)!;
  },

  // The ONLY place workers.user_id is ever set -- the
  // approval click IS the identity binding, not a rubber stamp on a
  // decision made earlier. Deliberately leaves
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

  // Maintenance sweep: expired-enrolment pruning.
  //
  // A row that only ever came from POST /api/device/start (it has a hostname
  // from that body, but nobody approved it and it never sent a heartbeat) has
  // nothing to lose, and is deleted. That route is public, so keeping these
  // let anyone with no account grow this table forever.
  //
  // Any other expired enrolment only has its code fields cleared. A machine
  // with history but no owner (recorded before device enrolment existed)
  // reuses its row via reissueEnrolment, and if that attempt expires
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
    return (
      deleted +
      getDb()
        .prepare(
          `UPDATE workers SET user_code = NULL, enrolment_code_hash = NULL, enrolment_expires_at = NULL
         WHERE approved_at IS NULL AND enrolment_expires_at IS NOT NULL AND enrolment_expires_at < ?`
        )
        .run(now).changes
    );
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

  // --- Machine keys, re-enrolment, revocation ---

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
    return enrolmentRepo.getReenrolmentById(id)!;
  },

  getReenrolmentById(id: string): WorkerReenrolment | undefined {
    const row = getDb().prepare(`SELECT * FROM worker_reenrolments WHERE id = ?`).get(id) as
      WorkerReenrolmentRow | undefined;
    return row ? mapWorkerReenrolment(row) : undefined;
  },

  getReenrolmentByUserCode(userCode: string): WorkerReenrolment | undefined {
    const row = getDb().prepare(`SELECT * FROM worker_reenrolments WHERE user_code = ?`).get(userCode) as
      WorkerReenrolmentRow | undefined;
    return row ? mapWorkerReenrolment(row) : undefined;
  },

  getReenrolmentByCodeHash(hash: string): WorkerReenrolment | undefined {
    const row = getDb().prepare(`SELECT * FROM worker_reenrolments WHERE enrolment_code_hash = ?`).get(hash) as
      WorkerReenrolmentRow | undefined;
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
        WorkerReenrolmentRow | undefined;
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
