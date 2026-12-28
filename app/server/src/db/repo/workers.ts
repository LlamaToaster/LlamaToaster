// Worker machines: their rows, heartbeats and pause state. Device enrolment,
// re-enrolment and merging come from workerEnrolment.ts; workerRepo has both.

import { getDb } from "../migrate.js";
import type { Worker, WorkerStatePush } from "../../../../../shared/types.js";
import type { TensorLayerBreakdown } from "../../../../../shared/vramEstimate.js";
import { safeParseJson } from "./json.js";
import { enrolmentRepo } from "./workerEnrolment.js";
import { getWorkerById, mapWorker, WORKER_SELECT_SQL, type WorkerRow } from "./workerRows.js";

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

// --- Workers ---
export const workerRepo = {
  getWorker(id: string): Worker | undefined {
    return getWorkerById(id);
  },

  // A worker's own persisted config.json (app/worker/src/process/config.ts) -- not
  // anything Tailscale/network-derived, unlike the old config.ts. Used by
  // routes/queue.ts to resolve a re-enrolling or re-connecting worker's
  // existing row without creating a duplicate.
  getByMachineId(machineId: string): Worker | undefined {
    const row = getDb().prepare(`${WORKER_SELECT_SQL} WHERE workers.machine_id = ?`).get(machineId) as
      WorkerRow | undefined;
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
  // and reissueEnrolment (workerEnrolment.ts) already takes care not to clobber it across
  // a re-enrolment; this was simply the write path that never got built.
  // Ownership is checked by the route (assertOwnsWorker), same as every
  // other per-worker action -- this just does the update.
  renameWorker(id: string, displayName: string): Worker | undefined {
    getDb()
      .prepare(`UPDATE workers SET display_name = ?, updated_at = ? WHERE id = ?`)
      .run(displayName, Date.now(), id);
    return getWorkerById(id);
  },

  // The caller's own machines only, for the AI context snapshot (routes/ai.ts's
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
  // the server never makes outbound HTTP calls to workers, so the cached copy
  // is all it has. The stored JSON is the richer WorkerStatePush shape
  // (path + size_bytes + n_layer/mtp_layers), even though the public
  // Worker.modelFiles type only promises plain ModelDirFile -- this is the
  // one place that reads the extra fields back out, so the cast stays
  // contained here rather than leaking into route code.
  // Scoped to the caller's own machines once authenticated -- every machine
  // in single-tenant mode (userId undefined).
  findModelFileMeta(
    userId: string | undefined,
    filename: string
  ):
    { n_layer: number | null; mtp_layers: number | null; tensor_layer_bytes: TensorLayerBreakdown | null } | undefined {
    const rows = getDb()
      .prepare(`SELECT model_files_json FROM workers WHERE (? IS NULL OR user_id = ?)`)
      .all(userId ?? null, userId ?? null) as { model_files_json: string | null }[];
    for (const row of rows) {
      if (!row.model_files_json) continue;
      const files = safeParseJson<ModelDirFileMeta[]>(row.model_files_json, []);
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

  // Called on every heartbeat/queue poll.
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
           code_version = ?,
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
        // Plain overwrite, unlike the COALESCEs above: a worker rolled back to
        // a version that doesn't report must not keep showing the newer one.
        state.code_version ?? null,
        Date.now(),
        activeJobId,
        Date.now(),
        workerId
      );
  },

  // POST /api/tests/:id/pause|resume flips this
  // per-WORKER (not per-job) flag; the heartbeat handler reads it on every
  // poll to build HeartbeatResponse.control.pause. Persists until an
  // explicit resume -- unlike a job's one-shot cancel_requested, pause is
  // a standing state, matching the worker's own existing
  // pause/resume semantics (app/worker/src/jobControl.ts).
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
      database
        .prepare(`UPDATE worker_jobs SET progress_at = ? WHERE worker_id = ? AND status = 'claimed'`)
        .run(now, workerId);
    }
  },

  // When the machine's current pause started, if it is paused.
  getPausedSince(workerId: string): number | null {
    const row = getDb()
      .prepare(`SELECT pause_requested, pause_requested_at FROM workers WHERE id = ?`)
      .get(workerId) as { pause_requested: number; pause_requested_at: number | null } | undefined;
    return row?.pause_requested === 1 ? row.pause_requested_at : null;
  },

  getPauseRequested(workerId: string): boolean {
    const row = getDb().prepare(`SELECT pause_requested FROM workers WHERE id = ?`).get(workerId) as
      { pause_requested: number } | undefined;
    return row?.pause_requested === 1;
  },

  ...enrolmentRepo,
};
