// The workers row as stored, and its mapping to the public Worker type,
// shared by the machine and enrolment halves of workerRepo.

import { getDb } from "../migrate.js";
import { deriveWorkerStatus } from "../../liveness.js";
import type { ActiveJobReport, Worker } from "../../../../../shared/types.js";
import { safeParseJson } from "./json.js";

export interface WorkerRow {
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
  code_version: string | null;
  pause_requested: number;
  created_at: number;
  updated_at: number;
  // Only present when the query joins worker_jobs on active_job_id (see
  // WORKER_SELECT_SQL below) -- null whenever active_job_id is null, or the
  // active job is a type with no run_id (install_build/download_model/delete_*).
  active_job_run_id?: string | null;
  active_job_progress_json?: string | null;
  // Device-flow enrolment. Present on every row (SELECT workers.* below) but deliberately NEVER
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

// Unlike the single active_job_id FK on `workers` (JOINed in via
// WORKER_SELECT_SQL below), several download_model jobs can be genuinely
// 'claimed' for the same worker at once (app/worker/src/process/downloads.ts's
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

export function mapWorker(row: WorkerRow): Worker {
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
    codeVersion: row.code_version ?? null,
    vram: safeParseJson(row.vram_json, null),
    status: deriveWorkerStatus(row),
    lastHeartbeatAt: row.last_heartbeat_at,
    activeJobId: row.active_job_id,
    activeTestId: row.active_job_run_id ?? undefined,
    activeJobProgress: row.active_job_progress_json
      ? (safeParseJson<ActiveJobReport | null>(row.active_job_progress_json, null) ?? undefined)
      : undefined,
    activeDownloads: activeDownloads.length > 0 ? activeDownloads : undefined,
    createdAt: row.created_at,
    updatedAt: row.updated_at,
  };
}

// LEFT JOIN so a worker with no active job (the common case) still returns
// its row -- active_job_run_id/active_job_progress_json are simply null
// then. Only a 'benchmark' job carries a run_id (set by its
// enqueueJob call), so install_build/download_model/etc leave
// active_job_run_id null even while genuinely active -- the client shows
// activeJobProgress's phase/bytes for those instead of a run link.
export const WORKER_SELECT_SQL = `
  SELECT workers.*, wj.run_id AS active_job_run_id, wj.progress_json AS active_job_progress_json
  FROM workers
  LEFT JOIN worker_jobs wj ON wj.id = workers.active_job_id
`;

export function getWorkerById(id: string): Worker | undefined {
  const row = getDb().prepare(`${WORKER_SELECT_SQL} WHERE workers.id = ?`).get(id) as WorkerRow | undefined;
  return row ? mapWorker(row) : undefined;
}
