// The job queue: enqueue, claim, lease and finish.

import { v4 as uuid } from "uuid";
import { getDb } from "../migrate.js";
import { LEASE_MS } from "../../liveness.js";
import type { ActiveJobReport, QueueJob } from "../../../../shared/types.js";

interface WorkerJobRow {
  id: string;
  worker_id: string;
  job_type: string;
  payload_json: string;
  status: string;
  attempts: number;
  lease_expires_at: number | null;
  cancel_requested: number;
  discard_requested: number;
  progress_json: string | null;
  run_id: string | null;
  created_at: number;
  claimed_at: number | null;
  completed_at: number | null;
  error: string | null;
}

// --- Multi-user Stage 1: persistent pull queue (MULTIUSER_PLAN.md §1.2/§1.4/§1.5/§1.7) ---
export const queueRepo = {
  // Atomic under Node's single-threaded/synchronous-transaction model:
  // better-sqlite3's `transaction()` runs its callback with no `await`
  // inside, so nothing else (including another concurrent
  // POST /api/worker/queue call) can interleave between the SELECT and the
  // UPDATE below -- two concurrent callers for the same worker can never
  // both claim the same job (§1.17's exit criterion, tested in
  // queue.test.ts).
  //
  // Skips (never claims) a job that was cancelled while still pending --
  // e.g. the user stopped a 'scheduled' run before the worker ever picked
  // it up. attempts is deliberately NOT incremented here -- it only counts
  // lease-expiry requeues (see returnToPending), not claims.
  //
  // Flips the parent run to 'running' in the SAME transaction as the claim
  // (MULTIUSER_PLAN.md §1.13) so the two can never disagree.
  claimNextJob(workerId: string): QueueJob | undefined {
    const database = getDb();
    const tx = database.transaction((): QueueJob | undefined => {
      const job = database
        .prepare(
          `SELECT * FROM worker_jobs
           WHERE worker_id = ? AND status = 'pending' AND cancel_requested = 0
           ORDER BY created_at ASC, rowid ASC LIMIT 1`
        )
        .get(workerId) as WorkerJobRow | undefined;
      if (!job) return undefined;

      const now = Date.now();
      database
        .prepare(`UPDATE worker_jobs SET status = 'claimed', lease_expires_at = ?, claimed_at = ?, progress_at = ? WHERE id = ?`)
        .run(now + LEASE_MS, now, now, job.id);

      // Set immediately, in the same transaction as the claim -- NOT left
      // to wait for the worker's first heartbeat (which reports active_job
      // and would otherwise be the only thing that ever writes this).
      // Without this, Worker.status/activeTestId/activeJobProgress would
      // all read stale ("idle", no run) for up to one heartbeat interval
      // right after a claim.
      database.prepare(`UPDATE workers SET active_job_id = ? WHERE id = ?`).run(job.id, workerId);

      // A 'benchmark', 'run_probe' or 'measure_quality' claim means the run
      // itself started executing -- those are the three job types that
      // actually carry out a run's own work (N2/N4 ride their own job type
      // instead of 'benchmark', see routes/tests.ts's trigger route). An
      // 'install_build' job can share the same run_id (so the reaper can
      // reconcile the run if the install permanently fails, see
      // markJobFailed below) but claiming it must NOT flip the run to
      // 'running' early. Without run_probe/measure_quality here, a probe or
      // quality run sat at 'scheduled' for its ENTIRE execution (the Tests
      // page mislabeled it, TestDetail hid its elapsed-time/Stop controls)
      // and only ever moved once its terminal result landed.
      if (job.run_id && (job.job_type === "benchmark" || job.job_type === "run_probe" || job.job_type === "measure_quality" || job.job_type === "fit_map")) {
        database
          .prepare(
            `UPDATE runs SET status = 'running', started_at = ?
             WHERE id = ? AND status NOT IN ('done','partial','failed','cancelled')`
          )
          .run(now, job.run_id);
        // Pause is a per-machine flag; a new run always starts unpaused, so a
        // pause left over from an earlier run can't stop this one after its
        // first item (audit 2026-10-11 N7). A requeued job isn't a new run: a
        // lease expiring mustn't resume a run the user paused (audit R2).
        if (job.attempts === 0) {
          database.prepare(`UPDATE workers SET pause_requested = 0, pause_requested_at = NULL WHERE id = ?`).run(workerId);
        }
      }

      const payload = JSON.parse(job.payload_json);
      // A requeued benchmark resumes after the items it already finished
      // (audit 2026-10-11 N6) -- see BenchmarkJob.completed_idx.
      if (job.run_id && job.job_type === "benchmark") {
        payload.completed_idx = (
          database
            .prepare(
              `SELECT idx FROM run_items
               WHERE run_id = ? AND status IN ('done','failed','failed_oom','failed_unsupported','failed_timeout','cancelled','skipped')
               ORDER BY idx`
            )
            .all(job.run_id) as { idx: number }[]
        ).map((r) => r.idx);
      }
      return { job_id: job.id, type: job.job_type, payload } as QueueJob;
    });
    return tx();
  },

  // Called on every heartbeat while a job is active (MULTIUSER_PLAN.md
  // §1.5): extends the lease and records live progress. Returns undefined
  // when the server no longer considers this job live for this worker
  // (wrong worker, already terminal, or -- rare -- claimed by a different
  // attempt after a reaped lease) so the caller tells the worker to stop
  // rather than let two executions of the same job both report results.
  extendLeaseAndGetFlags(
    jobId: string,
    workerId: string,
    report: ActiveJobReport
  ): { cancel_requested: boolean; discard_requested: boolean } | undefined {
    const database = getDb();
    const job = database.prepare(`SELECT * FROM worker_jobs WHERE id = ?`).get(jobId) as
      | WorkerJobRow
      | undefined;
    if (!job || job.worker_id !== workerId || job.status !== "claimed") return undefined;
    database
      .prepare(
        `UPDATE worker_jobs SET lease_expires_at = ?, progress_json = ?,
           progress_at = CASE WHEN progress_json IS ? THEN progress_at ELSE ? END
         WHERE id = ?`
      )
      .run(Date.now() + LEASE_MS, JSON.stringify(report), JSON.stringify(report), Date.now(), jobId);
    return { cancel_requested: job.cancel_requested === 1, discard_requested: job.discard_requested === 1 };
  },

  enqueueJob(
    workerId: string,
    job: { type: string; payload: unknown; runId?: string }
  ): string {
    const id = uuid();
    getDb()
      .prepare(
        `INSERT INTO worker_jobs (id, worker_id, job_type, payload_json, status, run_id, created_at)
         VALUES (?, ?, ?, ?, 'pending', ?, ?)`
      )
      .run(id, workerId, job.type, JSON.stringify(job.payload), job.runId ?? null, Date.now());
    return id;
  },

  // Every non-terminal (pending/claimed) job for a run -- a run can have up
  // to two (install_build + benchmark, both stamped with the same run_id),
  // so stop/pause and the reaper need to account for either one, not just
  // "the most recent." MULTIUSER_PLAN.md §1.14.
  getNonTerminalJobsForTest(runId: string): { id: string; workerId: string; status: string; jobType: string }[] {
    const rows = getDb()
      .prepare(
        `SELECT id, worker_id, status, job_type FROM worker_jobs
         WHERE run_id = ? AND status IN ('pending','claimed')`
      )
      .all(runId) as { id: string; worker_id: string; status: string; job_type: string }[];
    return rows.map((r) => ({ id: r.id, workerId: r.worker_id, status: r.status, jobType: r.job_type }));
  },

  // Marks a still-pending (never claimed) job cancelled outright -- the
  // worker never saw it, so there's nothing to signal. Returns false if the
  // job wasn't pending (caller should fall back to requestCancel instead).
  cancelPendingJob(jobId: string): boolean {
    const result = getDb()
      .prepare(`UPDATE worker_jobs SET status = 'cancelled', completed_at = ? WHERE id = ? AND status = 'pending'`)
      .run(Date.now(), jobId);
    return result.changes > 0;
  },

  // Cancels every still-pending job for a run outright in one statement --
  // used both by a user Stop that arrives before the worker ever claimed
  // anything, and by the reaper cleaning up a benchmark job that would
  // otherwise be orphaned after its sibling install_build permanently
  // fails (see index.ts's reapExpiredLeases).
  cancelPendingJobsForTest(runId: string): void {
    getDb()
      .prepare(`UPDATE worker_jobs SET status = 'cancelled', completed_at = ? WHERE run_id = ? AND status = 'pending'`)
      .run(Date.now(), runId);
  },

  // Flags an already-claimed job for cancellation -- delivered to the
  // worker on its next heartbeat (MULTIUSER_PLAN.md §1.5/§1.14), not
  // immediate. Also set on a still-pending job as a defensive no-op (in
  // case it's claimed a moment later, claimNextJob's WHERE clause above
  // will skip it rather than hand it out).
  requestCancel(jobId: string): void {
    getDb().prepare(`UPDATE worker_jobs SET cancel_requested = 1 WHERE id = ?`).run(jobId);
  },

  // Cancel Download -- same delivery as requestCancel above (the worker
  // sees this job's id in the next heartbeat's cancel_job_ids either way),
  // but also flags discard_requested so the worker deletes the .part file
  // instead of keeping it for resume (see routes/queue.ts's heartbeat
  // handler and worker/src/process/downloads.ts's discard handling). Only meaningful
  // for a download_model job -- the route calling this already checked
  // that (server/src/routes/workers.ts).
  requestDiscard(jobId: string): void {
    getDb().prepare(`UPDATE worker_jobs SET cancel_requested = 1, discard_requested = 1 WHERE id = ?`).run(jobId);
  },

  // Test-scoped version of requestCancel -- flags every currently-claimed
  // job for a run (in practice at most one: a run's install_build and
  // benchmark jobs are never claimed simultaneously, since the worker
  // executes its queue strictly one job at a time).
  requestCancelForTest(runId: string): void {
    getDb().prepare(`UPDATE worker_jobs SET cancel_requested = 1 WHERE run_id = ? AND status = 'claimed'`).run(runId);
  },

  listExpiredLeases(
    now: number
  ): { id: string; worker_id: string; run_id: string | null; attempts: number; cancel_requested: number }[] {
    return getDb()
      .prepare(
        `SELECT id, worker_id, run_id, attempts, cancel_requested FROM worker_jobs
         WHERE status = 'claimed' AND lease_expires_at < ?`
      )
      .all(now) as {
      id: string;
      worker_id: string;
      run_id: string | null;
      attempts: number;
      cancel_requested: number;
    }[];
  },

  // A job only a lease-expiry has already returned to 'pending' once
  // (attempts >= 1) is only ever reclaimable by its OWN worker_id -- jobs
  // aren't stealable across workers. If that worker never comes back
  // (a genuine crash, not a brief pm2/systemd restart blip), the job would
  // otherwise sit 'pending' forever: listExpiredLeases only ever looks at
  // 'claimed' rows, so a job that's already back in 'pending' never gets a
  // second look. Swept on the same reap cycle as listExpiredLeases, gated
  // on the worker's own last_heartbeat_at rather than a fixed delay so it
  // tracks the real liveness definition (see server/src/liveness.ts).
  // attempts >= 1 (not 0) deliberately excludes a job still awaiting its
  // very first claim -- that path is instead guarded at trigger time
  // (server/src/routes/runs.ts rejects triggering against an
  // already-offline worker), so a fresh job's worker going offline before
  // ever claiming anything is not this function's concern.
  listStuckPendingJobsForOfflineWorkers(
    offlineCutoff: number
  ): { id: string; worker_id: string; run_id: string | null; attempts: number; cancel_requested: number }[] {
    return getDb()
      .prepare(
        `SELECT wj.id, wj.worker_id, wj.run_id, wj.attempts, wj.cancel_requested
         FROM worker_jobs wj
         JOIN workers w ON w.id = wj.worker_id
         WHERE wj.status = 'pending' AND wj.attempts >= 1
           AND (w.last_heartbeat_at IS NULL OR w.last_heartbeat_at < ?)`
      )
      .all(offlineCutoff) as {
      id: string;
      worker_id: string;
      run_id: string | null;
      attempts: number;
      cancel_requested: number;
    }[];
  },

  // Download-callback gate (routes/workers.ts): a worker may only register
  // a model it was actually asked to download -- a user queued this exact
  // hf_repo/hf_file for THIS worker. Any status, since the callback is
  // retried and can land after the job was already marked done. Returns the
  // hashes the server resolved at enqueue time (null for a legacy job that
  // predates expected_sha256), or undefined when no such job exists.
  downloadJobExpectedShas(workerId: string, hfRepo: string, hfFile: string): (string | null)[] | undefined {
    const rows = getDb()
      .prepare(
        `SELECT json_extract(payload_json, '$.expected_sha256') AS sha FROM worker_jobs
         WHERE worker_id = ? AND job_type = 'download_model'
           AND json_extract(payload_json, '$.hf_repo') = ?
           AND json_extract(payload_json, '$.hf_file') = ?`
      )
      .all(workerId, hfRepo, hfFile) as { sha: string | null }[];
    return rows.length ? rows.map((r) => r.sha) : undefined;
  },

  // A download of this very file still queued or running on this machine, and
  // not being paused or cancelled -- what a second request for it joins rather
  // than queuing a copy that would share its .part (audit 2026-11-15 F5).
  activeDownloadJobId(workerId: string, hfRepo: string, hfFile: string): string | undefined {
    const row = getDb()
      .prepare(
        `SELECT id FROM worker_jobs
         WHERE worker_id = ? AND job_type = 'download_model' AND status IN ('pending', 'claimed')
           AND cancel_requested = 0
           AND json_extract(payload_json, '$.hf_repo') = ?
           AND json_extract(payload_json, '$.hf_file') = ?
         ORDER BY created_at
         LIMIT 1`
      )
      .get(workerId, hfRepo, hfFile) as { id: string } | undefined;
    return row?.id;
  },

  // Looked up by the job-completion endpoint (routes/queue.ts) to verify
  // the reporting worker actually owns this job before trusting its
  // done/failed report -- one worker must never be able to complete or
  // fail another's job.
  getJob(
    jobId: string
  ): { id: string; workerId: string; runId: string | null; status: string; jobType: string } | undefined {
    const row = getDb()
      .prepare(`SELECT id, worker_id, run_id, status, job_type FROM worker_jobs WHERE id = ?`)
      .get(jobId) as
      | { id: string; worker_id: string; run_id: string | null; status: string; job_type: string }
      | undefined;
    if (!row) return undefined;
    return { id: row.id, workerId: row.worker_id, runId: row.run_id, status: row.status, jobType: row.job_type };
  },

  // Clears workers.active_job_id whenever it still points at THIS job --
  // the WHERE guard (rather than an unconditional clear by workerId) means
  // this can never clobber a different, newer active_job_id the same
  // worker has already moved on to by the time this runs.
  markJobFailed(jobId: string, error: string): void {
    const database = getDb();
    database
      .prepare(`UPDATE worker_jobs SET status = 'failed', error = ?, completed_at = ? WHERE id = ?`)
      .run(error, Date.now(), jobId);
    database.prepare(`UPDATE workers SET active_job_id = NULL WHERE active_job_id = ?`).run(jobId);
  },

  markJobCompleted(jobId: string): void {
    const database = getDb();
    database
      .prepare(`UPDATE worker_jobs SET status = 'completed', completed_at = ? WHERE id = ?`)
      .run(Date.now(), jobId);
    database.prepare(`UPDATE workers SET active_job_id = NULL WHERE active_job_id = ?`).run(jobId);
  },

  // Returns an expired-lease job to the queue for re-claim. attempts is
  // incremented HERE (and only here) -- it counts lease-expiry requeues,
  // not claims, so the reaper's MAX_ATTEMPTS check means "this job's lease
  // expired without completing N times," not "N total claims."
  returnToPending(jobId: string): void {
    const database = getDb();
    database
      .prepare(
        `UPDATE worker_jobs SET status = 'pending', attempts = attempts + 1, lease_expires_at = NULL, claimed_at = NULL
         WHERE id = ?`
      )
      .run(jobId);
    database.prepare(`UPDATE workers SET active_job_id = NULL WHERE active_job_id = ?`).run(jobId);
  },

  // An item tick or terminal report for this run: its job is moving.
  touchRunProgress(runId: string): void {
    getDb()
      .prepare(`UPDATE worker_jobs SET progress_at = ? WHERE run_id = ? AND status = 'claimed'`)
      .run(Date.now(), runId);
  },

  // Claimed jobs on an unpaused machine with no sign of progress since
  // `before` (see worker_jobs.progress_at). Jobs without a run count too: a
  // hung fit check or install would otherwise hold the machine's serial queue
  // for as long as its heartbeats keep the lease alive (audit 2026-10-18 A7).
  listStalledJobs(before: number): { id: string; run_id: string | null; worker_id: string }[] {
    const database = getDb();
    // Jobs claimed before progress_at existed start their clock now rather
    // than counting from claimed_at, so a deploy can't stop a healthy run.
    database
      .prepare(`UPDATE worker_jobs SET progress_at = ? WHERE status = 'claimed' AND progress_at IS NULL`)
      .run(Date.now());
    return database
      .prepare(
        `SELECT j.id, j.run_id, j.worker_id FROM worker_jobs j
         JOIN workers w ON w.id = j.worker_id
         WHERE j.status = 'claimed' AND w.pause_requested = 0 AND j.progress_at < ?`
      )
      .all(before) as { id: string; run_id: string | null; worker_id: string }[];
  },

  // Machines paused since before `before`, with the runs they hold.
  listLongPausedWorkers(before: number): { worker_id: string; run_ids: string[] }[] {
    const database = getDb();
    // A pause from before pause_requested_at existed starts its clock now.
    database
      .prepare(`UPDATE workers SET pause_requested_at = ? WHERE pause_requested = 1 AND pause_requested_at IS NULL`)
      .run(Date.now());
    const workers = database
      .prepare(`SELECT id FROM workers WHERE pause_requested = 1 AND pause_requested_at < ?`)
      .all(before) as { id: string }[];
    return workers.map(({ id }) => ({
      worker_id: id,
      run_ids: (
        database
          .prepare(
            `SELECT DISTINCT run_id FROM worker_jobs
             WHERE worker_id = ? AND run_id IS NOT NULL AND status IN ('pending','claimed')`
          )
          .all(id) as { run_id: string }[]
      ).map((r) => r.run_id),
    }));
  },

  // Undoes a claim whose job never reached the worker (its long-poll
  // connection closed before the response was flushed -- routes/queue.ts's
  // sendClaimedJob). Unlike returnToPending this doesn't count an attempt:
  // nothing ran. So the parent run goes back to 'scheduled' too -- its claim
  // said it had started, and it hasn't.
  unclaimJob(jobId: string): void {
    const database = getDb();
    database.transaction(() => {
      const { changes } = database
        .prepare(
          `UPDATE worker_jobs SET status = 'pending', lease_expires_at = NULL, claimed_at = NULL, progress_at = NULL
           WHERE id = ? AND status = 'claimed'`
        )
        .run(jobId);
      if (changes === 0) return;
      database.prepare(`UPDATE workers SET active_job_id = NULL WHERE active_job_id = ?`).run(jobId);
      database
        .prepare(
          `UPDATE runs SET status = 'scheduled'
           WHERE status = 'running' AND id = (SELECT run_id FROM worker_jobs WHERE id = ?)
             AND NOT EXISTS (SELECT 1 FROM worker_jobs j WHERE j.run_id = runs.id AND j.status = 'claimed')`
        )
        .run(jobId);
    })();
  },

  // §1.7's own maintenance-sweep spec: "terminal-job pruning
  // (pruneCompletedOlderThan, 7 days)". A terminal job row (completed/
  // failed/cancelled) has no further use once its outcome has had time to
  // be seen -- unlike a pending/claimed row, nothing reads it again after
  // that. Called from reaper.ts's runMaintenanceSweep, same interval as
  // the job-lease reaper.
  pruneCompletedOlderThan(days: number): number {
    const cutoff = Date.now() - days * 24 * 3600 * 1000;
    return getDb()
      .prepare(`DELETE FROM worker_jobs WHERE status IN ('completed', 'failed', 'cancelled') AND completed_at < ?`)
      .run(cutoff).changes;
  },
};
