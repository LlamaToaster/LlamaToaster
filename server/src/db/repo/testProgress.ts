// A test's progress: item updates, finishing, failing and recovering a stale one.

import { v4 as uuid } from "uuid";
import { getDb } from "../migrate.js";
import type { Test, TestItemTerminalInput, TestItemTickInput, TestStatus } from "../../../../shared/types.js";
import type { SweepItem } from "../../../../shared/sweep.js";
import { configHash } from "../../../../shared/configHash.js";
import { buildResultRow, configHashInputFromResult, deriveEngineForResult, markSpeedupStatuses } from "./results.js";
import { isFinishedTest, testRepo } from "./tests.js";

export const testProgressRepo = {
  // Pre-creates the full planned item list at trigger time (before the
  // worker is even contacted) so the UI can show "N total tests" and a
  // queued list immediately. idx must match what the worker will report
  // against -- both sides compute it by calling shared/sweep.ts's
  // expandSweep on the exact same sweep JSON, so there's no separate
  // registration round trip.
  createTestItems(userId: string | undefined, runId: string, items: SweepItem[]): void {
    const database = getDb();
    const insert = database.prepare(
      `INSERT INTO run_items
         (id, run_id, user_id, idx, n_prompt, n_gen, n_depth, concurrency, n_threads, n_gpu_layers,
          batch_size, ubatch_size, cache_type_k, cache_type_v, flash_attn, mtp, n_gpu_layers_draft, n_cpu_moe, status)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'queued')`
    );
    const tx = database.transaction((rows: SweepItem[]) => {
      for (const item of rows) {
        insert.run(
          uuid(),
          runId,
          userId ?? null,
          item.idx,
          item.n_prompt,
          item.n_gen,
          item.n_depth ?? 0,
          item.concurrency ?? 1,
          item.threads,
          item.n_gpu_layers,
          item.batch_size,
          item.ubatch_size,
          item.cache_type_k,
          item.cache_type_v,
          item.flash_attn,
          item.mtp,
          item.n_gpu_layers_draft,
          item.n_cpu_moe
        );
      }
    });
    tx(items);
  },

  // Best-effort progress tick (loading/processing/generating/benchmarking) --
  // called far more often than the terminal update below, so this is a
  // plain UPDATE with no completion bookkeeping. ram_free_before_mib/
  // vram_free_before_mib are set once via COALESCE-on-existing-value (same
  // pattern as started_at) since they're only ever sent on an item's very
  // first tick.
  updateTestItemTick(runId: string, idx: number, patch: TestItemTickInput): void {
    getDb()
      .prepare(
        `UPDATE run_items SET
           status = ?,
           detail = COALESCE(?, detail),
           ram_mib = ?,
           vram_mib = ?,
           live_tps = COALESCE(?, live_tps),
           ram_free_before_mib = COALESCE(ram_free_before_mib, ?),
           vram_free_before_mib = COALESCE(vram_free_before_mib, ?),
           started_at = COALESCE(started_at, ?)
         WHERE run_id = ? AND idx = ?
           -- A tick is fire-and-forget beside the item's terminal report and
           -- can arrive after it; a finished item must stay finished, or its
           -- run never finalizes (audit 2026-10-18 A2).
           AND status NOT IN ('done','failed','failed_oom','failed_unsupported','failed_timeout','cancelled','skipped')`
      )
      .run(
        patch.status,
        patch.detail ?? null,
        patch.ram_mib ?? null,
        patch.vram_mib ?? null,
        patch.live_tps ?? null,
        patch.ram_free_before_mib ?? null,
        patch.vram_free_before_mib ?? null,
        Date.now(),
        runId,
        idx
      );
  },

  // Records one item's final outcome, writes a `results` row for a
  // successful item, and -- once every item for the run is terminal --
  // finalizes the run itself (done/partial/failed). Returns undefined if the
  // run doesn't exist so the route can 404 instead of silently no-op'ing.
  recordTestItemTerminal(runId: string, idx: number, input: TestItemTerminalInput): Test | undefined {
    const database = getDb();
    // undefined userId -- this is a worker-authenticated write, not a
    // browser request; the route verifies worker.id === run.worker_id itself
    // before ever calling this (MULTIUSER_PLAN.md §4.3's own distinction:
    // worker-reported writes are authorized by worker identity, not user id).
    const run = testRepo.getTest(undefined, runId);
    if (!run) return undefined;
    // The public Test type deliberately doesn't expose user_id (kept
    // DB-internal, same as models.created_by) -- read it directly so every
    // `results` row inserted below can be denormalized-stamped with the same
    // owner as its parent run (§4.3: results.user_id, unlike run_items',
    // isn't set at creation time -- results rows don't exist until an item
    // goes terminal, here).
    const runUserId = (
      database.prepare(`SELECT user_id FROM runs WHERE id = ?`).get(runId) as { user_id: string | null } | undefined
    )?.user_id ?? null;

    const tx = database.transaction(() => {
      const now = Date.now();
      // Audit 2026-10-11 N6: the same terminal report can arrive twice -- a
      // retry after a lost response, or a requeued job re-running an item.
      // A repeat must be a no-op, not a UNIQUE-constraint 500 the worker then
      // retries for a minute. A 'done' item stays done: its results are real,
      // and a later re-run failing doesn't undo them. Other transitions
      // (e.g. a stopped item the worker had in fact finished: cancelled ->
      // done) still apply.
      const current = database
        .prepare(`SELECT status FROM run_items WHERE run_id = ? AND idx = ?`)
        .get(runId, idx) as { status: string } | undefined;
      if (!current || current.status === "done" || current.status === input.status) return;
      database
        .prepare(
          `UPDATE run_items SET
             status = ?, error = ?, completed_at = ?,
             ram_peak_mib = ?, vram_peak_mib = ?,
             ram_avg_mib = ?, vram_avg_mib = ?
           WHERE run_id = ? AND idx = ?`
        )
        .run(
          input.status,
          input.error ?? null,
          now,
          input.ram_peak_mib ?? null,
          input.vram_peak_mib ?? null,
          input.ram_avg_mib ?? null,
          input.vram_avg_mib ?? null,
          runId,
          idx
        );

      if (input.status === "done" && input.results) {
        const insertResult = database.prepare(
          `INSERT INTO results
             (id, run_id, user_id, idx, model_id, test_type, n_prompt, n_gen, n_depth, n_threads, n_gpu_layers,
              batch_size, ubatch_size, cache_type_k, cache_type_v, flash_attn, mtp, n_gpu_layers_draft, n_cpu_moe,
              avg_tps, stddev_tps, ram_peak_mib, vram_peak_mib,
              ram_avg_mib, vram_avg_mib, ram_free_before_mib, vram_free_before_mib,
              system_memory_total_mib, gpu_memory_total_mib,
              gpu_memory_total_accuracy, gpu_memory_total_source,
              gpu_memory_free_start_accuracy, gpu_memory_free_start_source,
              gpu_memory_model_avg_accuracy, gpu_memory_model_avg_source,
              gpu_memory_model_peak_accuracy, gpu_memory_model_peak_source,
              gpu_memory_used_avg_mib, gpu_memory_used_peak_mib,
              gpu_memory_used_avg_accuracy, gpu_memory_used_avg_source,
              gpu_memory_used_peak_accuracy, gpu_memory_used_peak_source,
              gpu_memory_process_avg_mib, gpu_memory_process_peak_mib,
              gpu_memory_process_avg_accuracy, gpu_memory_process_avg_source,
              gpu_memory_process_peak_accuracy, gpu_memory_process_peak_source,
              ram_total_used_avg_mib, ram_total_used_peak_mib, gpu_memory_shared_peak_mib,
              gpu_memory_host_pinned_mib, gpu_memory_cpu_mapped_mib,
              gpu_layers_loaded, total_model_layers, gpu_layers_loaded_draft, total_model_layers_draft,
              gpu_layers_resident_est, gpu_layers_resident_est_draft,
              sample_count, suspect_count, suspect_samples, repeat_samples,
              clean_samples, repeats_requested, repeats_complete, stats_mismatch, worker_avg_tps, worker_stddev_tps,
              spec_drafted, spec_accepted,
              method_version, prompt_offset, spec_type, spec_n_max, spec_n_min, config_hash,
              concurrency, gpu_temp_c_max, gpu_clock_mhz_min, gpu_clock_samples,
              cpu_isa, ttft_ms_p50, ttft_ms_p95, ttft_n, e2e_ms_mean,
              worker_id, llama_cpp_build, engine, raw_json_path, created_at)
           VALUES (${Array.from({ length: 92 }, () => "?").join(", ")})`
        );
        // An explicit check on the unique key rather than INSERT OR IGNORE,
        // which would also swallow NOT NULL/CHECK failures on a bad row.
        const resultExists = database.prepare(
          `SELECT 1 FROM results WHERE run_id = ? AND idx = ? AND test_type = ?
             AND COALESCE(n_depth, 0) = ? AND COALESCE(concurrency, 1) = ?`
        );
        // Up to two rows for one idx (a pp row and a tg row from the same
        // benchmark process) -- distinguished by test_type, see
        // worker/src/jobs/sweepItem.ts's runSweepItem/runSweepItemViaServer.
        for (const resultInput of input.results) {
          const row = buildResultRow(runId, run.model_id, idx, resultInput);
          if (resultExists.get(runId, idx, row.test_type, row.n_depth ?? 0, row.concurrency ?? 1)) continue;
          // §0.2/§0.8 -- one engine derivation feeds both the stored column
          // and the config hash, so twins can never disagree on engine.
          const engine = deriveEngineForResult(row, run);
          // §0.8 -- server and worker agree via the one shared function; the
          // server (re)computes here so a version-skewed worker that never
          // heard of config_hash still gets joinable rows.
          const hash = configHash(configHashInputFromResult(row, resultInput, engine));
          insertResult.run(
            row.id,
            row.run_id,
            runUserId,
            row.idx,
            row.model_id,
            row.test_type,
            row.n_prompt,
            row.n_gen,
            row.n_depth ?? 0,
            row.n_threads,
            row.n_gpu_layers,
            row.batch_size,
            row.ubatch_size,
            row.cache_type_k,
            row.cache_type_v,
            row.flash_attn,
            row.mtp,
            row.n_gpu_layers_draft,
            row.n_cpu_moe,
            row.avg_tps,
            row.stddev_tps,
            row.ram_peak_mib,
            row.vram_peak_mib,
            row.ram_avg_mib,
            row.vram_avg_mib,
            row.ram_free_before_mib,
            row.vram_free_before_mib,
            row.system_memory_total_mb,
            row.gpu_memory_total_mb,
            row.gpu_memory_total_accuracy,
            row.gpu_memory_total_source,
            row.gpu_memory_free_start_accuracy,
            row.gpu_memory_free_start_source,
            row.gpu_memory_model_avg_accuracy,
            row.gpu_memory_model_avg_source,
            row.gpu_memory_model_peak_accuracy,
            row.gpu_memory_model_peak_source,
            row.gpu_memory_used_avg_mib,
            row.gpu_memory_used_peak_mib,
            row.gpu_memory_used_avg_accuracy,
            row.gpu_memory_used_avg_source,
            row.gpu_memory_used_peak_accuracy,
            row.gpu_memory_used_peak_source,
            row.gpu_memory_process_avg_mib,
            row.gpu_memory_process_peak_mib,
            row.gpu_memory_process_avg_accuracy,
            row.gpu_memory_process_avg_source,
            row.gpu_memory_process_peak_accuracy,
            row.gpu_memory_process_peak_source,
            row.ram_total_used_avg_mib,
            row.ram_total_used_peak_mib,
            row.gpu_memory_shared_peak_mib ?? null,
            row.gpu_memory_host_pinned_mib ?? null,
            row.gpu_memory_cpu_mapped_mib ?? null,
            row.gpu_layers_loaded,
            row.total_model_layers,
            row.gpu_layers_loaded_draft ?? null,
            row.total_model_layers_draft ?? null,
            row.gpu_layers_resident_est ?? null,
            row.gpu_layers_resident_est_draft ?? null,
            row.sample_count ?? null,
            row.suspect_count ?? null,
            row.suspect_samples ? JSON.stringify(row.suspect_samples) : null,
            row.repeat_samples ? JSON.stringify(row.repeat_samples) : null,
            row.clean_samples ? JSON.stringify(row.clean_samples) : null,
            row.repeats_requested ?? null,
            row.repeats_complete == null ? null : row.repeats_complete ? 1 : 0,
            row.stats_mismatch == null ? null : row.stats_mismatch ? 1 : 0,
            row.worker_avg_tps ?? null,
            row.worker_stddev_tps ?? null,
            row.spec_drafted ?? null,
            row.spec_accepted ?? null,
            row.method_version ?? null,
            row.prompt_offset ?? null,
            row.spec_type ?? null,
            row.spec_n_max ?? null,
            row.spec_n_min ?? null,
            hash,
            row.concurrency ?? null,
            row.gpu_temp_c_max ?? null,
            row.gpu_clock_mhz_min ?? null,
            row.gpu_clock_samples ? JSON.stringify(row.gpu_clock_samples) : null,
            row.cpu_isa ?? null,
            row.ttft_ms_p50 ?? null,
            row.ttft_ms_p95 ?? null,
            row.ttft_n ?? null,
            row.e2e_ms_mean ?? null,
            run.worker_id ?? null,
            run.llama_cpp_build ?? null,
            engine,
            null,
            row.created_at
          );
          markSpeedupStatuses(database, row.id, hash, engine, resultInput.wall_clock_fallback === true);
        }
      }

      // Tier-2 backend_device_name upgrade (see shared/types.ts's
      // Test.backend_device_name) -- a plain UPDATE, not COALESCE: the Tier-1
      // fallback is always written first at trigger time (createTest,
      // routes/tests/resolveBuild.ts's resolveBuildForRun), strictly before any item can
      // go terminal, so this write is always the intended upgrade, never a
      // downgrade.
      if (input.backend_device_name) {
        database.prepare(`UPDATE runs SET backend_device_name = ? WHERE id = ?`).run(input.backend_device_name, runId);
      }

      // A run that already finished (stopped, reconciled) keeps its outcome:
      // this late report still records the item and its results above, but
      // re-finalizing would rewrite completed_at and relabel the stop
      // (audit 2026-10-18 A2, the rest of N17).
      const runStatus = (database.prepare(`SELECT status FROM runs WHERE id = ?`).get(runId) as { status: string }).status;
      if (runStatus !== "running" && runStatus !== "scheduled") return;
      if (this.countUnfinishedItems(runId) === 0) {
        this.finalizeTest(runId, now);
      }
    });
    tx();

    return testRepo.getTest(undefined, runId);
  },

  // Runs left running/scheduled with no job left to finish them: every job of
  // theirs reached a terminal state (or was pruned) more than `graceMs` ago, yet an item never
  // got its terminal report (lost after the worker's retries, or -- before the
  // tick guard -- reverted by a late tick). Without this they show "running"
  // forever and hold one of the owner's active-run slots (audit 2026-10-18
  // A2). The grace covers the gap between an install_build finishing and its
  // benchmark job being claimed (that job is pending, so the run is skipped
  // anyway) and a worker whose last item reports were still retrying.
  listOrphanedActiveTests(graceMs: number, now = Date.now()): string[] {
    return (
      getDb()
        .prepare(
          `SELECT r.id FROM runs r
           WHERE r.status IN ('running','scheduled')
             AND NOT EXISTS (SELECT 1 FROM worker_jobs j WHERE j.run_id = r.id AND j.status IN ('pending','claimed'))
             -- No jobs left at all (terminal ones are pruned after 7 days):
             -- the run's own start time stands in.
             AND COALESCE(
                   (SELECT MAX(COALESCE(j.completed_at, j.claimed_at, j.created_at)) FROM worker_jobs j WHERE j.run_id = r.id),
                   r.started_at
                 ) < ?`
        )
        .all(now - graceMs) as { id: string }[]
    ).map((r) => r.id);
  },

  countUnfinishedItems(runId: string): number {
    const row = getDb()
      .prepare(
        `SELECT COUNT(*) as n FROM run_items
         WHERE run_id = ? AND status NOT IN ('done','failed','failed_oom','failed_unsupported','failed_timeout','cancelled','skipped')`
      )
      .get(runId) as { n: number };
    return row.n;
  },

  // Derives the run's overall status from its items' final statuses. Only
  // meaningful once countUnfinishedItems(runId) === 0 -- callers are
  // responsible for that check (recordTestItemTerminal does it after every
  // terminal write; failAllTestItems calls it directly since it just made
  // that true itself).
  //
  // cancelReason distinguishes *why* items ended up 'cancelled': omitted
  // (the default) means a genuine per-item user stop (worker/src/jobs/sweep.ts's
  // job.stopped branch, reported one item at a time through the normal
  // recordTestItemTerminal path) -- "stopped by user" is accurate there.
  // reconcileStaleTest passes an explicit reason instead, since its
  // 'cancelled' items were never actually confirmed stopped by anyone --
  // the DB just lost track of a run the worker itself had already moved on
  // from (its own terminal report may have been rejected or never arrived).
  // Labelling that "stopped by user" too would be a lie the user has no way
  // to tell apart from a real stop.
  finalizeTest(runId: string, completedAt: number = Date.now(), cancelReason?: string): void {
    const counts = getDb()
      .prepare(
        `SELECT
           SUM(CASE WHEN status = 'done' THEN 1 ELSE 0 END) as done,
           SUM(CASE WHEN status = 'skipped' THEN 1 ELSE 0 END) as skipped,
           SUM(CASE WHEN status = 'failed_oom' THEN 1 ELSE 0 END) as oom,
           SUM(CASE WHEN status = 'failed_timeout' THEN 1 ELSE 0 END) as timeout,
           SUM(CASE WHEN status = 'cancelled' THEN 1 ELSE 0 END) as cancelled,
           COUNT(*) as total
         FROM run_items WHERE run_id = ?`
      )
      .get(runId) as { done: number; skipped: number; oom: number; timeout: number; cancelled: number; total: number };

    let status: TestStatus;
    let error: string | null = null;
    if (counts.cancelled > 0) {
      // A genuine user stop always reads "cancelled" regardless of how much
      // finished first -- that's the outcome the user asked for. An
      // unconfirmed/reconciled stop (cancelReason set) is different: if some
      // combinations *did* complete and are saved, "partial" reflects that
      // there's real, usable data here rather than implying the whole run
      // is worthless.
      status = cancelReason && counts.done > 0 ? "partial" : "cancelled";
      const reason = cancelReason ?? "stopped by user";
      error = `${reason} after ${counts.done} of ${counts.total} test${counts.total === 1 ? "" : "s"} completed`;
    } else if (counts.total === 0 || (counts.done === 0 && counts.skipped === 0)) {
      status = "failed";
    } else if (counts.done + counts.skipped === counts.total) {
      status = "done";
      if (counts.skipped > 0) {
        error = `${counts.skipped} of ${counts.total} test${counts.total === 1 ? "" : "s"} skipped`;
      }
    } else {
      status = "partial";
    }

    // Guards on counts.cancelled (not status) -- a reconciled run with some
    // completions now reads status "partial" too (see above), but its error
    // was already set from cancelReason and must not be overwritten with a
    // "tests failed" message; nothing here was a bench failure.
    if (counts.cancelled === 0) {
      const failedCount = counts.total - counts.done - counts.skipped;
      if (failedCount > 0) {
        error = `${failedCount} of ${counts.total} test${counts.total === 1 ? "" : "s"} failed`;
        const reasons = [counts.oom > 0 ? `${counts.oom} OOM` : null, counts.timeout > 0 ? `${counts.timeout} timed out` : null].filter(
          Boolean
        );
        if (reasons.length > 0) error += ` (${reasons.join(", ")})`;
        if (counts.skipped > 0) error += `, ${counts.skipped} skipped`;
      }
    }

    getDb()
      .prepare(`UPDATE runs SET status = ?, error = ?, completed_at = ? WHERE id = ?`)
      .run(status, error, completedAt, runId);
  },

  // Used when the worker rejects a trigger or is unreachable -- the run's
  // items already exist (created up front, see routes/tests.ts) but nothing
  // ever ran, so mark all of them failed rather than leaving a permanently
  // "queued" list for a run that never started.
  // userId is an ownership check, not a value written anywhere here -- a run
  // whose items are all still pre-existing rows already carries its own
  // user_id from createTestItems; this just refuses to act on a run the
  // caller doesn't own (undefined = system context, no check -- see this
  // section's own header comment above listTests in tests.ts).
  failAllTestItems(userId: string | undefined, runId: string, error: string): void {
    if (!testRepo.getTest(userId, runId)) return;
    const database = getDb();
    const now = Date.now();
    const tx = database.transaction(() => {
      database
        .prepare(
          `UPDATE run_items SET status = 'failed', error = ?, completed_at = ?
           WHERE run_id = ? AND status NOT IN ('done','failed','failed_oom','failed_unsupported','failed_timeout','cancelled','skipped')`
        )
        .run(error, now, runId);
      this.finalizeTest(runId, now);
    });
    tx();
  },

  // Marks a run's still-unfinished items 'cancelled' (not 'failed' --
  // nothing here indicates an actual bench failure, just that the worker
  // isn't tracking this run anymore) and finalizes it. `note` is both the
  // per-item error text and finalizeTest's cancelReason, so the run-level
  // message stays honest about this being an unconfirmed/lost run, not a
  // genuine user stop (see finalizeTest's own doc comment).
  // Called from system contexts with no user in scope (the reaper, and the
  // browser-facing /stop route) for a run this server genuinely lost track
  // of or the user asked to stop -- NOT for a worker's own job-completion
  // failure report, which has a real reported reason and belongs on
  // reportJobFailure below instead (see that function's own doc comment for
  // why conflating the two mislabels a genuine error as "cancelled").
  reconcileStaleTest(userId: string | undefined, runId: string, note: string): Test | undefined {
    const existing = testRepo.getTest(userId, runId);
    if (!existing) return undefined;
    // Already finished: nothing is unfinished to cancel, and re-finalizing
    // would rewrite completed_at and relabel a real stop (audit N17).
    if (isFinishedTest(existing)) return existing;
    const database = getDb();
    const now = Date.now();
    const tx = database.transaction(() => {
      database
        .prepare(
          `UPDATE run_items SET status = 'cancelled', error = ?, completed_at = ?
           WHERE run_id = ? AND status NOT IN ('done','failed','failed_oom','failed_unsupported','failed_timeout','cancelled','skipped')`
        )
        .run(note, now, runId);
      this.finalizeTest(runId, now, note);
    });
    tx();
    return testRepo.getTest(userId, runId);
  },

  // A worker's own job-completion report of `ok: false` -- unlike
  // reconcileStaleTest above, this is a CONFIRMED failure with a real reason
  // the worker gave us (e.g. the terminal-result POST itself came back 500,
  // or install_build genuinely failed), not a case of the server losing
  // track of a run. Marks unfinished items 'failed' (never 'cancelled' --
  // "cancelled" reads as "stopped by user, or lost with nothing completed"
  // everywhere else in this app, per Tests.tsx's own column description,
  // which is actively misleading for a run that failed with a real,
  // reported error) so finalizeTest's ordinary done/failed accounting lands
  // on "failed" (nothing completed) or "partial" (something did) instead.
  // finalizeTest's own error message is then a generic "N of M tests failed"
  // summary; overwritten here with the worker's actual reported text so the
  // run-level line stays specific instead of vague.
  reportJobFailure(userId: string | undefined, runId: string, note: string): Test | undefined {
    const existing = testRepo.getTest(userId, runId);
    if (!existing) return undefined;
    // A job that fails after its run already finished (e.g. every item
    // reported, then something after that broke) must not overwrite the
    // finished run's outcome (audit N17/N5).
    if (isFinishedTest(existing)) return existing;
    const database = getDb();
    const now = Date.now();
    const tx = database.transaction(() => {
      database
        .prepare(
          `UPDATE run_items SET status = 'failed', error = ?, completed_at = ?
           WHERE run_id = ? AND status NOT IN ('done','failed','failed_oom','failed_unsupported','failed_timeout','cancelled','skipped')`
        )
        .run(note, now, runId);
      this.finalizeTest(runId, now);
      database.prepare(`UPDATE runs SET error = ? WHERE id = ?`).run(note, runId);
    });
    tx();
    return testRepo.getTest(userId, runId);
  },
};
