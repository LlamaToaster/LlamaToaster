// The loads a context test made.

import { v4 as uuid } from "uuid";
import { getDb } from "../migrate.js";
import type { ProbeAttemptReport } from "../../../../../shared/types.js";

export interface ProbeAttemptsInput {
  run_id: string;
  worker_id: string;
  model_id: string;
  attempts: ProbeAttemptReport[];
}

// SQLite has no boolean: ok/oom/spill come back as 0/1 and callers coerce.
export interface ProbeAttemptRow {
  id: string;
  run_id: string;
  worker_id: string;
  model_id: string;
  seq: number;
  candidate_ctx: number;
  ngl: number | null;
  ok: number;
  oom: number;
  spill: number;
  vram_needed_mib: number | null;
  vram_free_mib: number | null;
  vram_peak_mib: number | null;
  ram_needed_mib: number | null;
  ram_free_mib: number | null;
  ram_peak_mib: number | null;
  vram_process_peak_mib: number | null;
  ram_total_peak_mib: number | null;
  vram_shared_peak_mib: number | null;
  gen_tps: number | null;
  error: string | null;
  created_at: number;
  reused_from_run_id: string | null;
  vram_discrepancy: number | null;
  gpu_layers_resident_est: number | null;
  gpu_layers_resident_exact: number | null;
  pp_tps: number | null;
  ttft_ms: number | null;
  prefill_cliff: number | null;
  host_backed_method: string | null;
  host_backed_slope: number | null;
  kv_host_backed_frac: number | null;
  vram_shared_total_peak_mib: number | null;
  vram_claimed_peak_mib: number | null;
  gpu_buffers_mib: number | null;
  gpu_in_system_ram_mib: number | null;
  gpu_spill_jitter_mib: number | null;
  host_backed_fail: string | null;
  list_devices_free_mib: number | null;
  load_kind: string | null;
  spill_ready_mib: number | null;
  spill_ready_jitter_mib: number | null;
  spill_work_mib: number | null;
  spill_work_jitter_mib: number | null;
  ladder_ngl_max: number | null;
  ladder_max_ctx: number | null;
  claim_fits_free: number | null;
  spill_method: string | null;
  spill_shared_growth_mib: number | null;
  spill_unlanded_growth_mib: number | null;
  gpu_host_pinned_mib: number | null;
  gpu_cpu_mapped_mib: number | null;
}

// N2 -- the ladder behind a verified ceiling. Replace-whole-run rather than
// per-row upsert: a worker retry re-runs the WHOLE ladder, so its second
// report is the truth and the first one's rungs never happened.
export const probeAttemptsRepo = {
  replaceForTest(input: ProbeAttemptsInput): number {
    const database = getDb();
    const now = Date.now();
    const tx = database.transaction(() => {
      database.prepare(`DELETE FROM probe_attempts WHERE run_id = ?`).run(input.run_id);
      const insert = database.prepare(
        `INSERT INTO probe_attempts
           (id, run_id, worker_id, model_id, seq, candidate_ctx, ngl,
            ok, oom, spill, vram_needed_mib, vram_free_mib, vram_peak_mib,
            ram_needed_mib, ram_free_mib, ram_peak_mib, vram_process_peak_mib, ram_total_peak_mib,
            vram_shared_peak_mib, gen_tps, error, created_at,
            reused_from_run_id, vram_discrepancy, gpu_layers_resident_est, gpu_layers_resident_exact,
            pp_tps, ttft_ms, prefill_cliff, host_backed_method, host_backed_slope, kv_host_backed_frac,
            vram_shared_total_peak_mib, vram_claimed_peak_mib, gpu_buffers_mib, gpu_in_system_ram_mib,
            gpu_spill_jitter_mib, host_backed_fail, list_devices_free_mib, load_kind, spill_ready_mib,
            spill_ready_jitter_mib, spill_work_mib, spill_work_jitter_mib, ladder_ngl_max, ladder_max_ctx, claim_fits_free,
            spill_method, spill_shared_growth_mib, spill_unlanded_growth_mib, gpu_host_pinned_mib, gpu_cpu_mapped_mib)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
      );
      input.attempts.forEach((a, seq) => {
        insert.run(
          uuid(),
          input.run_id,
          input.worker_id,
          input.model_id,
          seq,
          a.candidate_ctx,
          a.ngl ?? null,
          a.ok ? 1 : 0,
          a.oom ? 1 : 0,
          a.spill ? 1 : 0,
          a.vram_needed_mib ?? null,
          a.vram_free_mib ?? null,
          a.vram_peak_mib ?? null,
          a.ram_needed_mib ?? null,
          a.ram_free_mib ?? null,
          a.ram_peak_mib ?? null,
          a.vram_process_peak_mib ?? null,
          a.ram_total_peak_mib ?? null,
          a.vram_shared_peak_mib ?? null,
          a.gen_tps ?? null,
          a.error ?? null,
          now,
          a.reused_from_run_id ?? null,
          a.vram_discrepancy === undefined ? null : a.vram_discrepancy ? 1 : 0,
          a.gpu_layers_resident_est ?? null,
          a.gpu_layers_resident_exact === undefined ? null : a.gpu_layers_resident_exact ? 1 : 0,
          a.pp_tps ?? null,
          a.ttft_ms ?? null,
          a.prefill_cliff === undefined ? null : a.prefill_cliff ? 1 : 0,
          a.host_backed_method ?? null,
          a.host_backed_slope ?? null,
          a.kv_host_backed_frac ?? null,
          a.vram_shared_total_peak_mib ?? null,
          a.vram_claimed_peak_mib ?? null,
          a.gpu_buffers_mib ?? null,
          a.gpu_in_system_ram_mib ?? null,
          a.gpu_spill_jitter_mib ?? null,
          a.host_backed_fail ?? null,
          a.list_devices_free_mib ?? null,
          a.load_kind ?? null,
          a.spill_ready_mib ?? null,
          a.spill_ready_jitter_mib ?? null,
          a.spill_work_mib ?? null,
          a.spill_work_jitter_mib ?? null,
          a.ladder_ngl_max ?? null,
          a.ladder_max_ctx ?? null,
          a.claim_fits_free == null ? null : a.claim_fits_free ? 1 : 0,
          a.spill_method ?? null,
          a.spill_shared_growth_mib ?? null,
          a.spill_unlanded_growth_mib ?? null,
          a.gpu_host_pinned_mib ?? null,
          a.gpu_cpu_mapped_mib ?? null
        );
      });
    });
    tx();
    return input.attempts.length;
  },

  listForTest(runId: string): ProbeAttemptRow[] {
    return getDb()
      .prepare(`SELECT * FROM probe_attempts WHERE run_id = ? ORDER BY seq ASC`)
      .all(runId) as ProbeAttemptRow[];
  },

  // N2 live progress -- posted once per rung AS it happens (see
  // POST /api/tests/:id/probe-attempt), unlike replaceForTest above which
  // only ever lands once, at the very end of the ladder. Upserts through
  // the same UNIQUE(run_id, seq) key replaceForTest's own comment relies on
  // for retry-safety, so a worker retry that re-sends an earlier seq
  // overwrites it rather than duplicating -- and the final replaceForTest
  // call, which still runs unchanged, harmlessly replaces these same rows
  // with identical final data.
  upsertOne(input: {
    run_id: string;
    worker_id: string;
    model_id: string;
    seq: number;
    attempt: ProbeAttemptReport;
  }): void {
    const a = input.attempt;
    getDb()
      .prepare(
        `INSERT INTO probe_attempts
           (id, run_id, worker_id, model_id, seq, candidate_ctx, ngl,
            ok, oom, spill, vram_needed_mib, vram_free_mib, vram_peak_mib,
            ram_needed_mib, ram_free_mib, ram_peak_mib, vram_process_peak_mib, ram_total_peak_mib,
            vram_shared_peak_mib, gen_tps, error, created_at,
            reused_from_run_id, vram_discrepancy, gpu_layers_resident_est, gpu_layers_resident_exact,
            pp_tps, ttft_ms, prefill_cliff, host_backed_method, host_backed_slope, kv_host_backed_frac,
            vram_shared_total_peak_mib, vram_claimed_peak_mib, gpu_buffers_mib, gpu_in_system_ram_mib,
            gpu_spill_jitter_mib, host_backed_fail, list_devices_free_mib, load_kind, spill_ready_mib,
            spill_ready_jitter_mib, spill_work_mib, spill_work_jitter_mib, ladder_ngl_max, ladder_max_ctx, claim_fits_free,
            spill_method, spill_shared_growth_mib, spill_unlanded_growth_mib, gpu_host_pinned_mib, gpu_cpu_mapped_mib)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
         ON CONFLICT(run_id, seq) DO UPDATE SET
           candidate_ctx = excluded.candidate_ctx,
           ngl = excluded.ngl,
           ok = excluded.ok,
           oom = excluded.oom,
           spill = excluded.spill,
           vram_needed_mib = excluded.vram_needed_mib,
           vram_free_mib = excluded.vram_free_mib,
           vram_peak_mib = excluded.vram_peak_mib,
           ram_needed_mib = excluded.ram_needed_mib,
           ram_free_mib = excluded.ram_free_mib,
           ram_peak_mib = excluded.ram_peak_mib,
           vram_process_peak_mib = excluded.vram_process_peak_mib,
           ram_total_peak_mib = excluded.ram_total_peak_mib,
           vram_shared_peak_mib = excluded.vram_shared_peak_mib,
           gen_tps = excluded.gen_tps,
           error = excluded.error,
           created_at = excluded.created_at,
           reused_from_run_id = excluded.reused_from_run_id,
           vram_discrepancy = excluded.vram_discrepancy,
           gpu_layers_resident_est = excluded.gpu_layers_resident_est,
           gpu_layers_resident_exact = excluded.gpu_layers_resident_exact,
           pp_tps = excluded.pp_tps,
           ttft_ms = excluded.ttft_ms,
           prefill_cliff = excluded.prefill_cliff,
           host_backed_method = excluded.host_backed_method,
           host_backed_slope = excluded.host_backed_slope,
           kv_host_backed_frac = excluded.kv_host_backed_frac,
           vram_shared_total_peak_mib = excluded.vram_shared_total_peak_mib,
           vram_claimed_peak_mib = excluded.vram_claimed_peak_mib,
           gpu_buffers_mib = excluded.gpu_buffers_mib,
           gpu_in_system_ram_mib = excluded.gpu_in_system_ram_mib,
           gpu_spill_jitter_mib = excluded.gpu_spill_jitter_mib,
           host_backed_fail = excluded.host_backed_fail,
           list_devices_free_mib = excluded.list_devices_free_mib,
           load_kind = excluded.load_kind,
           spill_ready_mib = excluded.spill_ready_mib,
           spill_ready_jitter_mib = excluded.spill_ready_jitter_mib,
           spill_work_mib = excluded.spill_work_mib,
           spill_work_jitter_mib = excluded.spill_work_jitter_mib,
           ladder_ngl_max = excluded.ladder_ngl_max,
           ladder_max_ctx = excluded.ladder_max_ctx,
           claim_fits_free = excluded.claim_fits_free,
           spill_method = excluded.spill_method,
           spill_shared_growth_mib = excluded.spill_shared_growth_mib,
           spill_unlanded_growth_mib = excluded.spill_unlanded_growth_mib,
           gpu_host_pinned_mib = excluded.gpu_host_pinned_mib,
           gpu_cpu_mapped_mib = excluded.gpu_cpu_mapped_mib`
      )
      .run(
        uuid(),
        input.run_id,
        input.worker_id,
        input.model_id,
        input.seq,
        a.candidate_ctx,
        a.ngl ?? null,
        a.ok ? 1 : 0,
        a.oom ? 1 : 0,
        a.spill ? 1 : 0,
        a.vram_needed_mib ?? null,
        a.vram_free_mib ?? null,
        a.vram_peak_mib ?? null,
        a.ram_needed_mib ?? null,
        a.ram_free_mib ?? null,
        a.ram_peak_mib ?? null,
        a.vram_process_peak_mib ?? null,
        a.ram_total_peak_mib ?? null,
        a.vram_shared_peak_mib ?? null,
        a.gen_tps ?? null,
        a.error ?? null,
        Date.now(),
        a.reused_from_run_id ?? null,
        a.vram_discrepancy === undefined ? null : a.vram_discrepancy ? 1 : 0,
        a.gpu_layers_resident_est ?? null,
        a.gpu_layers_resident_exact === undefined ? null : a.gpu_layers_resident_exact ? 1 : 0,
        a.pp_tps ?? null,
        a.ttft_ms ?? null,
        a.prefill_cliff === undefined ? null : a.prefill_cliff ? 1 : 0,
        a.host_backed_method ?? null,
        a.host_backed_slope ?? null,
        a.kv_host_backed_frac ?? null,
        a.vram_shared_total_peak_mib ?? null,
        a.vram_claimed_peak_mib ?? null,
        a.gpu_buffers_mib ?? null,
        a.gpu_in_system_ram_mib ?? null,
        a.gpu_spill_jitter_mib ?? null,
        a.host_backed_fail ?? null,
        a.list_devices_free_mib ?? null,
        a.load_kind ?? null,
        a.spill_ready_mib ?? null,
        a.spill_ready_jitter_mib ?? null,
        a.spill_work_mib ?? null,
        a.spill_work_jitter_mib ?? null,
        a.ladder_ngl_max ?? null,
        a.ladder_max_ctx ?? null,
        a.claim_fits_free == null ? null : a.claim_fits_free ? 1 : 0,
          a.spill_method ?? null,
          a.spill_shared_growth_mib ?? null,
          a.spill_unlanded_growth_mib ?? null,
          a.gpu_host_pinned_mib ?? null,
          a.gpu_cpu_mapped_mib ?? null
      );
  },
};
