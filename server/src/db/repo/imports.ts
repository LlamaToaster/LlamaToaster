// Rows brought in from an exported bundle.

import { v4 as uuid } from "uuid";
import { getDb } from "../migrate.js";
import type { TestType } from "../../../../shared/types.js";
import { modelRepo } from "./models.js";

// N7 -- a validated bundle row, exactly as shared/exchange.ts hands it over.
export interface ImportedResultRow {
  config_hash: string;
  test_type: TestType;
  n_prompt: number;
  n_gen: number;
  n_depth: number;
  n_threads: number;
  n_gpu_layers: number;
  batch_size: number;
  ubatch_size: number;
  cache_type_k: string;
  cache_type_v: string;
  flash_attn: string;
  mtp: string;
  n_gpu_layers_draft: number;
  n_cpu_moe: number;
  engine: string | null;
  concurrency: number | null;
  method_version: number | null;
  avg_tps: number;
  stddev_tps: number;
  sample_count: number | null;
  suspect_count: number | null;
  vram_peak_mib: number | null;
  ram_peak_mib: number;
  ttft_ms_p50: number | null;
  ttft_ms_p95: number | null;
  ttft_n: number | null;
  e2e_ms_mean: number | null;
  gpu_temp_c_max: number | null;
  gpu_clock_mhz_min: number | null;
  created_at: number;
}

export const importRepo = {
  // Whether an import claiming this hash attaches to the existing catalog row
  // (true) or gets its own stand-in (false).
  importLinksToCatalogRow(userId: string | undefined, claimed: string | null): boolean {
    return !!claimed && !!modelRepo.getModel(claimed) && modelRepo.isModelVisibleTo(userId, claimed);
  },

  // N7 -- write an imported bundle's rows. They land on a synthetic run
  // badged `imported`, and every row carries its bundle id so it can be shown
  // as imported everywhere and kept out of local profile scoring unless the
  // importer opted in for that bundle.
  importBundleRows(
    userId: string | undefined,
    input: {
      bundleId: string;
      optIn: boolean;
      run: {
        id: string;
        kind: string | null;
        model_filename: string;
        model_quant: string | null;
        model_sha256?: string | null;
        llama_cpp_build: string | null;
        config: Record<string, unknown>;
      };
      hardwareClass: { gpu_name: string | null; backend: string | null; vram_class_mib: number | null };
      rows: ImportedResultRow[];
    }
  ): { runId: string } {
    const database = getDb();
    const now = Date.now();
    const runId = uuid();
    // Never overwrite a local model record from an import: link to it when the
    // content hash already exists here, register a minimal stand-in otherwise.
    // The stand-in is keyed by the bundle, never by the bundle's own claimed
    // hash -- that hash is attacker-controlled, and using it as the row id
    // would let an import squat a real file's catalog row. The claim is kept
    // in metadata for display only. Owned by the importer, so it only shows
    // up for them (repo.listModelsVisibleTo).
    const claimed = input.run.model_sha256 ?? null;
    // Only a row the importer can already see: linking to any other would put
    // it on their list, just for naming its hash in a file (audit A11).
    const modelId = this.importLinksToCatalogRow(userId, claimed) ? claimed! : `imported:${input.bundleId}`;
    if (!modelRepo.getModel(modelId)) {
      modelRepo.registerModel({
        id: modelId,
        filename: input.run.model_filename,
        size_bytes: 0,
        source: "local",
        created_by: userId,
        metadata: {
          ...(input.run.model_quant ? { quant: input.run.model_quant } : {}),
          ...(claimed ? { imported_claimed_sha256: claimed } : {}),
        },
      });
    }

    const insertResult = database.prepare(
      `INSERT INTO results
         (id, run_id, user_id, idx, model_id, test_type, n_prompt, n_gen, n_depth, n_threads, n_gpu_layers,
          batch_size, ubatch_size, cache_type_k, cache_type_v, flash_attn, mtp, n_gpu_layers_draft, n_cpu_moe,
          avg_tps, stddev_tps, ram_peak_mib, vram_peak_mib, ram_avg_mib, vram_avg_mib,
          gpu_memory_total_accuracy, gpu_memory_free_start_accuracy,
          gpu_memory_model_avg_accuracy, gpu_memory_model_peak_accuracy,
          sample_count, suspect_count, method_version, config_hash, concurrency,
          gpu_temp_c_max, gpu_clock_mhz_min, ttft_ms_p50, ttft_ms_p95, ttft_n, e2e_ms_mean,
          llama_cpp_build, engine, imported_bundle_id, import_opt_in, created_at)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
    );

    const tx = database.transaction(() => {
      database
        .prepare(
          `INSERT INTO runs (id, root_run_id, kind, user_id, worker_name, worker_id, llama_cpp_build,
                             llama_cpp_backend, backend_device_name, model_id, config, status, error,
                             started_at, completed_at)
           VALUES (?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, 'done', ?, ?, ?)`
        )
        .run(
          runId,
          runId,
          input.run.kind,
          userId ?? null,
          // A point-in-time label, not a machine identity: an imported bundle
          // carries an anonymized hardware CLASS, never a hostname.
          input.hardwareClass.gpu_name ?? "imported",
          input.run.llama_cpp_build,
          input.hardwareClass.backend,
          input.hardwareClass.gpu_name,
          modelId,
          JSON.stringify({ ...input.run.config, imported_bundle_id: input.bundleId }),
          `imported from bundle ${input.bundleId}`,
          now,
          now
        );

      input.rows.forEach((row, idx) => {
        insertResult.run(
          uuid(),
          runId,
          userId ?? null,
          idx,
          modelId,
          row.test_type,
          row.n_prompt,
          row.n_gen,
          row.n_depth,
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
          row.ram_peak_mib,
          row.vram_peak_mib,
          "unavailable",
          "unavailable",
          "unavailable",
          "unavailable",
          row.sample_count,
          row.suspect_count,
          row.method_version,
          // Stored verbatim: it was recomputed from the canonical form at
          // export time and re-verified on the way in.
          row.config_hash,
          row.concurrency,
          row.gpu_temp_c_max,
          row.gpu_clock_mhz_min,
          row.ttft_ms_p50,
          row.ttft_ms_p95,
          row.ttft_n,
          row.e2e_ms_mean,
          input.run.llama_cpp_build,
          row.engine,
          input.bundleId,
          input.optIn ? 1 : 0,
          row.created_at
        );
      });
    });
    tx();
    return { runId };
  },
};
