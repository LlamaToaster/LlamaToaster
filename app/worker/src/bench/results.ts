// Turns llama-bench's JSON into result rows.

import type { IngestResultInput } from "../../../../shared/types.js";
import { deriveTestType } from "../../../../shared/sweep.js";
import { llamaBenchSampleRates } from "../../../../shared/rowStats.js";

interface LlamaBenchEntry {
  build_commit?: string;
  model_filename?: string;
  model_path?: string;
  model_type?: string;
  n_batch?: number;
  n_ubatch?: number;
  n_threads?: number;
  n_gpu_layers?: number;
  n_prompt?: number;
  n_gen?: number;
  // llama-bench's JSON output names these type_k/type_v, not cache_type_k/v.
  type_k?: string;
  type_v?: string;
  flash_attn?: string | number;
  avg_ts?: number;
  stddev_ts?: number;
  // Exact device-name strings llama-bench itself reports -- confirmed live
  // always present, no flags needed (e.g. gpu_info: "AMD Radeon RX 6600 XT",
  // cpu_info: "AMD Ryzen 5 5600X 6-Core Processor"). See BenchResult's own
  // doc comment for how these get used.
  gpu_info?: string;
  cpu_info?: string;
  [key: string]: unknown;
}

export interface ParsedLlamaBench {
  results: IngestResultInput[];
  gpu_info?: string;
  cpu_info?: string;
}

export function parseLlamaBench(stdout: string, nCpuMoe: number, repeats?: number): ParsedLlamaBench {
  const arr = extractJsonArray(stdout);
  if (!Array.isArray(arr)) {
    throw new Error("llama-bench did not emit a JSON array");
  }
  const results = arr.map((entry: LlamaBenchEntry) => {
    const nPrompt = entry.n_prompt ?? 0;
    const nGen = entry.n_gen ?? 0;
    const samples = llamaBenchSampleRates(nPrompt, nGen, entry.samples_ns);
    return {
      test_type: deriveTestType(nPrompt, nGen),
      n_prompt: nPrompt,
      n_gen: nGen,
      n_threads: Number(entry.n_threads ?? 0),
      n_gpu_layers: entry.n_gpu_layers ?? 0,
      batch_size: entry.n_batch ?? 0,
      ubatch_size: entry.n_ubatch ?? 0,
      cache_type_k: String(entry.type_k ?? "f16"),
      cache_type_v: String(entry.type_v ?? "f16"),
      flash_attn: String(entry.flash_attn ?? "off"),
      // Always "off" here -- this whole path only ever runs for mtp:"off"
      // sweep items (an "on" item takes app/worker/src/serverBench.ts's
      // llama-server path instead, see app/worker/src/jobs/sweep.ts's per-item loop),
      // and llama-bench's own JSON output has no such field to read anyway.
      mtp: "off",
      // llama-bench has no draft-model concept at all -- always 0 here, same
      // reasoning as mtp above.
      n_gpu_layers_draft: 0,
      // Unlike mtp/n_gpu_layers_draft above, this genuinely applies on the
      // llama-bench path too (see buildArgs) -- passed in from the real
      // sweep item by the caller (runBench), not hardcoded.
      n_cpu_moe: nCpuMoe,
      avg_tps: entry.avg_ts ?? 0,
      stddev_tps: entry.stddev_ts ?? 0,
      // Memory/offload fields are filled in by the caller
      // (app/worker/src/jobs/sweepItemResult.ts's finalizeSweepItemResult) from its own
      // MemorySampler/baseline reading and parseOffloadLayers -- llama-bench's
      // JSON output doesn't report any of this itself.
      ram_peak_mib: 0,
      vram_peak_mib: 0,
      ram_avg_mib: 0,
      vram_avg_mib: null,
      ram_free_before_mib: null,
      vram_free_before_mib: null,
      system_memory_total_mb: null,
      gpu_memory_total_mb: null,
      gpu_memory_total_accuracy: "unavailable" as const,
      gpu_memory_total_source: null,
      gpu_memory_free_start_accuracy: "unavailable" as const,
      gpu_memory_free_start_source: null,
      gpu_memory_model_avg_accuracy: "unavailable" as const,
      gpu_memory_model_avg_source: null,
      gpu_memory_model_peak_accuracy: "unavailable" as const,
      gpu_memory_model_peak_source: null,
      gpu_layers_loaded: null,
      total_model_layers: null,
      // Per-repetition rates from llama-bench's own nanosecond timings (see
      // shared/rowStats.ts for why not samples_ts). llama-bench either runs
      // every repetition or fails the process, so these are all clean;
      // absent on a build whose JSON has no samples_ns.
      ...(samples
        ? { clean_samples: samples, repeat_samples: samples, sample_count: samples.length, suspect_count: 0 }
        : {}),
      ...(repeats !== undefined ? { repeats_requested: repeats } : {}),
    };
  });
  // Identical across every entry in one invocation (one process, one model,
  // one GPU) -- any entry's value works, so the first is used unconditionally.
  return { results, gpu_info: arr[0]?.gpu_info, cpu_info: arr[0]?.cpu_info };
}

function extractJsonArray(text: string): any[] | null {
  const trimmed = text.trim();
  try {
    const parsed = JSON.parse(trimmed);
    if (Array.isArray(parsed)) return parsed;
  } catch {
    /* fall through */
  }
  const start = trimmed.indexOf("[");
  const end = trimmed.lastIndexOf("]");
  if (start === -1 || end === -1 || end <= start) return null;
  try {
    const parsed = JSON.parse(trimmed.slice(start, end + 1));
    return Array.isArray(parsed) ? parsed : null;
  } catch {
    return null;
  }
}
