// Before a model is loaded: does what stays in RAM fit there? Weights are held
// with mlock (binary-probe.ts). A model may also carry a lookup table (Qwen4's
// engram, Gemma's per-layer embeddings) as large as the rest of it, of which a
// micro-batch reads a few rows. When the whole table does not fit, llama.cpp is
// told --lazy-mode on and reads those rows from the file.
//
// Measured on b13412: on the integrated-GPU path llama.cpp loads a table of any
// size whole and exits when it does not fit ("unable to allocate Vulkan_Host
// buffer"); it does not switch to lazy by itself. A table that fits is a little
// faster in RAM (Strix Halo, prefill 671 against 647 tok/s), hence not always on.

import { statSync } from "node:fs";
import type { ParsedFitOutput } from "../../../shared/fitParams.js";
import type { GgufInfo } from "../../../shared/gguf.js";
import { BYTES_PER_MIB, estimateKvLayoutMib } from "../../../shared/kvCache.js";
import type { SweepItem } from "../../../shared/sweep.js";
import type { Backend } from "../../../shared/types.js";
import { placeWeightPools, rowTablesMinBytes, VRAM_ESTIMATE_FIXED_OVERHEAD_MIB } from "../../../shared/vramEstimate.js";
import { supportsFlag } from "./binary-probe.js";
import { type HardwareLike, pickGpu } from "./daemon/memory.js";
import { readGgufInfo } from "./gguf.js";

export const LAZY_ARGS: readonly string[] = ["--lazy-mode", "on"];

// Left to the rest of the system beside a locked model.
const RAM_HEADROOM_MIB = 1024;
// llama.cpp's own --lazy-mode auto reads tables over this by row, except on an
// integrated GPU, where it reads none (llama-model-loader.cpp, b13412-b13729).
const LAZY_AUTO_MIN_BYTES = 4 * 1024 ** 3;

export interface FreeMemory {
  ramMib: number | null;
  /** Null when not known, or when the GPU has no memory of its own. */
  vramMib: number | null;
  /** The GPU works in system RAM, or there is none. */
  shared: boolean;
}

export interface LoadPlacement {
  /** Null: llama.cpp decides, and fills the GPU first. */
  gpuLayers: number | null;
  nCpuMoe: number;
  /** Null: not set, so llama.cpp takes the model's own. */
  ctx: number | null;
  cacheTypeK: string;
  cacheTypeV: string;
}

export interface LoadPlan {
  /** The table does not fit whole, and can be read by row instead. */
  lazy: boolean;
  /** False when RAM is too small even so: locking could only fail or swap. */
  weightsFit: boolean;
}

type ModelFacts = Pick<GgufInfo, "n_layer" | "tensor_layer_bytes" | "kv_layout" | "trained_ctx">;

// What llama.cpp shrinks an unset context to before it moves layers off the GPU (--fit-ctx).
const FIT_MIN_CTX = 4096;

/** RAM the load holds, with the table whole or only the rows a micro-batch reads. */
export function hostNeedMib(
  facts: ModelFacts,
  place: LoadPlacement,
  free: FreeMemory,
  wholeTable: boolean
): number | null {
  const n = facts.n_layer;
  const b = facts.tensor_layer_bytes;
  if (n == null || n <= 0 || !b) return null;
  const ngl = place.gpuLayers == null || place.gpuLayers < 0 ? n + 1 : place.gpuLayers;
  const weights = placeWeightPools(b, n, ngl, place.nCpuMoe, wholeTable);
  const ctx = place.ctx ?? (free.shared ? (facts.trained_ctx ?? FIT_MIN_CTX) : FIT_MIN_CTX);
  const kv =
    (facts.kv_layout &&
      estimateKvLayoutMib(facts.kv_layout, {
        tokens: ctx,
        cacheTypeK: place.cacheTypeK,
        cacheTypeV: place.cacheTypeV,
      })) ||
    0;
  const all = (weights.gpuBytes + weights.cpuBytes) / BYTES_PER_MIB + kv + VRAM_ESTIMATE_FIXED_OVERHEAD_MIB;
  if (free.shared) return all;
  // What was asked to stay in RAM, and at least what the card has no room for.
  const asked = weights.cpuBytes / BYTES_PER_MIB + kv * (1 - Math.min(ngl, n) / n);
  return Math.max(asked, free.vramMib != null ? all - free.vramMib : 0);
}

// Gemma 3n's table is read whole whatever the flag (row_tables_lazy is unset).
function canReadByRow(facts: ModelFacts): boolean {
  const b = facts.tensor_layer_bytes;
  return (b?.row_tables ?? 0) > 0 && b?.row_tables_lazy === true;
}

export function planLoad(facts: ModelFacts, place: LoadPlacement, free: FreeMemory): LoadPlan {
  const fits = (whole: boolean) => {
    const need = hostNeedMib(facts, place, free, whole);
    return need == null || free.ramMib == null || need + RAM_HEADROOM_MIB <= free.ramMib;
  };
  const canBeLazy = canReadByRow(facts);
  const lazy = canBeLazy && !fits(true);
  return { lazy, weightsFit: fits(canBeLazy ? !lazy : true) };
}

/** Whether --lazy-mode on changes this load: elsewhere llama.cpp already reads a table this large by row. */
export function lazyChangesLoad(facts: ModelFacts, free: FreeMemory, backend: Backend): boolean {
  if (free.shared && backend !== "metal" && backend !== "cpu") return true;
  return (facts.tensor_layer_bytes?.row_tables ?? 0) <= LAZY_AUTO_MIN_BYTES;
}

/** llama-fit-params counts a lookup table whole whatever --lazy-mode says (b13412).
 * Its answer with the table read by row, when only that fits the free RAM. */
export function fitWithTableByRow(
  parsed: ParsedFitOutput,
  facts: ModelFacts,
  ramMib: number | null,
  unified: boolean
): ParsedFitOutput {
  const host = parsed.chosen?.host?.selfMib ?? parsed.projectedHostMib;
  if (host == null || ramMib == null || !canReadByRow(facts)) return parsed;
  const device = unified
    ? (parsed.chosen?.devices.reduce((sum, d) => sum + (d.selfMib ?? 0), 0) ?? parsed.projectedDeviceMib ?? 0)
    : 0;
  if (host + device + RAM_HEADROOM_MIB <= ramMib) return parsed;
  const b = facts.tensor_layer_bytes!;
  const less = (mib: number) =>
    Math.max(0, Math.round(mib - ((b.row_tables ?? 0) - rowTablesMinBytes(b)) / BYTES_PER_MIB));
  return {
    ...parsed,
    projectedHostMib: parsed.projectedHostMib != null ? less(parsed.projectedHostMib) : parsed.projectedHostMib,
    chosen:
      parsed.chosen?.host?.selfMib != null
        ? { ...parsed.chosen, host: { ...parsed.chosen.host, selfMib: less(parsed.chosen.host.selfMib) } }
        : parsed.chosen,
  };
}

const factsCache = new Map<string, Promise<GgufInfo>>();

/** The file's header facts, read once per file and version. */
export function modelFacts(modelPath: string): Promise<GgufInfo> {
  let key = modelPath;
  try {
    const s = statSync(modelPath);
    key = `${modelPath}:${s.mtimeMs}:${s.size}`;
  } catch {
    return readGgufInfo(modelPath);
  }
  let facts = factsCache.get(key);
  if (!facts) {
    if (factsCache.size >= 16) factsCache.clear();
    facts = readGgufInfo(modelPath).then((info) => ({ ...info, tensor_sizes: null }));
    factsCache.set(key, facts);
  }
  return facts;
}

type FreeBefore = { ram_free_before_mib: number | null; vram_free_before_mib: number | null };

export function freeMemoryFor(hardware: HardwareLike, backend: Backend, before: FreeBefore): FreeMemory {
  const shared = backend === "cpu" || pickGpu(hardware, backend).unified;
  return { ramMib: before.ram_free_before_mib || null, vramMib: shared ? null : before.vram_free_before_mib, shared };
}

export interface TestLoad {
  args: string[];
  /** For the result: a test that read its table from the file is not the same test as one that held it in RAM. */
  note?: string;
}

/** The arguments a test adds to mlock when its model's table does not fit in RAM. */
export async function testLoadArgs(input: {
  binaryPath: string;
  modelPath: string;
  item: Pick<SweepItem, "n_gpu_layers" | "n_cpu_moe" | "cache_type_k" | "cache_type_v">;
  ctx: number;
  backend: Backend;
  hardware: HardwareLike;
  /** Free memory before the load. A function is called only for a model with a table: the reading takes seconds. */
  before: FreeBefore | (() => Promise<FreeBefore>);
}): Promise<TestLoad> {
  const none: TestLoad = { args: [] };
  if (!(await supportsFlag(input.binaryPath, LAZY_ARGS[0]).catch(() => false))) return none;
  const facts = await modelFacts(input.modelPath);
  if (!canReadByRow(facts)) return none;
  const free = freeMemoryFor(
    input.hardware,
    input.backend,
    typeof input.before === "function" ? await input.before() : input.before
  );
  const plan = planLoad(
    facts,
    {
      gpuLayers: input.backend === "cpu" ? 0 : input.item.n_gpu_layers,
      nCpuMoe: input.item.n_cpu_moe,
      ctx: input.ctx,
      cacheTypeK: input.item.cache_type_k,
      cacheTypeV: input.item.cache_type_v,
    },
    free
  );
  if (!plan.lazy) return none;
  const args = [...LAZY_ARGS];
  if (!lazyChangesLoad(facts, free, input.backend)) return { args };
  return {
    args,
    note: "the model's lookup table (n-gram or per-layer embeddings) did not fit in free RAM, so its rows were read from the file (--lazy-mode on)",
  };
}

/** Two notes on one result, either of which may be missing. */
export function joinNotes(...notes: (string | undefined)[]): string | undefined {
  return notes.filter(Boolean).join(" | ") || undefined;
}
