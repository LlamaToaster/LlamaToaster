// One quant's answer at the chosen context: the app's header-only stand-in for
// llama-fit-params (shared/fitSimulate.ts) for the placement, the app's own
// three-level rule (shared/fitLevel.ts), and the bread grade drawn from it
// (shared/fitGrade.ts, shared/breadMarks.ts) -- the Models page's marks.

import { blockCaches, simulateFit, type FitSimPoint } from "../../shared/fitSimulate";
import { fitLevel, type FitLevel, type FitMemory } from "../../shared/fitLevel";
import { KV_TYPE_UNITS, type FitPoint } from "../../shared/fitParams";
import { FIT_MARKS } from "../../shared/fitLevel";
import { fitGrade, type FitGrade, type FitScale } from "../../shared/fitGrade";
import type { ModelFacts } from "./hfHeader";
import type { TensorLayerBreakdown } from "../../shared/vramEstimate";
import { mtpNote, transformerLayers } from "./layers";
import type { MemoryPicture } from "./hardware";
import type { Settings } from "./settings";

export { FIT_MARKS };

export interface FitAnswer {
  level: FitLevel | null;
  /** Bread grade (shared/fitGrade.ts); null when the check could not finish. */
  grade: FitGrade | null;
  scale: FitScale;
  mark: string;
  /** The verdict alone ("Partial GPU offload"): the detailed tooltip's title. */
  verdict: string;
  /** The verdict + the MTP note: the one-line hover text. */
  headline: string;
  /** The detailed figures as plain lines (the web page; the extension draws `table`). */
  details: string[];
  /** The detailed figures: the model, the context and where the memory goes. */
  table: FitTable | null;
  /** The context actually checked (capped at the model's maximum context). */
  ctx: number;
  ctxCapped: boolean;
  sim: FitSimPoint | null;
}

/** One row of the memory table: a cell per column, null for "—". */
export interface FitRow {
  label: string;
  cells: (number | null)[];
}

/** The detailed tooltip: what the model is, the context checked, and a table
 * whose rows say what the memory is made of and whose columns say where it
 * goes (VRAM / RAM / Total, or one Memory column for a single pool). */
export interface FitTable {
  model: string;
  context: string;
  cols: string[];
  /** Layer and expert counts (none on a single pool). */
  counts: FitRow[];
  /** MiB: weights, KV cache, compute, buffers. */
  memory: FitRow[];
  used: FitRow;
  /** What each device holds; null under Total. */
  limit: FitRow;
  /** More facts under Model and Context: the MTP head, the engram. */
  notes?: [string, string][];
}

const MIB = 1048576;
const UBATCH = 512;
// fitSimulate's host compute buffer beside the mask (its HOST_COMPUTE_MIB).
const HOST_COMPUTE_MIB = 16;

function bytesPerElement(type: string): number {
  return (KV_TYPE_UNITS[type] ?? 64) / 32;
}

/** The device memory the fit may fill and how much of it stays free. */
export interface DeviceBudget {
  freeMib: number;
  marginMib: number;
  /** Why that much stays free, for the tooltip ("" for a plain amount). */
  marginNote: string;
  /** What freeMib is, for the tooltip: the device's whole memory or what it has available. */
  freeLabel: "total" | "available";
  /** System RAM the same way: the base the fit may fill (null: no RAM reading) and what stays free of it. */
  ramFreeMib: number | null;
  ramMarginMib: number;
  ramMarginNote: string;
  ramFreeLabel: "total" | "available";
}

/** RAM in use right now (total minus available). */
export function ramInUseMib(mem: MemoryPicture): number | null {
  return mem.ramTotalMib != null && mem.ramAvailableMib != null
    ? Math.max(0, mem.ramTotalMib - mem.ramAvailableMib)
    : null;
}

/** VRAM in use right now (total minus free): what "keep free: in use now" captures when a check starts. */
export function deviceInUseMib(mem: MemoryPicture): number {
  return Math.max(0, mem.deviceTotalMib - mem.deviceFreeMib);
}

/**
 * "In use now" keeps free what is in use at this moment and fits against the
 * whole device, so the marks follow other apps' usage live, like a context
 * change does. The other modes keep a fixed amount free out
 * of the device's whole memory (8 GB with 1 GB kept free: the model gets 7 GB),
 * so "in use now" is just the same rule with the amount other apps hold.
 *
 * Where the browser can't see what other apps hold (no worker), the total isn't
 * the right base: the user's own "other apps use" figure is already taken off
 * deviceFreeMib, and it stays.
 */
export function deviceBudget(mem: MemoryPicture, s: Settings): DeviceBudget {
  return { ...gpuBudget(mem, s), ...ramBudget(mem, s) };
}

function gpuBudget(mem: MemoryPicture, s: Settings) {
  if (mem.kind === "cpu") return { freeMib: 0, marginMib: 0, marginNote: "", freeLabel: "available" as const };
  if (s.marginMode === "current") {
    return {
      freeMib: mem.deviceTotalMib,
      marginMib: deviceInUseMib(mem),
      marginNote: " (in use now)",
      freeLabel: "total" as const,
    };
  }
  // Unified memory takes the same rule as a card with its own VRAM: a fixed amount kept free of the whole, 0 meaning none.
  if (mem.kind === "unified" || (mem.kind === "vram" && mem.measured))
    return { freeMib: mem.deviceTotalMib, marginMib: s.marginMib, marginNote: "", freeLabel: "total" as const };
  return { freeMib: mem.deviceFreeMib, marginMib: s.marginMib, marginNote: "", freeLabel: "available" as const };
}

/** The Keep free setting that applies to RAM. Unified memory is one pool with
 * one lever (the GPU's), so the same amount stays free of the whole pool too. */
export function ramMarginSetting(mem: MemoryPicture, s: Settings): { mode: Settings["ramMarginMode"]; mib: number } {
  return mem.kind === "unified"
    ? { mode: s.marginMode, mib: s.marginMib }
    : { mode: s.ramMarginMode, mib: s.ramMarginMib };
}

/** RAM follows the GPU's rule: "in use now" keeps free what is in use at this
 * moment; a fixed amount is kept free of the whole RAM. */
function ramBudget(mem: MemoryPicture, s: Settings) {
  const total = mem.ramTotalMib;
  if (total == null) return { ramFreeMib: null, ramMarginMib: 0, ramMarginNote: "", ramFreeLabel: "total" as const };
  const margin = ramMarginSetting(mem, s);
  if (margin.mode === "current") {
    return {
      ramFreeMib: total,
      ramMarginMib: ramInUseMib(mem) ?? 0,
      ramMarginNote: " (in use now)",
      ramFreeLabel: "total" as const,
    };
  }
  return { ramFreeMib: total, ramMarginMib: margin.mib, ramMarginNote: "", ramFreeLabel: "total" as const };
}

/** Which bread scale this machine grades on. */
export function memoryScale(mem: MemoryPicture): FitScale {
  if (mem.kind === "cpu") return "cpu";
  if (mem.kind === "unified") return mem.fastUnified ? "unified" : "ddr";
  return "gpu";
}

/** The GPU works in RAM without a memory map (all but Metal), so llama.cpp loads
 * a lookup table there whole, unless told --lazy-mode on. */
export function loadsTablesWhole(mem: MemoryPicture): boolean {
  return mem.kind === "unified" && !mem.faKvF16;
}

export function evaluateFit(
  facts: ModelFacts,
  mem: MemoryPicture,
  s: Settings,
  budget: DeviceBudget = deviceBudget(mem, s)
): FitAnswer {
  const ctx = facts.trainedCtx && s.ctx > facts.trainedCtx ? facts.trainedCtx : s.ctx;
  const ctxCapped = ctx !== s.ctx;
  const hasDevice = mem.kind !== "cpu";
  const freeMib = hasDevice ? budget.freeMib : 0;
  const marginMib = hasDevice ? budget.marginMib : 0;
  const scale = memoryScale(mem);
  const memory: FitMemory = {
    devices: hasDevice ? [{ name: "gpu", description: "", total_mib: mem.deviceTotalMib, free_mib: freeMib }] : [],
    // What the model may take from RAM: the base less what stays free.
    ram_available_mib: budget.ramFreeMib != null ? Math.max(0, budget.ramFreeMib - budget.ramMarginMib) : null,
    ram_total_mib: mem.ramTotalMib,
    unified: mem.kind === "unified",
  };

  const breakdown = withSeparateTable(facts);
  const noMmap = loadsTablesWhole(mem);

  const at = (c: number, lazyOn = false) => {
    const sim = simulateFit({
      breakdown,
      layout: facts.layout,
      nLayer: facts.nLayer,
      ctx: c,
      freeMib,
      marginMib,
      bytesK: bytesPerElement("f16"),
      bytesV: bytesPerElement("f16"),
      maxTensorMib: mem.maxTensorMib,
      noScaledOnGpu: mem.noScaledOnGpu,
      faKvF16: mem.faKvF16,
      pooledAttention: mem.pooledAttention,
      noMmap,
      lazyOn,
    });
    if (!sim) return null;
    // fit says "doesn't fit" when even no layers on the GPU leave too little
    // device memory (the compute buffer alone can be GBs).
    const deviceShort = hasDevice && sim.layers_gpu === 0 && sim.dev_used_mib > freeMib - marginMib;
    const point = {
      verdict: deviceShort ? "doesnt_fit" : sim.verdict,
      dev_used_mib: sim.dev_used_mib,
      host_used_mib: sim.host_used_mib,
      dev_free_mib: freeMib - sim.dev_used_mib,
    } as FitPoint;
    return { sim, level: fitLevel(point, memory) };
  };

  let first = at(ctx);
  // Too big with the whole table in RAM, but not with its rows read from the file.
  const lazy = noMmap && first?.level === "no_fit" ? at(ctx, true) : null;
  if (lazy != null && lazy.level !== "no_fit") first = lazy;
  // Also a separate table of unknown size: nothing says it would fit whole.
  const needsLazy = noMmap && first?.level !== "no_fit" && !!first?.sim.row_tables_on_ssd;
  if (!first)
    return {
      level: null,
      grade: null,
      scale,
      mark: "⚠️",
      verdict: "The check could not finish",
      headline: "The check could not finish",
      details: [],
      table: null,
      ctx,
      ctxCapped,
      sim: null,
    };
  const { sim, level } = first;

  const grade = fitGrade({ level, point: sim, scale, tableOnDisk: needsLazy });

  const table = fitTable(facts, mem, budget, sim, ctx, freeMib);
  const advice = needsLazy
    ? LAZY_NEEDED
    : grade
      ? pinAdvice(facts, breakdown, mem, sim, memory.ram_available_mib)
      : null;
  if (advice) table.notes = [...(table.notes ?? []), advice];
  const verdict = grade != null ? verdictLabel(scale, grade, sim.row_tables_kind) : "The check could not finish";

  return {
    level,
    grade,
    scale,
    mark: level ? FIT_MARKS[level] : "⚠️",
    verdict,
    // The one-line hover text keeps the layer count of a partial offload (the table has it otherwise).
    headline:
      verdict +
      (needsLazy ? " · add --lazy-mode on" : "") +
      ((scale === "gpu" || scale === "unified") && (grade === 1 || grade === 2) && sim.layers_gpu < sim.layers_total
        ? ` · ${sim.layers_gpu} of ${sim.layers_total} layers`
        : "") +
      mtpNote(facts) +
      (sim.row_tables_external ? ` · ${NEEDS_TABLE}` : ""),
    details: tableLines(table),
    table,
    ctx,
    ctxCapped,
    sim,
  };
}

const NEEDS_TABLE = "Needs a separate n-gram table";

/** The weights with the smallest of the repo's separate tables beside them. */
function withSeparateTable(facts: ModelFacts): TensorLayerBreakdown {
  const table = facts.breakdown.row_tables_external ? facts.tables?.[0] : undefined;
  if (!table) return facts.breakdown;
  return {
    ...facts.breakdown,
    row_tables: table.bytes,
    row_tables_row_bytes: Math.max(...facts.tables!.map((t) => t.rowBytes)),
  };
}

const LAZY_NEEDED: [string, string] = [
  "Add",
  "--lazy-mode on: without it an integrated GPU loads the whole table into RAM",
];
// llama.cpp's --lazy-mode auto reads only tables over this by row (llama-model-loader.cpp).
const LAZY_AUTO_MIN_MIB = 4096;

/**
 * --load-mode mlock, for a model that fits but whose table's growing cache may
 * push weights out of RAM: Qwen4 with its experts in RAM fell from 17.8 to 10.5
 * tokens/s that way, and kept 17.9 with its weights locked. Until RAM holds the
 * whole model file and the table's cache there is something to push out.
 * mlock reads without a memory map, so a table of 4 GiB or less is loaded whole
 * unless --lazy-mode on applies to it. A larger one is read by row either way.
 */
export function pinAdvice(
  facts: Pick<ModelFacts, "totalBytes">,
  b: TensorLayerBreakdown,
  mem: MemoryPicture,
  sim: FitSimPoint,
  ramAvailableMib: number | null
): [string, string] | null {
  if (!sim.row_tables_on_ssd || mem.kind === "unified" || ramAvailableMib == null) return null;
  if (mem.kind === "vram" && sim.layers_gpu === sim.layers_total && sim.overflow_layers === 0) return null;
  const inFile = b.row_tables_external ? 0 : (b.row_tables ?? 0);
  if (ramAvailableMib >= (facts.totalBytes - inFile) / MIB + (sim.row_tables_cache_mib ?? 0)) return null;
  const tableMib = sim.row_tables_file_mib;
  const small = tableMib != null && tableMib <= LAZY_AUTO_MIN_MIB;
  if (small && !b.row_tables_lazy && sim.host_used_mib - (sim.row_tables_mib ?? 0) + tableMib > ramAvailableMib)
    return null;
  return [
    "Tip",
    `--load-mode mlock${b.row_tables_lazy ? " --lazy-mode on" : ""} keeps the weights in RAM as the table's cache grows`,
  ];
}

/** The verdict for a bread grade. */
export function verdictLabel(scale: FitScale, grade: FitGrade, table?: "ple" | "engram"): string {
  if (grade === 0) return "Not enough memory";
  if (grade === 1 && scale !== "gpu")
    return `Fits, but not the whole ${table === "ple" ? "per-layer embeddings" : "n-gram"} table`;
  if (scale === "ddr" || scale === "cpu") return "Fits in memory";
  if (grade === 4) return "Full GPU offload";
  if (grade === 3) return "Full GPU offload · experts in RAM";
  return "Partial GPU offload";
}

/** What the model is: its transformer layers, the output layer, the MTP head. */
function modelLabel(facts: ModelFacts): string {
  const n = transformerLayers(facts);
  return facts.mtpLayers ? `${n} layers + MTP head + output` : `${n} layers + output · no MTP head`;
}

/**
 * Splits the simulated placement into what each device holds. fitSimulate
 * returns per-device totals only (and shared/ is not edited here), so the
 * parts are rebuilt from the same placement: the KV cache of the GPU's blocks
 * sits in VRAM, the rest in RAM; the compute buffer is device memory; RAM also
 * holds the KQ mask and a small host compute buffer. Weights are what remains.
 */
export function fitTable(
  facts: ModelFacts,
  mem: MemoryPicture,
  budget: DeviceBudget,
  sim: FitSimPoint,
  ctx: number,
  deviceLimitMib: number
): FitTable {
  const n = facts.nLayer;
  const onDevice = mem.kind !== "cpu";
  const blocks = onDevice ? Math.max(0, Math.min(n, sim.layers_gpu - 1)) : 0;
  const caches = blockCaches(facts.layout, n, ctx);
  let devKv = 0;
  for (let i = n - blocks; i < n; i++) devKv += caches.bytes[i] / MIB;
  devKv = Math.min(devKv, sim.kv_mib);
  const devCompute = onDevice ? sim.compute_mib : 0;
  const devWeights = Math.max(0, sim.dev_used_mib - devKv - devCompute);
  const hostKv = Math.max(0, sim.kv_mib - devKv);
  const hostBuffers = (facts.layout.no_cache ? 0 : (ctx * UBATCH * 2) / MIB) + HOST_COMPUTE_MIB;
  const rowTables = sim.row_tables_mib ?? 0;
  const hostWeights = Math.max(0, sim.host_used_mib - hostKv - hostBuffers - rowTables);
  const ramLimit = budget.ramFreeMib;
  const notes = tableNotes(facts, sim);
  const tableName = rowTableName(facts.architecture, sim.row_tables_kind);
  const base = {
    model: modelLabel(facts),
    context: `${ctx.toLocaleString("en-US")} tokens`,
    ...(notes.length > 0 ? { notes } : {}),
  };
  // Under 0.05 GB shows as "—".
  const cell = (mib: number) => (mib >= 0.05 * 1024 ? mib : null);
  // An engram read by row lives on the SSD: its own column, beside the memory.
  // With several separate tables to pick from there is no one size to show.
  const ssdMib = sim.row_tables_on_ssd && (facts.tables?.length ?? 1) <= 1 ? (sim.row_tables_file_mib ?? 0) : 0;
  const withSsd = (t: FitTable): FitTable => {
    if (!ssdMib) return t;
    const add = (r: FitRow, v: number | null): FitRow => ({ ...r, cells: [...r.cells, v] });
    return {
      ...t,
      cols: [...t.cols, "SSD"],
      counts: t.counts.map((r) => add(r, null)),
      memory: t.memory.map((r) => add(r, r.label === tableName ? ssdMib : null)),
      used: add(t.used, ssdMib),
      limit: add(t.limit, null),
    };
  };

  // One pool: unified memory, or no GPU.
  if (mem.kind !== "vram") {
    const limit = mem.kind === "unified" ? Math.max(deviceLimitMib, ramLimit ?? 0) : ramLimit;
    return withSsd({
      ...base,
      cols: ["Memory"],
      counts: [],
      memory: [
        { label: "Weights", cells: [cell(devWeights + hostWeights)] },
        ...(rowTables > 0 || ssdMib ? [{ label: tableName, cells: [cell(rowTables)] }] : []),
        { label: "KV cache", cells: [cell(sim.kv_mib)] },
        { label: "Compute", cells: [cell(devCompute)] },
        { label: "Buffers", cells: [cell(hostBuffers)] },
      ],
      used: { label: "Used", cells: [sim.dev_used_mib + sim.host_used_mib] },
      limit: { label: "Limit", cells: [limit || null] },
    });
  }

  const counts: FitRow[] = [
    { label: "Layers", cells: [sim.layers_gpu, sim.layers_total - sim.layers_gpu, sim.layers_total] },
  ];
  const expertBlocks = facts.breakdown.moe.map((x) => x > 0);
  const totalExperts = expertBlocks.filter(Boolean).length;
  if (totalExperts > 0) {
    // GPU blocks are the last `blocks`; the last `overflow_layers` of them keep their experts in RAM.
    let gpuExperts = 0;
    for (let i = n - blocks; i < n - Math.min(sim.overflow_layers, blocks); i++) if (expertBlocks[i]) gpuExperts++;
    counts.push({ label: "Experts", cells: [gpuExperts, totalExperts - gpuExperts, totalExperts] });
  }
  const row = (label: string, d: number, h: number): FitRow => ({ label, cells: [cell(d), cell(h), cell(d + h)] });
  return withSsd({
    ...base,
    cols: ["VRAM", "RAM", "Total"],
    counts,
    memory: [
      row("Weights", devWeights, hostWeights),
      ...(rowTables > 0 || ssdMib ? [row(tableName, 0, rowTables)] : []),
      row("KV cache", devKv, hostKv),
      row("Compute", devCompute, 0),
      row("Buffers", 0, hostBuffers),
    ],
    used: { label: "Used", cells: [sim.dev_used_mib, sim.host_used_mib, sim.dev_used_mib + sim.host_used_mib] },
    limit: { label: "Limit", cells: [deviceLimitMib || null, ramLimit, null] },
  });
}

/** What the per-row lookup table is called, from its shape: Gemma's
 * per-layer embeddings (one row per token) or an engram (n-gram hash
 * buckets). Unknown shape falls back to the architecture. */
export function rowTableName(architecture: string | null, kind?: "ple" | "engram"): string {
  if (kind) return kind === "ple" ? "Per-layer embd" : "Engram";
  return architecture === "gemma3n" || architecture === "gemma4" ? "Per-layer embd" : "Engram";
}

/** The facts under Model and Context: the MTP head's size and whether it is
 * loaded, the engram's size on disk and how much of it is read. */
export function tableNotes(facts: Pick<ModelFacts, "architecture" | "tables">, sim: FitSimPoint): [string, string][] {
  const notes: [string, string][] = [];
  const gb = (mib: number) => `${(mib / 1024).toFixed(1)} GiB`;
  const small = (mib: number) => (mib < 1024 ? `${Math.max(1, Math.round(mib))} MiB` : gb(mib));
  if (sim.mtp_mib)
    notes.push([
      "MTP head",
      sim.mtp_loaded ? `${gb(sim.mtp_mib)} · loaded` : `${gb(sim.mtp_mib)} · not loaded (only with MTP drafting on)`,
    ]);
  const tables = facts.tables ?? [];
  if (sim.row_tables_external) {
    const gbs = tables.map((t) => t.bytes / MIB / 1024);
    const what =
      tables.length === 0
        ? "not in this repo"
        : tables.length === 1
          ? `${tables[0].path.split("/").pop()}, ${gb(tables[0].bytes / MIB)}`
          : `${tables.length} in this repo, ${gbs[0].toFixed(1)}–${gbs.at(-1)!.toFixed(1)} GiB`;
    notes.push(["Warning", `${NEEDS_TABLE}: ${what}`]);
  }
  if (sim.row_tables_mib != null) {
    const size = sim.row_tables_file_mib && tables.length <= 1 ? gb(sim.row_tables_file_mib) : null;
    notes.push([
      rowTableName(facts.architecture, sim.row_tables_kind),
      sim.row_tables_on_ssd
        ? `${size ? `${size} on SSD` : "On SSD"} · read by row: ${small(sim.row_tables_mib)} of RAM at least, ~${small(sim.row_tables_cache_mib ?? 0)} OS file cache at this context`
        : `${size ?? `${gb(sim.row_tables_file_mib ?? 0)} or more`} · loaded into RAM whole`,
    ]);
  }
  return notes;
}

/** A GB cell: one decimal, "—" for nothing. */
export function gbCell(mib: number | null): string {
  return mib == null ? "—" : (mib / 1024).toFixed(1);
}

/** The table as plain lines, for a page that shows text. */
export function tableLines(t: FitTable | null): string[] {
  if (!t) return [];
  const lines = [`Model: ${t.model}`, `Context: ${t.context}`, ...(t.notes ?? []).map(([k, v]) => `${k}: ${v}`)];
  const many = t.cols.length > 1;
  const head = many ? ` (${t.cols.join(" / ")})` : "";
  for (const r of t.counts) lines.push(`${r.label}${head}: ${r.cells.map((c) => c ?? "—").join(" / ")}`);
  for (const r of [...t.memory, t.used]) lines.push(`${r.label}${head}: ${r.cells.map(gbCell).join(" / ")} GiB`);
  const pools = t.cols[0] === "Memory" ? 1 : 2;
  const limit = many ? t.limit.cells.slice(0, pools) : t.limit.cells;
  lines.push(`Limit${many ? ` (${t.cols.slice(0, pools).join(" / ")})` : ""}: ${limit.map(gbCell).join(" / ")} GiB`);
  return lines;
}
