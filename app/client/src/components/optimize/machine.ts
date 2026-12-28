import type { HardwareInfo, Model, Worker } from "../../types";
import { backendVisibleGpus } from "../../types";
import {
  estimateKvCacheMib,
  estimateKvLayoutMib,
  estimateRuntimeExtrasMib,
  placeWeightPools,
  RAM_ESTIMATE_FIXED_OVERHEAD_MIB,
  VRAM_ESTIMATE_FIXED_OVERHEAD_MIB,
} from "../../vramEstimate";
import type { LtIconName } from "../ltIcons";
import { fmtGb } from "./ui";
import { ctxLabel } from "../../../../../shared/optimizeFlow.js";
import {
  macosMajor,
  metalBudgetNote,
  resolveMetalBudget,
  type MetalBudget,
} from "../../../../../shared/metalBudget.js";
import { simulateFit } from "../../../../../shared/fitSimulate.js";
import { DEFAULT_FIT_MARGIN_MIB } from "../../../../../shared/fitParams.js";
import { pooledAttentionFor, type PooledAttention } from "../../../../../shared/pooledAttention.js";

const BYTES_PER_MIB = 1048576;

// What kind of memory a machine has, and the quick pre-run verdict for a
// model on it -- shared by the New test model list and the Models fit table.

export interface MachineKind {
  hasGpu: boolean;
  unified: boolean;
  gpus: HardwareInfo["gpu"];
}

export function machineKind(w: Worker): MachineKind {
  const gpus = w.hardware ? (w.backend ? backendVisibleGpus(w.hardware.gpu, w.backend) : w.hardware.gpu) : [];
  const hasGpu = w.backend !== "cpu" && gpus.length > 0;
  const unified =
    w.backend === "metal" || w.hardware?.unified_memory === true || gpus.some((g) => g.vram_dynamic === true);
  return { hasGpu, unified, gpus };
}

// What the GPU may hold on a Mac: the Metal device llama.cpp listed when the
// worker has read it, otherwise the default for this much RAM.
function metalLimitMib(w: Worker, ramMib: number): MetalBudget | null {
  const listed = w.hardware?.gpu.find((g) => g.vram_listed_total_mb != null)?.vram_listed_total_mb;
  return resolveMetalBudget({ totalMib: ramMib, listedMib: listed, macosMajor: macosMajor(w.hardware?.os?.name) });
}

export function stateLabel(w: Worker): string {
  if (w.status === "offline") return "Offline";
  if (w.status === "busy") return "Testing";
  return "Online · idle";
}

export interface Verdict {
  icon: LtIconName;
  text: string;
  tone: string;
  /** Hover note explaining where a number came from. */
  title?: string;
}

// One fit answer for a model at one context: llama-fit-params' own (a fit
// check on the worker) or the header-only simulation of it.
export interface FitAnswer {
  layers_gpu: number;
  layers_total: number;
  overflow_layers: number;
  dev_used_mib: number;
  host_used_mib: number;
  source: "fit" | "estimate";
  /** Estimate only: weights the backend keeps in RAM whatever the placement. */
  kept_in_ram_mib?: number;
  /** Estimate only: a row table (engram, per-layer embeddings) read from the
   * file on the SSD; row_tables_mib is the part RAM must hold. */
  row_tables_on_ssd?: boolean;
  row_tables_mib?: number;
  row_tables_file_mib?: number;
  row_tables_cache_mib?: number;
  row_tables_kind?: "ple" | "engram";
  /** The model's files lack its engram. */
  row_tables_external?: boolean;
}

const EXTERNAL_TABLE_NOTE = "Needs a separate n-gram table";

// The header-only stand-in for llama-fit-params (shared/fitSimulate.ts), at
// fit's default margin so it reads like a fit check. Null when the row lacks
// the header facts it needs.
export function estimateFitAnswer(
  model: Model,
  freeMib: number,
  ctx: number,
  device: DeviceFitOptions = {}
): FitAnswer | null {
  const n = model.metadata.n_layer;
  const breakdown = model.metadata.tensor_layer_bytes ?? null;
  const layout = model.metadata.kv_layout ?? null;
  if (typeof n !== "number" || n <= 0 || !breakdown || !layout) return null;
  const p = simulateFit({ breakdown, layout, nLayer: n, ctx, freeMib, marginMib: DEFAULT_FIT_MARGIN_MIB, ...device });
  return p ? { ...p, source: "estimate" } : null;
}

// The SSD note of a table that stays out of RAM, added to any verdict.
function fitVerdict(a: FitAnswer, freeMib: number, ramMib: number | null, ctx: number): Verdict {
  const v = fitVerdictBase(a, freeMib, ramMib, ctx);
  if (a.row_tables_external) return { ...v, text: `${v.text} · ${EXTERNAL_TABLE_NOTE}` };
  if (!a.row_tables_on_ssd || !a.row_tables_file_mib) return v;
  const name =
    a.row_tables_kind === "ple" ? "Per-layer embeddings" : a.row_tables_kind === "engram" ? "Engram" : "Row table";
  const cache = a.row_tables_cache_mib
    ? `, about ${fmtGb(a.row_tables_cache_mib)} of it in the OS file cache at ${ctxLabel(ctx)}`
    : "";
  const note = `${name} (${fmtGb(a.row_tables_file_mib)}) is read from the SSD by row, not loaded into RAM whole: ${Math.max(1, Math.round(a.row_tables_mib ?? 0))} MB of it is counted in the RAM figure${cache}. The cache is reclaimable and not counted.`;
  return {
    ...v,
    text: `${v.text} · ${name} ${fmtGb(a.row_tables_file_mib)} on SSD`,
    title: v.title ? `${v.title} ${note}` : note,
  };
}

function fitVerdictBase(a: FitAnswer, freeMib: number, ramMib: number | null, ctx: number): Verdict {
  const tag = a.source === "fit" ? " · llama.cpp fit" : " (estimate)";
  const ramPart = ramMib != null ? ` · RAM ${fmtGb(a.host_used_mib)} / ${fmtGb(ramMib, 0)}` : "";
  if (ramMib != null && a.host_used_mib > ramMib * 0.9) {
    return {
      icon: "oom",
      text: `Too big for RAM · ${fmtGb(a.host_used_mib)} / ${fmtGb(ramMib, 0)} at ${ctxLabel(ctx)}${tag}`,
      tone: "text-danger",
    };
  }
  const vram = `VRAM ${fmtGb(a.dev_used_mib)} / ${fmtGb(freeMib)}`;
  const kept = a.kept_in_ram_mib ?? 0;
  const keptNote =
    kept > 0
      ? "Vulkan keeps weights stored with a weight scale (NVFP4) in RAM whatever the placement; that is included in the RAM figure."
      : undefined;
  if (a.layers_gpu >= a.layers_total && a.overflow_layers === 0) {
    if (kept > 0) {
      return {
        icon: "spill",
        text: `All layers on the GPU, ${fmtGb(kept)} of weights stay in RAM · ${vram}${ramPart}${tag}`,
        tone: "text-warning",
        title: keptNote,
      };
    }
    return { icon: "ok", text: `Fits · ${vram}${ramPart}${tag}`, tone: "text-fg" };
  }
  if (a.layers_gpu >= a.layers_total) {
    return {
      icon: "spill",
      text: `Fits with ${a.overflow_layers} layers' experts in RAM · ${vram}${ramPart}${tag}`,
      tone: "text-warning",
    };
  }
  if (a.layers_gpu === 0) {
    return {
      icon: "spill",
      text: `No layers fit in VRAM at ${ctxLabel(ctx)} · runs on the CPU${ramPart}${tag}`,
      tone: "text-danger",
    };
  }
  return {
    icon: "spill",
    text: `${a.layers_gpu} of ${a.layers_total} layers on the GPU at ${ctxLabel(ctx)}${ramPart}${tag}`,
    tone: "text-warning",
  };
}

export interface DeviceFitOptions {
  maxTensorMib?: number;
  noTernaryOnGpu?: boolean;
  noScaledOnGpu?: boolean;
  faKvF16?: boolean;
  pooledAttention?: PooledAttention;
}

// What the worker's backend cannot hold on the GPU, for the fit estimate:
// Vulkan caps a tensor at the GPU's largest buffer and keeps weights with a
// weight scale (NVFP4) in RAM; CUDA and ROCm (built from
// the same ggml-cuda code) have no kernels for the ternary types TQ1_0/TQ2_0;
// Metal reserves an F16 copy of K and V for every flash-attention node.
// Pooled sparse attention follows llama.cpp's own answer from the worker
// (HardwareInfo.kv_rows, shared/pooledAttention.ts); without one the default
// mask path stays.
export function deviceFitOptions(w: Worker | undefined): DeviceFitOptions {
  const backend = (w?.backend ?? "").toLowerCase();
  const path = pooledAttentionFor(backend, w?.hardware?.kv_rows);
  const pooled = path ? { pooledAttention: path } : {};
  if (backend.includes("vulkan")) {
    const max = w?.hardware?.gpu[0]?.vulkan_max_buffer_mib;
    return { noScaledOnGpu: true, ...(max ? { maxTensorMib: max } : {}), ...pooled };
  }
  if (backend.includes("cuda") || /rocm|hip/.test(backend)) return { noTernaryOnGpu: true, ...pooled };
  if (backend.includes("metal")) return { faKvF16: true, ...pooled };
  return pooled;
}

export function modelVerdict(model: Model, w: Worker | undefined, ctx: number, fit?: FitAnswer | null): Verdict | null {
  if (!w) return null;
  const n = model.metadata.n_layer;
  if (typeof n !== "number" || n <= 0) return { icon: "chip", text: "Layer count unknown", tone: "text-muted" };
  {
    const { hasGpu, unified } = machineKind(w);
    const free =
      w.vram?.vram_free_before_mib ?? w.hardware?.gpu[0]?.vram_usable_mb ?? w.hardware?.gpu[0]?.vram_mb ?? null;
    const ramMib = w.hardware?.mem_total_bytes ? w.hardware.mem_total_bytes / BYTES_PER_MIB : null;
    if (hasGpu && !unified && free != null) {
      const answer = fit ?? estimateFitAnswer(model, free, ctx, deviceFitOptions(w));
      if (answer) return fitVerdict(answer, free, ramMib, ctx);
    }
  }
  // Weights split the way llama.cpp places them at full offload: the
  // transformer blocks (+ output) in VRAM, the token embedding and misc
  // tensors in system RAM. No breakdown (older rows): the whole file in VRAM.
  const breakdown = model.metadata.tensor_layer_bytes ?? null;
  let gpuWeights: number;
  let cpuWeights: number;
  // An integrated GPU loads without a memory map, so llama.cpp reads the whole
  // table into RAM unless told --lazy-mode on. Metal and the CPU use the map.
  const { hasGpu, unified } = machineKind(w);
  const wholeRowTables = hasGpu && unified && w.backend !== "metal";
  let lazySavesMib = 0;
  if (breakdown) {
    const placed = placeWeightPools(breakdown, n, n + 1, 0, wholeRowTables);
    if (wholeRowTables && breakdown.row_tables_lazy)
      lazySavesMib = (placed.cpuBytes - placeWeightPools(breakdown, n, n + 1).cpuBytes) / BYTES_PER_MIB;
    gpuWeights = placed.gpuBytes / BYTES_PER_MIB;
    cpuWeights = placed.cpuBytes / BYTES_PER_MIB;
  } else if (model.size_bytes > 0) {
    gpuWeights = model.size_bytes / BYTES_PER_MIB;
    cpuWeights = 0;
  } else {
    return null;
  }
  // Header-read KV layout first: counts only the layers that really cache
  // tokens (hybrid recurrent layers and SWA windows sized as llama.cpp does).
  // Older catalog rows without one fall back to the all-layers formula.
  const layout = model.metadata.kv_layout;
  const kv = layout
    ? estimateKvLayoutMib(layout, { tokens: ctx, cacheTypeK: "f16", cacheTypeV: "f16" })
    : typeof model.metadata.n_head_kv === "number"
      ? estimateKvCacheMib({
          nLayer: n,
          nHeadKv: model.metadata.n_head_kv,
          headDimK: model.metadata.head_dim_k ?? undefined,
          headDimV: model.metadata.head_dim_v ?? undefined,
          nEmbd: model.metadata.n_embd ?? undefined,
          nHead: model.metadata.n_head ?? undefined,
          cacheTypeK: "f16",
          cacheTypeV: "f16",
          tokens: ctx,
        })
      : null;
  // Recurrent state + compute buffer from the header; a flat allowance when
  // the row predates those fields.
  const runtime = layout
    ? estimateRuntimeExtrasMib(layout) + (layout.vocab ? 0 : VRAM_ESTIMATE_FIXED_OVERHEAD_MIB)
    : VRAM_ESTIMATE_FIXED_OVERHEAD_MIB;
  const deviceNeed = gpuWeights + (kv ?? 0) + runtime;
  const ramMib = w.hardware?.mem_total_bytes ? w.hardware.mem_total_bytes / BYTES_PER_MIB : null;
  if (!hasGpu || unified) {
    if (ramMib == null) return null;
    const need = deviceNeed + cpuWeights;
    // Metal caps what the GPU may hold below the whole pool: the blocks, KV
    // and compute buffer must fit that limit (the CPU-side weights are outside it).
    const metal = w.hardware?.platform === "darwin" && unified ? metalLimitMib(w, ramMib) : null;
    if (metal && need <= ramMib * 0.9 && deviceNeed > metal.mib * 0.95) {
      const how = metal.source === "estimate" ? " (estimate)" : "";
      return {
        icon: "spill",
        text: `${fmtGb(deviceNeed)} on the GPU vs Metal's ${fmtGb(metal.mib)} limit at ${ctxLabel(ctx)}${how} · lower the offload, or raise iogpu.wired_limit_mb`,
        title: metalBudgetNote(metal.source, macosMajor(w.hardware?.os?.name)),
        tone: "text-warning",
      };
    }
    if (need > ramMib * 0.9 && need - lazySavesMib <= ramMib * 0.9) {
      return {
        icon: "spill",
        text: `Fits with --lazy-mode on · ${fmtGb(need - lazySavesMib)} / ${fmtGb(ramMib, 0)}`,
        title: `Without it llama.cpp loads the whole lookup table into RAM on an integrated GPU: ${fmtGb(need)} in all.`,
        tone: "text-warning",
      };
    }
    return need <= ramMib * 0.9
      ? {
          icon: "chip",
          text: `${unified ? "Unified" : "CPU only"} · ${fmtGb(need)} / ${fmtGb(ramMib, 0)}`,
          tone: "text-fg-2",
        }
      : { icon: "oom", text: "Too big for RAM", tone: "text-danger" };
  }
  const free =
    w.vram?.vram_free_before_mib ?? w.hardware?.gpu[0]?.vram_usable_mb ?? w.hardware?.gpu[0]?.vram_mb ?? null;
  if (free == null) return null;
  // Two pools: the GPU holds blocks + KV + compute, system RAM holds what
  // llama.cpp keeps CPU-side (+ the runtime's own allowance).
  const vramBudget = free * 0.95;
  const ramBudget = ramMib != null ? ramMib * 0.9 : null;
  const ramNeed = cpuWeights + RAM_ESTIMATE_FIXED_OVERHEAD_MIB;
  const ramPart = ramMib != null ? ` · RAM ${fmtGb(ramNeed)} / ${fmtGb(ramMib, 0)}` : "";
  if (deviceNeed <= vramBudget) {
    if (ramBudget != null && ramNeed > ramBudget) {
      return { icon: "oom", text: `Too big for RAM · ${fmtGb(ramNeed)} / ${fmtGb(ramMib!, 0)}`, tone: "text-danger" };
    }
    return { icon: "ok", text: `Fits · VRAM ${fmtGb(deviceNeed)} / ${fmtGb(free)}${ramPart}`, tone: "text-fg" };
  }
  // Rough on purpose (f16 KV, default ubatch; rows without kv_layout
  // overstate hybrid/SWA KV); the fit map replaces it with llama.cpp's own
  // sizing.
  const over = deviceNeed - vramBudget;
  const overText = `~${fmtGb(over)} over VRAM at ${ctxLabel(ctx)} (estimate)`;
  if (ramBudget == null) return { icon: "spill", text: overText, tone: "text-danger" };
  // The overflow has to live in RAM too (partial offload).
  if (ramNeed + over > ramBudget) {
    return {
      icon: "oom",
      text: `${overText} · no room in RAM (${fmtGb(ramNeed + over)} / ${fmtGb(ramMib!, 0)})`,
      tone: "text-danger",
    };
  }
  return {
    icon: "spill",
    text: `${overText} · fits with offload to RAM (${fmtGb(ramNeed + over)} / ${fmtGb(ramMib!, 0)})`,
    tone: "text-warning",
  };
}
