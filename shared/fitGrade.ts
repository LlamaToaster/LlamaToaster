// Bread grades for "Will it fit?" (the Models page and the Chrome extension):
// a finer reading of shared/fitLevel.ts's three levels, drawn as toast
// (shared/breadMarks.ts).
//
// Four scales, picked by the machine. The context is the one the user chose, so
// no grade asks whether the model's maximum context would also fit.
//   gpu     -- a GPU with its own VRAM: 4 all layers on the GPU, 3 all layers
//              with MoE experts in RAM, 2 partial offload with at least half the
//              layers on the GPU, 1 under half, 0 not enough memory.
//   unified -- fast unified memory (Apple silicon, Strix Halo, GB10): the GPU can
//              take most of the one pool, so a split never leaves less than half
//              the layers on it and experts "in RAM" are not a separate case.
//              4 all layers on the GPU, 2 the rest on the CPU, 0 not enough memory.
//   ddr     -- an integrated GPU on ordinary DDR (Intel, Radeon 780M, Snapdragon X):
//              the GPU barely helps decoding there, so placement is not worth
//              grading. 2 fits, 0 not enough memory.
//   cpu     -- no GPU: 2 fits in RAM, 0 not enough memory.
//   unified and ddr also have 1: the model fits, but not with its whole lookup
//   table (n-gram table) in memory, which llama.cpp would load there unless told
//   --lazy-mode on. Only where the GPU cannot use a memory map, so not on Metal.
//   (ddr and cpu grade alike; they are two scales so each draws its own mark.)

import type { FitLevel, FitMemory } from "./fitLevel.js";

export type FitScale = "gpu" | "unified" | "ddr" | "cpu";
export type FitGrade = 0 | 1 | 2 | 3 | 4;

// Unified memory fast enough to grade like VRAM. Matched against the GPU's
// name or description (llama.cpp's --list-devices on the worker, WebGL's
// renderer string in the extension).
const FAST_UNIFIED = [
  /\bapple\b/i,
  /\bM[1-9]\s*(pro|max|ultra)?\b/i,
  /\bMTL\d*\b/, // Metal device names
  /radeon\S*\s*80[4-6]0S/i, // Strix Halo (Ryzen AI Max) iGPUs
  /ryzen ai max/i,
  /\bGB10\b|dgx spark/i,
];

export function isFastUnified(names: (string | null | undefined)[]): boolean {
  return names.some((n) => !!n && FAST_UNIFIED.some((re) => re.test(n)));
}

export function fitScale(memory: Pick<FitMemory, "devices" | "unified">): FitScale {
  if (memory.devices.length === 0) return "cpu";
  if (!memory.unified) return "gpu";
  return isFastUnified(memory.devices.flatMap((d) => [d.name, d.description])) ? "unified" : "ddr";
}

export interface FitGradeInput {
  level: FitLevel | null;
  /** Placement at the context asked (null when the check failed). */
  point: { layers_gpu: number | null; layers_total: number | null; overflow_layers: number } | null;
  scale: FitScale;
  /** Fits only with the lookup table's rows read from the disk. */
  tableOnDisk?: boolean;
}

export function fitGrade(i: FitGradeInput): FitGrade | null {
  if (i.level == null) return null;
  if (i.level === "no_fit") return 0;
  if (i.tableOnDisk && (i.scale === "ddr" || i.scale === "unified")) return 1;
  if (i.scale === "ddr" || i.scale === "cpu") return 2;
  if (i.level === "fits") return 4;
  if (i.scale === "unified") return 2;
  const gpu = i.point?.layers_gpu ?? 0;
  const total = i.point?.layers_total ?? 0;
  if (total > 0 && gpu >= total && (i.point?.overflow_layers ?? 0) > 0) return 3;
  return total > 0 && gpu * 2 >= total ? 2 : 1;
}

export function fitGradeLabel(scale: FitScale, grade: FitGrade): string {
  if (grade === 0) return "Not enough memory";
  if (grade === 1 && (scale === "ddr" || scale === "unified")) return "Fits, but not the whole n-gram table";
  if (scale === "ddr") return "Fits in memory";
  if (scale === "cpu") return "Fits in RAM";
  switch (grade) {
    case 4:
      return "All layers on the GPU";
    case 3:
      return "All layers on the GPU, experts in RAM";
    case 2:
      return scale === "unified"
        ? "Partial offload: some layers on the CPU"
        : "Partial offload: half the layers or more on the GPU";
    default:
      return "Partial offload: under half the layers on the GPU";
  }
}

/** A legend row lists every grade, so it says which ones only some models can get. */
export function fitGradeLegendLabel(scale: FitScale, grade: FitGrade): string {
  const label = fitGradeLabel(scale, grade);
  if (scale === "gpu" && grade === 3) return `${label} (MoE models only)`;
  return scale !== "gpu" && grade === 1 ? `${label} (models with n-gram tables only)` : label;
}

/** Every grade of a scale, best first, for a legend. `wholeTables`: the GPU
 * shares RAM and loads lookup tables whole, so a table can be what does not fit. */
export function fitGrades(scale: FitScale, wholeTables = false): FitGrade[] {
  if (scale === "gpu") return [4, 3, 2, 1, 0];
  if (scale === "cpu") return [2, 0];
  const table: FitGrade[] = wholeTables ? [1] : [];
  return scale === "unified" ? [4, 2, ...table, 0] : [2, ...table, 0];
}

/** "48k" style context, for tooltips. */
export function ctxShort(ctx: number): string {
  if (ctx >= 1048576) return `${+(ctx / 1048576).toFixed(2)}M`;
  return `${+(ctx / 1024).toFixed(1)}k`;
}
