import { describe, expect, it } from "vitest";
import { evaluateFit, tableLines, verdictLabel, type FitTable } from "./fit";
import type { ModelFacts } from "./hfHeader";
import type { MemoryPicture } from "./hardware";
import { DEFAULT_SETTINGS } from "./settings";

const MB = 1048576;
const GB = 1024;

// A 48-block MoE model: 60 MB of attention + 180 MB of experts per block.
const n = 48;
const facts: ModelFacts = {
  repo: "x/y",
  file: "m.gguf",
  shards: ["m.gguf"],
  totalBytes: n * 240 * MB + 600 * MB,
  fetchedBytes: 0,
  architecture: "qwen3moe",
  nLayer: n,
  mtpLayers: null,
  trainedCtx: 262144,
  expertCount: 128,
  expertUsedCount: 8,
  paramCount: null,
  quant: "Q4_K_M",
  breakdown: { dense: new Array(n).fill(60 * MB), moe: new Array(n).fill(180 * MB), embed: 300 * MB, output: 300 * MB, other: 0, max_moe: 60 * MB },
  layout: { full_k: n * 512, full_v: n * 512, swa_k: 0, swa_v: 0, window: 0, vocab: 151936, kinds: "f".repeat(n) },
};

const vram = (deviceGb: number): MemoryPicture => ({
  kind: "vram",
  deviceTotalMib: deviceGb * GB,
  deviceFreeMib: deviceGb * GB,
  ramTotalMib: 32 * GB,
  ramAvailableMib: 24 * GB,
  vramUnknown: false,
  measured: true,
});

const settings = { ...DEFAULT_SETTINGS, ctx: 65536, marginMode: "preset" as const, marginMib: GB, ramMarginMode: "preset" as const, ramMarginMib: 4 * GB };

/** Each column's parts add up to its Used (within rounding). */
function expectColumnsAddUp(t: FitTable) {
  t.used.cells.forEach((used, i) => {
    const sum = t.memory.reduce((a, r) => a + (r.cells[i] ?? 0), 0);
    expect(Math.abs(sum - (used ?? 0))).toBeLessThan(0.1 * GB);
  });
}

describe("MTP head and engram", () => {
  it("lists the MTP head as not loaded", () => {
    const withHead: ModelFacts = { ...facts, architecture: "qwen4exp", mtpLayers: 1, breakdown: { ...facts.breakdown, mtp: 460 * MB } };
    const t = evaluateFit(withHead, vram(8), { ...settings, ctx: 16384 }).table!;
    expect(t.notes).toEqual([["MTP head", "0.4 GiB · not loaded (only with MTP drafting on)"]]);
    expectColumnsAddUp(t);
  });

  it("adds no notes for a model with neither", () => {
    expect(evaluateFit(facts, vram(8), settings).table!.notes).toBeUndefined();
  });
});

describe("verdicts", () => {
  it("names the verdict of each grade, the same on every scale that has it", () => {
    expect(verdictLabel("gpu", 4)).toBe("Full GPU offload");
    expect(verdictLabel("unified", 4)).toBe("Full GPU offload");
    expect(verdictLabel("gpu", 3)).toBe("Full GPU offload · experts in RAM");
    expect(verdictLabel("gpu", 2)).toBe("Partial GPU offload");
    expect(verdictLabel("gpu", 1)).toBe("Partial GPU offload");
    expect(verdictLabel("unified", 2)).toBe("Partial GPU offload");
    expect(verdictLabel("ddr", 2)).toBe("Fits in memory");
    expect(verdictLabel("cpu", 2)).toBe("Fits in memory");
    expect(verdictLabel("gpu", 0)).toBe("Not enough memory");
  });
});

describe("the details table", () => {
  it("splits a partial offload between VRAM and RAM, and the parts add up", () => {
    const a = evaluateFit(facts, vram(8), settings);
    expect(a.verdict).toBe("Partial GPU offload");
    expect(a.headline).toBe(`Partial GPU offload · ${a.sim!.layers_gpu} of 49 layers · no MTP head`);
    const t = a.table!;
    expect(t.model).toBe("48 layers + output · no MTP head");
    expect(t.context).toBe("65,536 tokens");
    expect(t.cols).toEqual(["VRAM", "RAM", "Total"]);
    const [layers, experts] = t.counts;
    expect(layers.cells[0]! + layers.cells[1]!).toBe(layers.cells[2]);
    expect(layers.cells[2]).toBe(n + 1);
    expect(experts.cells[0]! + experts.cells[1]!).toBe(n);
    expectColumnsAddUp(t);
    expect(t.limit.cells).toEqual([8 * GB, 32 * GB, null]);
  });

  it("uses one Memory column without a GPU", () => {
    const cpu: MemoryPicture = { ...vram(0), kind: "cpu" };
    const a = evaluateFit(facts, cpu, settings);
    const t = a.table!;
    expect(t.cols).toEqual(["Memory"]);
    expect(t.counts).toEqual([]);
    expect(a.verdict.startsWith("Fits in memory")).toBe(true);
    expectColumnsAddUp(t);
  });

  it("gives the web page the same figures as plain lines", () => {
    const lines = tableLines(evaluateFit(facts, vram(8), settings).table);
    expect(lines[0]).toBe("Model: 48 layers + output · no MTP head");
    expect(lines.at(-1)).toBe("Limit (VRAM / RAM): 8.0 / 32.0 GiB");
  });
});
