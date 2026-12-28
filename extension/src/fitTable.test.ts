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
  breakdown: {
    dense: new Array(n).fill(60 * MB),
    moe: new Array(n).fill(180 * MB),
    embed: 300 * MB,
    output: 300 * MB,
    other: 0,
    max_moe: 60 * MB,
  },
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

const settings = {
  ...DEFAULT_SETTINGS,
  ctx: 65536,
  marginMode: "preset" as const,
  marginMib: GB,
  ramMarginMode: "preset" as const,
  ramMarginMib: 4 * GB,
};

/** Each column's parts add up to its Used (within rounding). */
function expectColumnsAddUp(t: FitTable) {
  t.used.cells.forEach((used, i) => {
    const sum = t.memory.reduce((a, r) => a + (r.cells[i] ?? 0), 0);
    expect(Math.abs(sum - (used ?? 0))).toBeLessThan(0.1 * GB);
  });
}

describe("MTP head and engram", () => {
  // Qwen4: 16 rows of 72 bytes a token.
  const engram = {
    row_tables: 10_987 * MB,
    row_tables_lazy: true,
    row_tables_kind: "engram" as const,
    row_tables_token_rows: 16,
    row_tables_row_bytes: 72,
  };
  const qwen: ModelFacts = {
    ...facts,
    architecture: "qwen4exp",
    mtpLayers: 1,
    breakdown: { ...facts.breakdown, mtp: 460 * MB, ...engram },
  };
  const at16k = { ...settings, ctx: 16384 };
  const note = (t: FitTable, key: string) => t.notes?.find(([k]) => k === key)?.[1];

  it("lists the MTP head as not loaded, the engram's file size and what RAM must hold of it", () => {
    const t = evaluateFit(qwen, vram(8), at16k).table!;
    const line = "10.7 GiB on SSD · read by row: 33 MiB of RAM at least, ~384 MiB OS file cache at this context";
    expect(t.notes!.slice(0, 2)).toEqual([
      ["MTP head", "0.4 GiB · not loaded (only with MTP drafting on)"],
      ["Engram", line],
    ]);
    expect(t.cols).toEqual(["VRAM", "RAM", "Total", "SSD"]);
    const row = t.memory.find((r) => r.label === "Engram")!;
    // Under 0.05 GiB: a dash.
    expect(row.cells).toEqual([null, null, null, 10_987]);
    expect(t.used.cells[3]).toBe(10_987);
    expectColumnsAddUp(t);
    expect(tableLines(t)).toContain(`Engram: ${line}`);
  });

  it("counts Gemma-3n's per-layer embeddings by row too", () => {
    const gemma: ModelFacts = {
      ...facts,
      architecture: "gemma3n",
      breakdown: {
        ...facts.breakdown,
        row_tables: 1440 * MB,
        row_tables_kind: "ple",
        row_tables_token_rows: 1,
        row_tables_row_bytes: 5760,
      },
    };
    expect(note(evaluateFit(gemma, vram(8), at16k).table!, "Per-layer embd")).toMatch(
      /^1\.4 GiB on SSD · read by row: 5 MiB of RAM at least/
    );
  });

  describe("on an integrated GPU (no memory map)", () => {
    const igpu = (ramGb: number): MemoryPicture => ({
      ...vram(0),
      kind: "unified",
      deviceTotalMib: ramGb * GB,
      deviceFreeMib: ramGb * GB,
      ramTotalMib: ramGb * GB,
      ramAvailableMib: ramGb * GB,
    });

    it("loads the table into RAM whole when it fits", () => {
      const a = evaluateFit(qwen, igpu(64), at16k);
      expect(a.verdict).toBe("Fits in memory");
      expect(a.table!.cols).toEqual(["Memory"]);
      expect(a.table!.memory.find((r) => r.label === "Engram")!.cells[0]).toBe(10_987);
      expect(note(a.table!, "Engram")).toBe("10.7 GiB · loaded into RAM whole");
    });

    it("has a level of its own when only --lazy-mode on makes it fit", () => {
      const a = evaluateFit(qwen, igpu(20), at16k);
      expect(a.grade).toBe(1);
      expect(a.verdict).toBe("Fits, but not the whole n-gram table");
      expect(a.headline).toMatch(/^Fits, but not the whole n-gram table · add --lazy-mode on/);
      expect(note(a.table!, "Add")).toMatch(/^--lazy-mode on/);
      expect(a.table!.cols).toEqual(["Memory", "SSD"]);
    });

    it("says it for a separate table whose size is not known", () => {
      const { row_tables: _, ...rest } = qwen.breakdown;
      const a = evaluateFit(
        { ...qwen, breakdown: { ...rest, row_tables_external: true }, tables: [] },
        igpu(64),
        at16k
      );
      expect(a.verdict).toBe("Fits, but not the whole n-gram table");
    });

    it("grades fast unified memory the same way, and names Gemma's table", () => {
      const a = evaluateFit(qwen, { ...igpu(20), fastUnified: true }, at16k);
      expect([a.scale, a.grade]).toEqual(["unified", 1]);
      const gemma = { ...qwen, breakdown: { ...qwen.breakdown, row_tables_kind: "ple" as const } };
      expect(evaluateFit(gemma, igpu(20), at16k).verdict).toBe("Fits, but not the whole per-layer embeddings table");
    });

    it("does not say it where llama.cpp ignores the flag, or when nothing helps", () => {
      const eager = { ...qwen, breakdown: { ...qwen.breakdown, row_tables_lazy: undefined } };
      expect(evaluateFit(eager, igpu(20), at16k).verdict).toBe("Not enough memory");
      expect(evaluateFit(qwen, igpu(8), at16k).verdict).toBe("Not enough memory");
    });

    it("keeps the memory map on Apple silicon", () => {
      const a = evaluateFit(qwen, { ...igpu(20), fastUnified: true, faKvF16: true }, at16k);
      expect(a.grade).toBeGreaterThan(1);
      expect(a.headline).not.toMatch(/lazy-mode/);
      expect(a.table!.cols).toEqual(["Memory", "SSD"]);
    });
  });

  describe("a table in a file of its own", () => {
    const away = (tables: ModelFacts["tables"]): ModelFacts => ({
      ...facts,
      architecture: "deepseek41",
      breakdown: {
        ...facts.breakdown,
        row_tables_external: true,
        row_tables_lazy: true,
        row_tables_kind: "engram",
        row_tables_token_rows: 48,
      },
      tables,
    });
    const one = { path: "engram/m-engram-IQ4_NL.gguf", bytes: 105_472 * MB, rowBytes: 144 };

    it("names the one table of the repo and counts it on the SSD", () => {
      const a = evaluateFit(away([one]), vram(8), at16k);
      expect(a.headline).toMatch(/ · Needs a separate n-gram table$/);
      expect(note(a.table!, "Warning")).toBe("Needs a separate n-gram table: m-engram-IQ4_NL.gguf, 103.0 GiB");
      expect(note(a.table!, "Engram")).toMatch(/^103\.0 GiB on SSD · read by row: 99 MiB/);
      expect(a.table!.used.cells[3]).toBe(105_472);
    });

    it("gives the number and the range of several, and no one size", () => {
      const a = evaluateFit(
        away([one, { path: "engram/m-engram-BF16.gguf", bytes: 375_000 * MB, rowBytes: 512 }]),
        vram(8),
        at16k
      );
      expect(note(a.table!, "Warning")).toBe("Needs a separate n-gram table: 2 in this repo, 103.0–366.2 GiB");
      expect(note(a.table!, "Engram")).toMatch(/^On SSD · read by row: 108 MiB/);
      expect(a.table!.cols).not.toContain("SSD");
    });

    it("says when the repo has none", () => {
      const a = evaluateFit(away([]), vram(8), at16k);
      expect(note(a.table!, "Warning")).toBe("Needs a separate n-gram table: not in this repo");
      expect(note(a.table!, "Engram")).toMatch(/^On SSD · read by row: 96 MiB/);
    });
  });

  describe("the advice to lock the weights in RAM", () => {
    const tip = (f: ModelFacts, ramGb: number, deviceGb = 8) =>
      note(evaluateFit(f, { ...vram(deviceGb), ramTotalMib: ramGb * GB }, { ...at16k, ramMarginMib: 0 }).table!, "Tip");
    const small = {
      ...qwen,
      totalBytes: facts.totalBytes + 2746 * MB,
      breakdown: { ...qwen.breakdown, row_tables: 2746 * MB },
    };

    it("is given while RAM can't hold the whole model file and the table's cache", () => {
      const whole = { ...qwen, totalBytes: facts.totalBytes + 10_987 * MB };
      expect(tip(whole, 11)).toMatch(/^--load-mode mlock --lazy-mode on keeps/);
      expect(tip(whole, 32)).toBeUndefined();
      // Nothing in RAM to push out with every layer on the GPU.
      expect(tip(whole, 11, 24)).toBeUndefined();
      expect(tip(facts, 11)).toBeUndefined();
    });

    it("adds --lazy-mode on for a small table too, which mlock would load whole", () => {
      expect(tip(small, 11)).toMatch(/^--load-mode mlock --lazy-mode on keeps/);
    });

    it("counts the whole table where --lazy-mode on does nothing", () => {
      const eager = (tableMib: number) => ({
        ...small,
        totalBytes: facts.totalBytes + tableMib * MB,
        breakdown: { ...small.breakdown, row_tables_lazy: undefined, row_tables: tableMib * MB },
      });
      const ram = evaluateFit(facts, vram(8), at16k).sim!.host_used_mib / GB + 2;
      expect(tip(eager(500), ram)).toMatch(/^--load-mode mlock keeps/);
      expect(tip(eager(4000), ram)).toBeUndefined();
    });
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
