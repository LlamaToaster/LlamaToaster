import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { TensorLayerBreakdown } from "../../../shared/vramEstimate.js";
import { clearBinaryProbeCache, setHelpTextForTest } from "./binary-probe.js";
import {
  fitWithTableByRow,
  freeMemoryFor,
  hostNeedMib,
  joinNotes,
  lazyChangesLoad,
  planLoad,
  testLoadArgs,
  type FreeMemory,
  type LoadPlacement,
} from "./loadPlan.js";

const GIB = 1024 ** 3;

// Ten 1 GiB layers and a table of `table` GiB.
const facts = (table: number, extra: Partial<TensorLayerBreakdown> = {}) => ({
  n_layer: 10,
  trained_ctx: 32768,
  kv_layout: null,
  tensor_layer_bytes: {
    dense: Array(10).fill(GIB),
    moe: Array(10).fill(0),
    embed: 0,
    output: 0,
    other: 0,
    ...(table > 0
      ? { row_tables: table * GIB, row_tables_lazy: true, row_tables_token_rows: 3, row_tables_row_bytes: 1024 }
      : {}),
    ...extra,
  } as TensorLayerBreakdown,
});
const all: LoadPlacement = { gpuLayers: 11, nCpuMoe: 0, ctx: 4096, cacheTypeK: "f16", cacheTypeV: "f16" };
const discrete = (ram: number, vram: number): FreeMemory => ({
  ramMib: ram * 1024,
  vramMib: vram * 1024,
  shared: false,
});
const shared = (ram: number): FreeMemory => ({ ramMib: ram * 1024, vramMib: null, shared: true });

describe("planLoad", () => {
  it("keeps a table that fits in RAM, and reads one that does not from the file", () => {
    // Integrated: 10 GiB of weights + 11 GiB of table + 0.5 + 1 of headroom.
    expect(planLoad(facts(11), all, shared(24))).toEqual({ lazy: false, weightsFit: true });
    expect(planLoad(facts(11), all, shared(20))).toEqual({ lazy: true, weightsFit: true });
  });

  it("on a card of its own, counts only what stays in RAM", () => {
    expect(planLoad(facts(3), all, discrete(8, 12))).toEqual({ lazy: false, weightsFit: true });
    expect(planLoad(facts(3), all, discrete(3, 12))).toEqual({ lazy: true, weightsFit: true });
    // Half the layers asked to stay in RAM.
    expect(planLoad(facts(3), { ...all, gpuLayers: 5 }, discrete(8, 12))).toEqual({ lazy: true, weightsFit: true });
  });

  it("counts what the card has no room for, whoever places the layers", () => {
    const auto = { ...all, gpuLayers: null };
    expect(planLoad(facts(3), auto, discrete(12, 6))).toEqual({ lazy: false, weightsFit: true });
    expect(planLoad(facts(3), auto, discrete(8, 6))).toEqual({ lazy: true, weightsFit: true });
  });

  it("says when the weights alone are too large", () => {
    expect(planLoad(facts(11), all, shared(8))).toEqual({ lazy: true, weightsFit: false });
    expect(planLoad(facts(0), all, shared(8))).toEqual({ lazy: false, weightsFit: false });
  });

  it("never turns lazy on without a table that can be read by row", () => {
    expect(planLoad(facts(0), all, shared(11)).lazy).toBe(false);
    // Gemma 3n: loaded whole whatever the flag, so too large is too large.
    expect(planLoad(facts(3, { row_tables_lazy: undefined }), all, shared(13))).toEqual({
      lazy: false,
      weightsFit: false,
    });
  });

  it("changes nothing without a reading or a header", () => {
    expect(planLoad(facts(11), all, { ramMib: null, vramMib: null, shared: true })).toEqual({
      lazy: false,
      weightsFit: true,
    });
    expect(
      planLoad({ n_layer: null, tensor_layer_bytes: null, kv_layout: null, trained_ctx: null }, all, shared(1))
    ).toEqual({ lazy: false, weightsFit: true });
  });

  it("adds the KV cache where its layers are", () => {
    const kv = { ...facts(3), kv_layout: { full_k: 131072, full_v: 131072, swa_k: 0, swa_v: 0, window: 0 } as never };
    const without = hostNeedMib(facts(3), { ...all, gpuLayers: 0 }, discrete(64, 12), true)!;
    // 131072 * 2 bytes * 2 halves * 4096 tokens = 2 GiB, all beside layers in RAM.
    expect(hostNeedMib(kv, { ...all, gpuLayers: 0 }, discrete(64, 12), true)! - without).toBeCloseTo(2048);
  });
});

describe("fitWithTableByRow", () => {
  const answer = (host: number, device = 0) =>
    ({
      projectedHostMib: null,
      projectedDeviceMib: device,
      chosen: { host: { selfMib: host }, devices: [{ selfMib: device }] },
    }) as never;

  it("takes the table out of an answer that does not fit with it whole", () => {
    // 3 rows a token * 512 tokens * (4096 + 1024) bytes = 7.5 MiB stay.
    expect(fitWithTableByRow(answer(12000), facts(11), 8000, false).chosen!.host!.selfMib).toBe(12000 - 11 * 1024 + 8);
    expect(fitWithTableByRow(answer(12000), facts(11), 16000, false).chosen!.host!.selfMib).toBe(12000);
    // One pool: the GPU's share counts against the same RAM.
    expect(fitWithTableByRow(answer(12000, 8000), facts(11), 16000, true).chosen!.host!.selfMib).toBe(
      12000 - 11 * 1024 + 8
    );
  });
  it("leaves a model without such a table as it is", () => {
    expect(fitWithTableByRow(answer(12000), facts(0), 8000, false).chosen!.host!.selfMib).toBe(12000);
  });
});

describe("lazyChangesLoad", () => {
  it("is false only where llama.cpp reads the table by row unasked", () => {
    expect(lazyChangesLoad(facts(11), shared(20), "vulkan")).toBe(true);
    expect(lazyChangesLoad(facts(11), shared(20), "metal")).toBe(false);
    expect(lazyChangesLoad(facts(11), discrete(20, 8), "vulkan")).toBe(false);
    expect(lazyChangesLoad(facts(3), discrete(20, 8), "vulkan")).toBe(true);
  });
});

describe("freeMemoryFor", () => {
  const before = { ram_free_before_mib: 20000, vram_free_before_mib: 7000 };
  it("takes a card's own memory, and none for a GPU working in RAM", () => {
    expect(freeMemoryFor({ gpu: [{ model: "AMD Radeon RX 6600 XT", vendor: "AMD" }] }, "vulkan", before)).toEqual({
      ramMib: 20000,
      vramMib: 7000,
      shared: false,
    });
    expect(freeMemoryFor({ gpu: [{ model: "Apple M4" }], unified_memory: true }, "metal", before)).toEqual({
      ramMib: 20000,
      vramMib: null,
      shared: true,
    });
    expect(freeMemoryFor({}, "cpu", before).shared).toBe(true);
  });
});

describe("testLoadArgs", () => {
  const dirs: string[] = [];
  afterEach(() => {
    clearBinaryProbeCache();
    vi.restoreAllMocks();
    for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true });
  });
  const base = {
    binaryPath: "/bin/llama-server",
    item: { n_gpu_layers: 99, n_cpu_moe: 0, cache_type_k: "f16", cache_type_v: "f16" },
    ctx: 4096,
    backend: "vulkan" as const,
    hardware: {},
    before: { ram_free_before_mib: 1, vram_free_before_mib: null },
  };

  it("adds nothing on a build without the flag or for a file it cannot read", async () => {
    const dir = mkdtempSync(join(tmpdir(), "llamatoaster-plan-"));
    dirs.push(dir);
    const modelPath = join(dir, "m.gguf");
    writeFileSync(modelPath, "not a gguf");
    setHelpTextForTest(base.binaryPath, "--load-mode\n");
    expect(await testLoadArgs({ ...base, modelPath })).toEqual({ args: [] });
    clearBinaryProbeCache();
    setHelpTextForTest(base.binaryPath, "--load-mode\n--lazy-mode MODE\n");
    expect(await testLoadArgs({ ...base, modelPath })).toEqual({ args: [] });
  });
});

describe("joinNotes", () => {
  it("joins what is there", () => {
    expect(joinNotes(undefined, undefined)).toBeUndefined();
    expect(joinNotes("a", undefined, "b")).toBe("a | b");
  });
});
