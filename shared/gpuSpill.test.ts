import { describe, expect, it } from "vitest";
import {
  buildSpillAnchor,
  measureGpuSpill,
  measureGrowthSpill,
  measureSpillOverBaseline,
  spillBaselineFromAnchor,
  spillBaselineKey,
  UNMEASURED_GPU_SPILL,
  withAnchorControl,
  type MeasuredLoad,
  type MemoryReading,
  type SpillAnchor,
} from "./gpuSpill.js";

// Real loads, 2026-09-14: Qwen3.6-35B-A3B-UD-IQ4_NL on a Radeon RX 6600 XT
// (8176MiB), Vulkan, llama.cpp b10956. deviceMib and contextMib are sums of
// llama.cpp's own "<device> <kind> buffer size" lines; dedicated is the
// process's WDDM Dedicated Usage once loaded.
const LOADS: {
  load: string;
  deviceMib: number;
  contextMib: number;
  dedicated: number;
  cause: "layers" | "cache" | null;
}[] = [
  { load: "1024 tok, 0 layers", deviceMib: 274.5, contextMib: 274.5, dedicated: 279.75, cause: null },
  { load: "1024 tok, 4 layers", deviceMib: 2001.57, contextMib: 263.01, dedicated: 2017.33, cause: null },
  { load: "1024 tok, 8 layers", deviceMib: 3634.7, contextMib: 215.51, dedicated: 2806.27, cause: "layers" },
  { load: "1024 tok, 10 layers", deviceMib: 4439.46, contextMib: 217.51, dedicated: 3102.77, cause: "layers" },
  { load: "1024 tok, 12 layers", deviceMib: 5251.33, contextMib: 217.51, dedicated: 4463.16, cause: "layers" },
  { load: "1024 tok, 15 layers", deviceMib: 6462.03, contextMib: 219.51, dedicated: 4623.1, cause: "layers" },
  { load: "16384 tok, 15 layers", deviceMib: 6607.52, contextMib: 365, dedicated: 4743.73, cause: "layers" },
  { load: "32768 tok, 15 layers", deviceMib: 6783.52, contextMib: 541, dedicated: 4773.48, cause: "layers" },
  { load: "65536 tok, 15 layers", deviceMib: 7135.52, contextMib: 893, dedicated: 4870.98, cause: "layers" },
  { load: "262144 tok, 15 layers", deviceMib: 9359.52, contextMib: 3117, dedicated: 5056.43, cause: "layers" },
  { load: "262144 tok, 0 layers", deviceMib: 1069, contextMib: 1069, dedicated: 822.35, cause: "cache" },
  { load: "262144 tok, 4 layers", deviceMib: 3319.56, contextMib: 1581, dedicated: 3085.23, cause: "cache" },
];

describe("measureGpuSpill", () => {
  it.each(LOADS)("$load", ({ deviceMib, contextMib, dedicated, cause }) => {
    const v = measureGpuSpill({ buffers: { deviceMib, contextMib }, dedicatedMib: dedicated, dedicatedJitterMib: 0 });
    expect(v.measured).toBe(true);
    expect(v.spilled).toBe(cause != null);
    expect(v.cause).toBe(cause);
  });

  it("reports the signed difference, so a clean load reads below zero", () => {
    const v = measureGpuSpill({
      buffers: { deviceMib: 2001.57, contextMib: 263.01 },
      dedicatedMib: 2017.33,
      dedicatedJitterMib: 0,
    });
    expect(v.inSystemRamMib!).toBeCloseTo(-15.76, 2);
  });

  // The only tolerance is what the counter itself could not resolve on this load.
  it("does not call a difference within the counter's own movement a spill", () => {
    const buffers = { deviceMib: 2000, contextMib: 263 };
    expect(measureGpuSpill({ buffers, dedicatedMib: 1950, dedicatedJitterMib: 60 })).toMatchObject({
      spilled: false,
      jitterMib: 60,
    });
    expect(measureGpuSpill({ buffers, dedicatedMib: 1950, dedicatedJitterMib: 40 })).toMatchObject({
      spilled: true,
      cause: "cache",
    });
  });

  it("files a spill under the layers only once it outgrows every context-sized buffer", () => {
    const buffers = { deviceMib: 5000, contextMib: 1000 };
    expect(measureGpuSpill({ buffers, dedicatedMib: 3999, dedicatedJitterMib: 0 }).cause).toBe("layers");
    expect(measureGpuSpill({ buffers, dedicatedMib: 4001, dedicatedJitterMib: 0 }).cause).toBe("cache");
  });

  // A real rerun of 8 layers at 1,024 tokens through the worker's own code put
  // only 189MiB in system RAM -- less than that context's 216MiB of buffers --
  // but 1,024 tokens is the smallest context the probe tries.
  it("files any spill at the smallest context under the layers", () => {
    const input = { buffers: { deviceMib: 3634.7, contextMib: 215.51 }, dedicatedMib: 3446, dedicatedJitterMib: 2 };
    expect(measureGpuSpill(input).cause).toBe("cache");
    expect(measureGpuSpill({ ...input, atSmallestContext: true })).toMatchObject({ spilled: true, cause: "layers" });
  });

  it("does not turn a clean load at the smallest context into a spill", () => {
    const input = { buffers: { deviceMib: 2001.57, contextMib: 263.01 }, dedicatedMib: 2017, dedicatedJitterMib: 0 };
    expect(measureGpuSpill({ ...input, atSmallestContext: true })).toMatchObject({ spilled: false, cause: null });
  });

  it("treats a missing or negative jitter as a counter that did not move", () => {
    const buffers = { deviceMib: 2000, contextMib: 263 };
    expect(measureGpuSpill({ buffers, dedicatedMib: 1990, dedicatedJitterMib: null })).toMatchObject({
      spilled: true,
      jitterMib: 0,
    });
    expect(measureGpuSpill({ buffers, dedicatedMib: 1990, dedicatedJitterMib: -5 })).toMatchObject({
      spilled: true,
      jitterMib: 0,
    });
  });

  it.each([
    ["no buffer report", { buffers: null, dedicatedMib: 2000, dedicatedJitterMib: 0 }],
    [
      "no per-process VRAM reading",
      { buffers: { deviceMib: 3634.7, contextMib: 215.51 }, dedicatedMib: null, dedicatedJitterMib: null },
    ],
    ["nothing placed on a GPU", { buffers: { deviceMib: 0, contextMib: 0 }, dedicatedMib: 0, dedicatedJitterMib: 0 }],
  ])("is unmeasured, never clean, with %s", (_label, input) => {
    expect(measureGpuSpill(input)).toEqual(UNMEASURED_GPU_SPILL);
  });
});

describe("measureGrowthSpill", () => {
  // Real loads, 2026-09-16: Qwen3.8-27B-UD-Q5_K_M on the same RX 6600 XT, Vulkan,
  // llama.cpp b11009, 1,024 tokens unless noted. Claim is llama.cpp's buffer
  // report; dedicated and shared are the process's WDDM counters.
  const ready = { fromMs: 1000, toMs: 4500 };
  const work = { fromMs: 4500, toMs: 30_000 };
  const READY_AT = [2000, 3000, 4000];
  const WORK_AT = [6000, 10_000, 14_000, 18_000, 22_000, 26_000, 29_000];

  function load(
    claim: number,
    contextMib: number,
    dedicated: number,
    shared: number | null,
    over: { ready?: [number, number | null][]; work?: [number, number | null][] } = {}
  ): MeasuredLoad {
    const readings: MemoryReading[] = [
      ...(over.ready ?? READY_AT.map(() => [dedicated, shared] as [number, number | null])).map(([d, sh], i) => ({
        atMs: READY_AT[i],
        dedicatedMib: d,
        sharedMib: sh,
      })),
      ...(over.work ?? WORK_AT.map(() => [dedicated, shared] as [number, number | null])).map(([d, sh], i) => ({
        atMs: WORK_AT[i],
        dedicatedMib: d,
        sharedMib: sh,
      })),
    ];
    return { buffers: { deviceMib: claim, contextMib }, readings, ready, work };
  }

  const A = load(1233, 240, 1005, 1272);
  const anchor = withAnchorControl(buildSpillAnchor(A)!, A);

  it("reads a load that grew in VRAM and not in shared as clean", () => {
    expect(measureGrowthSpill({ ...load(1841, 244, 1616, 1272), atSmallestContext: true }, anchor)).toMatchObject({
      measured: true,
      spilled: false,
      sharedGrowthMib: 0,
      unlandedGrowthMib: -3,
    });
  });

  it("fails a load whose shared growth and unlanded claim agree, filed under the layers at the smallest context", () => {
    const v = measureGrowthSpill({ ...load(3330, 246, 2972, 1417), atSmallestContext: true }, anchor);
    expect(v).toMatchObject({
      spilled: true,
      sharedGrowthMib: 145,
      unlandedGrowthMib: 130,
      inSystemRamMib: 130,
      cause: "layers",
    });
    // The two accounts disagree by 15: that is the whole tolerance on steady readings.
    expect(v.jitterMib).toBe(15);
  });

  it("does not call overhead growing in shared a spill while dedicated took the whole claim", () => {
    expect(measureGrowthSpill(load(2228, 240, 2008, 2267), anchor)).toMatchObject({
      spilled: false,
      sharedGrowthMib: 995,
      unlandedGrowthMib: -8,
    });
  });

  it("stays clean when a buffer moved back into VRAM at a larger context", () => {
    // 262,144 tokens, 5 layers: the compute buffer is resident here, d goes negative.
    expect(measureGrowthSpill(load(4323, 3452, 4347, 1292), anchor)).toMatchObject({
      spilled: false,
      sharedGrowthMib: 20,
      unlandedGrowthMib: -252,
    });
  });

  it("files a spill no larger than the context's own growth over the anchor under the cache", () => {
    expect(measureGrowthSpill(load(6239, 3452, 5503, 2062), anchor)).toMatchObject({
      spilled: true,
      inSystemRamMib: 508,
      cause: "cache",
    });
  });

  it("widens every tolerance by how far the anchor's second load differed", () => {
    const noisy = withAnchorControl(buildSpillAnchor(A)!, load(1233, 240, 999, 1272));
    expect(noisy.work?.noiseMib).toBe(6);
    const v = measureGrowthSpill(load(1841, 244, 1616, 1275), noisy);
    // s +3 against d -3 disagree by 6, plus the anchor noise of 6.
    expect(v.jitterMib).toBe(6 + 6);
  });

  it("judges the hold on its last reading, so memory still paging in after load is not a spill", () => {
    const paging = load(1841, 244, 1616, 1272, {
      ready: [
        [1300, 1500],
        [1500, 1300],
        [1616, 1272],
      ],
    });
    expect(measureGrowthSpill(paging, anchor).readyPhase).toMatchObject({
      measured: true,
      spilled: false,
      unlandedGrowthMib: -3,
    });
  });

  it("judges work on the median of paired readings, so a jump for a minority of it widens the tolerance", () => {
    const jump: [number, number][] = [
      [1616, 1272],
      [1616, 1272],
      [1616, 1272],
      [1616, 1272],
      [1616, 1272],
      [1400, 1488],
      [1400, 1488],
    ];
    const v = measureGrowthSpill(load(1841, 244, 1616, 1272, { work: jump }), anchor).workPhase;
    expect(v).toMatchObject({ spilled: false, unlandedGrowthMib: -3, sharedGrowthMib: 0 });
    // The two accounts disagree by 3 at the median; the jump moved both by 216.
    expect(v.jitterMib).toBe(3 + 216);
  });

  it("uses the unlanded claim alone where there is no shared counter", () => {
    const noShared = withAnchorControl(buildSpillAnchor(load(1233, 240, 1005, null))!, load(1233, 240, 1005, null));
    expect(measureGrowthSpill(load(3330, 246, 2972, null), noShared)).toMatchObject({
      spilled: true,
      sharedGrowthMib: null,
      inSystemRamMib: 130,
      jitterMib: 0,
    });
  });

  it("is unmeasured without an anchor, and there is no anchor without a buffer report", () => {
    expect(measureGrowthSpill(load(3330, 246, 2972, 1417), null)).toMatchObject({ measured: false, spilled: false });
    expect(buildSpillAnchor({ ...A, buffers: null })).toBeNull();
  });
});

describe("measureGrowthSpill under --load-mode mlock", () => {
  // Measured 2026-10-31: RX 6600 XT, Vulkan, b11840, gemma-4-12b Q8_0, 1,024 tokens.
  // With mmap off the weights left on the CPU sit in the GPU's pinned host buffer,
  // which WDDM counts as shared, so shared barely moves while real spill grows.
  const load = (claim: number, pin: number, ded: number, shared: number): MeasuredLoad => ({
    buffers: { deviceMib: claim, contextMib: 200, hostPinnedMib: pin },
    readings: [{ atMs: 1500, dedicatedMib: ded, sharedMib: shared }],
    ready: { fromMs: 1000, toMs: 2000 },
    work: null,
  });
  const anchor = buildSpillAnchor(load(1170, 12101, 1227.6, 12101.7));

  it.each([
    { layers: 15, claim: 4492, pin: 8866, ded: 1649.4, shared: 11797, spill: 2900 },
    { layers: 25, claim: 6854, pin: 6577, ded: 1950.9, shared: 11570.4, spill: 4960 },
    { layers: 42, claim: 10881, pin: 2661, ded: 2069.7, shared: 11570.9, spill: 8868 },
  ])("still sees the spill at $layers layers", ({ claim, pin, ded, shared, spill }) => {
    const v = measureGrowthSpill(load(claim, pin, ded, shared), anchor);
    expect(v.spilled).toBe(true);
    expect(v.inSystemRamMib!).toBeCloseTo(spill, -1);
  });

  // Measured 2026-12-02: RX 6600 XT, ROCm b12849, flint-UD-Q4_K_XL at 65,536
  // tokens, anchor -ngl 12 at 1,024. Shared memory stops at the adapter's limit
  // (16,346 MiB, half of RAM): the anchor's 4,049 MiB pinned chunk and the
  // rung's two (4,032 + 3,968) were refused, landed in ordinary RAM, and were
  // still reported as ROCm_Host. parseGpuBufferReport nets them out.
  it("squares shared with the pinned report once refused chunks are netted out", () => {
    const rocm = (claim: number, pin: number, ded: number, shared: number): MeasuredLoad => ({
      ...load(claim, pin, ded, shared),
      buffers: { deviceMib: claim, contextMib: 200, hostPinnedMib: pin },
    });
    const a = buildSpillAnchor(rocm(5470, 18778 - 4049, 5781, 14811))!;
    // ladder73: clean -- before the netting s read -3951 and the tolerance 3960, blind to any spill.
    expect(measureGrowthSpill(rocm(3022, 22782 - 8000, 3324, 14864), a)).toMatchObject({
      spilled: false,
      sharedGrowthMib: 0,
      unlandedGrowthMib: 9,
      jitterMib: 9,
    });
    // The same rung with 1 GiB of it really in system RAM is caught.
    expect(measureGrowthSpill(rocm(3022, 22782 - 8000, 2324, 15888), a)).toMatchObject({ spilled: true });
  });

  it("calls a load unmeasured when pinned memory was refused in an unknown amount", () => {
    const vk = (unsized: number): MeasuredLoad => ({
      ...load(4492, 8866, 1649.4, 11797),
      buffers: { deviceMib: 4492, contextMib: 200, hostPinnedMib: 8866, pinnedRefusalsUnsized: unsized },
    });
    expect(measureGrowthSpill(vk(2), anchor)).toMatchObject({ measured: false, spilled: false });
    const blindAnchor = buildSpillAnchor(vk(1))!;
    expect(measureGrowthSpill(load(4492, 8866, 1649.4, 11797), blindAnchor).measured).toBe(false);
  });

  it("does not call pinned host memory leaving shared a spill, or hide one behind it", () => {
    // Uncorrected, s here would read -304 and min(s, d) could never fire.
    expect(measureGrowthSpill(load(4492, 8866, 1649.4, 11797), anchor).sharedGrowthMib!).toBeCloseTo(2930, 0);
    // All of the claim landed in VRAM: no spill, whatever moved in shared.
    expect(measureGrowthSpill(load(4492, 8866, 4560, 8870), anchor).spilled).toBe(false);
  });

  it("changes nothing when no host buffer moved", () => {
    const plain = (claim: number, ded: number, shared: number): MeasuredLoad => ({
      buffers: { deviceMib: claim, contextMib: 200 },
      readings: [{ atMs: 1500, dedicatedMib: ded, sharedMib: shared }],
      ready: { fromMs: 1000, toMs: 2000 },
      work: null,
    });
    const v = measureGrowthSpill(plain(4492, 1614.8, 2963.3), buildSpillAnchor(plain(1170, 1180.4, 33.8)));
    expect(v.sharedGrowthMib!).toBeCloseTo(2929.5, 1);
    expect(v.spilled).toBe(true);
  });
});

const claimed = (deviceMib: number, contextMib: number, hostPinnedMib = 0) => ({
  deviceMib,
  contextMib,
  hostPinnedMib,
});

// Real loads, 2026-11-02: a 7.5B gemma4 Q2_K file (42 layers) on a GeForce MX150
// (2GiB), CUDA, llama.cpp b12040, llama-bench with a 512-token prompt. Claim is
// llama.cpp's buffer report (model + KV + compute), dedicated the process's WDDM
// counter at peak. Weights past layer 24 land in system RAM while dedicated stops
// at 1953MiB, yet buffers minus dedicated reads below zero until 43. Shared was
// noted, not kept per row: 110MiB, growing by about one layer (41MiB) per layer
// past 24, which is what the shared column here is built from.
describe("a baseline outside llama.cpp's buffers: CUDA", () => {
  const ROWS: { ngl: number; claim: number; contextMib: number; dedicated: number; spilled: boolean }[] = [
    { ngl: 2, claim: 337, contextMib: 17, dedicated: 1013, spilled: false },
    { ngl: 14, claim: 820, contextMib: 17, dedicated: 1495, spilled: false },
    { ngl: 20, claim: 1066, contextMib: 20, dedicated: 1739, spilled: false },
    { ngl: 24, claim: 1232, contextMib: 26, dedicated: 1905, spilled: false },
    { ngl: 26, claim: 1324, contextMib: 31, dedicated: 1931, spilled: true },
    { ngl: 32, claim: 1582, contextMib: 41, dedicated: 1953, spilled: true },
    { ngl: 40, claim: 1923, contextMib: 55, dedicated: 1954, spilled: true },
    { ngl: 43, claim: 2101, contextMib: 59, dedicated: 1946, spilled: true },
  ];
  // The anchor: 2 layers, 1013MiB dedicated against a 337MiB claim.
  const anchor: SpillAnchor = {
    claimMib: 337,
    contextMib: 17,
    ready: { dedicatedMib: 1013, sharedMib: 110, movementMib: 1, noiseMib: 2 },
    work: null,
  };

  it("reads 40 layers with 634MiB in system RAM as clean against zero -- the blind spot", () => {
    const row = ROWS.find((r) => r.ngl === 40)!;
    const v = measureGpuSpill({
      buffers: claimed(row.claim, row.contextMib),
      dedicatedMib: row.dedicated,
      dedicatedJitterMib: 1,
    });
    expect(v).toMatchObject({ spilled: false, inSystemRamMib: -31 });
  });

  it.each(ROWS)(
    "judges $ngl layers against the anchor's baseline",
    ({ ngl, claim, contextMib, dedicated, spilled }) => {
      const v = measureSpillOverBaseline({
        buffers: claimed(claim, contextMib),
        dedicatedMib: dedicated,
        sharedMib: 110 + 41 * Math.max(0, ngl - 24),
        jitterMib: 1,
        baseline: spillBaselineFromAnchor(anchor)!,
      });
      expect(v).toMatchObject({ measured: true, spilled });
      if (ngl === 40) expect(v).toMatchObject({ inSystemRamMib: 645, cause: "layers" });
    }
  );
});

// Real loads, 2026-12-26: Radeon RX 6600 XT, Vulkan, b13412, one llama-server each,
// started the way the Serve page starts it. MiB, before the first request.
describe("a baseline outside llama.cpp's buffers: Vulkan", () => {
  const QWEN: SpillAnchor = {
    claimMib: 251.39,
    contextMib: 68.81,
    hostPinnedMib: 546.35,
    ready: { dedicatedMib: 258.38, sharedMib: 547.38, movementMib: 0, noiseMib: 0 },
    work: null,
  };
  const GEMMA: SpillAnchor = {
    claimMib: 391.26,
    contextMib: 76.25,
    hostPinnedMib: 3621.39,
    ready: { dedicatedMib: 410.95, sharedMib: 3622.44, movementMib: 0, noiseMib: 0 },
    work: null,
  };
  it.each([
    {
      load: "Qwen2.5 1.5B, 0 layers",
      anchor: QWEN,
      claim: 78,
      ctx: 78,
      pinned: 23,
      dedicated: 80,
      shared: 24,
      spilled: false,
    },
    {
      load: "Qwen2.5 1.5B, 10 layers",
      anchor: QWEN,
      claim: 480,
      ctx: 150,
      pinned: 24,
      dedicated: 488,
      shared: 24,
      spilled: false,
    },
    {
      load: "Qwen2.5 1.5B, all layers",
      anchor: QWEN,
      claim: 933,
      ctx: 294,
      pinned: 24,
      dedicated: 944,
      shared: 24,
      spilled: false,
    },
    {
      load: "Qwen2.5 1.5B, all layers, mlock",
      anchor: QWEN,
      claim: 933,
      ctx: 294,
      pinned: 97,
      dedicated: 944,
      shared: 98,
      spilled: false,
    },
    {
      load: "Qwen2.5 1.5B, 131k context",
      anchor: QWEN,
      claim: 4413,
      ctx: 3774,
      pinned: 144,
      dedicated: 4438,
      shared: 144,
      spilled: false,
    },
    {
      load: "Qwen2.5 1.5B, 200k context",
      anchor: QWEN,
      claim: 6370,
      ctx: 5731,
      pinned: 211,
      dedicated: 4448,
      shared: 2167,
      spilled: true,
    },
    {
      load: "Qwen2.5 1.5B, 240k context",
      anchor: QWEN,
      claim: 7501,
      ctx: 6862,
      pinned: 250,
      dedicated: 4725,
      shared: 3065,
      spilled: true,
    },
    {
      load: "Gemma 4 E2B, 12 layers",
      anchor: GEMMA,
      claim: 833,
      ctx: 92,
      pinned: 182,
      dedicated: 884,
      shared: 183,
      spilled: false,
    },
    {
      load: "Gemma 4 E2B, all layers",
      anchor: GEMMA,
      claim: 1577,
      ctx: 161,
      pinned: 43,
      dedicated: 1634,
      shared: 44,
      spilled: false,
    },
  ])("$load", ({ anchor, claim, ctx, pinned, dedicated, shared, spilled }) => {
    const v = measureSpillOverBaseline({
      buffers: claimed(claim, ctx, pinned),
      dedicatedMib: dedicated,
      sharedMib: shared,
      jitterMib: 1,
      baseline: spillBaselineFromAnchor(anchor)!,
    });
    expect(v).toMatchObject({ measured: true, spilled, cause: spilled ? "cache" : null });
  });
});

describe("measureSpillOverBaseline", () => {
  const baseline = { mib: 100, sharedMib: 50, toleranceMib: 2 };
  const load = { buffers: claimed(1000, 200, 30), dedicatedMib: 700, sharedMib: 480, jitterMib: 1, baseline };

  it("takes the smaller of the two accounts, and their disagreement as tolerance", () => {
    // dedicated is 400 short, shared grew by 400
    expect(measureSpillOverBaseline(load)).toMatchObject({
      spilled: true,
      inSystemRamMib: 400,
      jitterMib: 3,
      cause: "layers",
    });
    expect(measureSpillOverBaseline({ ...load, sharedMib: 380 })).toMatchObject({
      spilled: true,
      inSystemRamMib: 300,
      jitterMib: 103,
      cause: "cache",
    });
  });

  it("is clean when only one of them moved", () => {
    expect(measureSpillOverBaseline({ ...load, sharedMib: 80 })).toMatchObject({ measured: true, spilled: false });
    expect(measureSpillOverBaseline({ ...load, dedicatedMib: 1100 })).toMatchObject({ measured: true, spilled: false });
  });

  it("measures nothing without shared memory, a buffer report, or the size of refused pinned memory", () => {
    expect(measureSpillOverBaseline({ ...load, sharedMib: null }).measured).toBe(false);
    expect(measureSpillOverBaseline({ ...load, buffers: null }).measured).toBe(false);
    expect(measureSpillOverBaseline({ ...load, buffers: { ...load.buffers, pinnedRefusalsUnsized: 1 } }).measured).toBe(
      false
    );
  });
});

describe("spillBaselineFromAnchor", () => {
  const ready = { dedicatedMib: 1013, sharedMib: 140, movementMib: 1, noiseMib: 2 };
  const anchor: SpillAnchor = { claimMib: 337, contextMib: 17, hostPinnedMib: 30, ready, work: null };

  it("is what the anchor held beyond llama.cpp's report, with its movement and noise as tolerance", () => {
    expect(spillBaselineFromAnchor(anchor)).toEqual({ mib: 676, sharedMib: 110, toleranceMib: 3 });
  });

  it("falls back to the work phase when the ready hold was not measured", () => {
    const work = { dedicatedMib: 1020, sharedMib: 141, movementMib: 4, noiseMib: 0 };
    expect(spillBaselineFromAnchor({ ...anchor, ready: null, work })).toEqual({
      mib: 683,
      sharedMib: 111,
      toleranceMib: 4,
    });
  });

  it("never lowers the claim", () => {
    expect(spillBaselineFromAnchor({ ...anchor, ready: { ...ready, dedicatedMib: 300 } })?.mib).toBe(0);
  });

  it("is null with no anchor, no reading, no shared memory, or an unknown amount of pinned memory", () => {
    expect(spillBaselineFromAnchor(null)).toBeNull();
    expect(spillBaselineFromAnchor({ ...anchor, ready: null })).toBeNull();
    expect(spillBaselineFromAnchor({ ...anchor, ready: { ...ready, sharedMib: null } })).toBeNull();
    expect(spillBaselineFromAnchor({ ...anchor, pinnedUnknown: true })).toBeNull();
  });
});

it("keys a baseline by file, backend, GPU and build", () => {
  const parts = { modelPath: "C:/models/a.gguf", backend: "cuda", gpuName: "GeForce MX150", buildTag: "b12040" };
  const key = spillBaselineKey(parts);
  expect(spillBaselineKey({ ...parts })).toBe(key);
  for (const other of [
    { modelPath: "C:/models/b.gguf" },
    { backend: "vulkan" },
    { gpuName: "UHD 620" },
    { gpuName: null },
    { buildTag: "b12038" },
  ]) {
    expect(spillBaselineKey({ ...parts, ...other })).not.toBe(key);
  }
});
