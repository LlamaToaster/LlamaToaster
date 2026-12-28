import { describe, expect, it } from "vitest";
import {
  cleanRendererName,
  hiddenModel,
  integratedFromType,
  looksUnified,
  memoryPicture,
  vramFromHeaps,
  withTensorLimit,
} from "./hardware";
import { DEFAULT_SETTINGS, type GpuInfo } from "./settings";
import type { HelperGpu } from "./helper";
import { vramKey } from "./vramMemory";

describe("cleanRendererName", () => {
  it("names the Apple chip from ANGLE's Metal renderer string (Mac)", () => {
    expect(cleanRendererName("ANGLE (Apple, ANGLE Metal Renderer: Apple M1 Pro, Version 27.2.1 (Build 26B131))")).toBe(
      "Apple M1 Pro"
    );
  });
  it("keeps the card name from ANGLE's Direct3D strings", () => {
    expect(
      cleanRendererName(
        "ANGLE (NVIDIA, NVIDIA GeForce MX150 (0x00001D10) Direct3D11 vs_5_0 ps_5_0, D3D11-32.0.15.8266)"
      )
    ).toBe("NVIDIA GeForce MX150");
    expect(cleanRendererName("ANGLE (AMD, AMD Radeon RX 6600 XT (0x000073FF) Direct3D11 vs_5_0 ps_5_0, D3D11)")).toBe(
      "AMD Radeon RX 6600 XT"
    );
  });
});

describe("looksUnified", () => {
  it("treats Apple silicon as unified memory, from the chip name or the vendor", () => {
    expect(
      looksUnified(
        cleanRendererName("ANGLE (Apple, ANGLE Metal Renderer: Apple M1 Pro, Version 27.2.1 (Build 26B131))"),
        null
      )
    ).toBe(true);
    expect(looksUnified("ANGLE", "Apple")).toBe(true);
  });
  it("treats integrated GPUs that share system RAM as unified", () => {
    expect(looksUnified("Intel(R) UHD Graphics 620", null)).toBe(true);
    expect(looksUnified("Intel(R) Arc(TM) 140V GPU", null)).toBe(true);
    expect(looksUnified("AMD Radeon(TM) Graphics", null)).toBe(true);
    expect(looksUnified("AMD Radeon 780M Graphics", null)).toBe(true);
    expect(looksUnified("AMD Radeon 8060S Graphics", null)).toBe(true); // Strix Halo
    expect(looksUnified("AMD Radeon 8050S Graphics", null)).toBe(true);
    expect(looksUnified("NVIDIA GB10", "NVIDIA")).toBe(true); // DGX Spark
  });
  it("does not treat discrete cards as unified, even where the iGPU patterns would match them", () => {
    expect(looksUnified("NVIDIA GeForce MX150", "NVIDIA")).toBe(false);
    expect(looksUnified("AMD Radeon RX 6600 XT", null)).toBe(false);
    expect(looksUnified("Intel(R) Arc(TM) A770 Graphics", null)).toBe(false);
    expect(looksUnified("Intel(R) Arc(TM) B580 Graphics", null)).toBe(false);
    expect(looksUnified("AMD Radeon RX Vega 64", null)).toBe(false);
  });
});

describe("hiddenModel: Firefox's stand-ins for the real card", () => {
  const d3d = (vendor: string, card: string) => `ANGLE (${vendor}, ${card} Direct3D11 vs_5_0 ps_5_0), or similar`;
  it("keeps the maker and the kind of GPU, never the stand-in's model", () => {
    expect(hiddenModel(d3d("NVIDIA", "NVIDIA GeForce GTX 980"))).toEqual({
      name: "NVIDIA graphics card",
      unified: false,
    });
    expect(hiddenModel(d3d("AMD", "Radeon R9 200 Series"))).toEqual({ name: "AMD graphics card", unified: false });
    expect(hiddenModel(d3d("AMD", "Radeon HD 3200 Graphics"))).toEqual({
      name: "AMD integrated graphics",
      unified: true,
    });
    expect(hiddenModel(d3d("Intel", "Intel(R) HD Graphics 400"))).toEqual({
      name: "Intel integrated graphics",
      unified: true,
    });
    expect(hiddenModel(d3d("Intel", "Intel(R) Arc(TM) A750 Graphics"))).toEqual({
      name: "Intel graphics card",
      unified: false,
    });
    expect(hiddenModel("Apple M1, or similar")).toEqual({ name: "Apple silicon", unified: true });
  });
  it("leaves real names and software renderers alone", () => {
    expect(hiddenModel("ANGLE (AMD, AMD Radeon RX 6600 XT (0x000073FF) Direct3D11 vs_5_0 ps_5_0, D3D11)")).toBeNull();
    expect(hiddenModel("llvmpipe, or similar")).toBeNull();
  });
  it("gives a name a VRAM size can be remembered under", () => {
    for (const card of ["NVIDIA GeForce GTX 980", "Radeon R9 200 Series", "Intel(R) HD Graphics"])
      expect(vramKey(hiddenModel(d3d("x", card))!.name)).toBeTruthy();
  });
});

describe("memoryPicture: RAM the browser can't read (Firefox)", () => {
  const none = { totalMib: null, availableMib: null };
  const typed = { ...DEFAULT_SETTINGS, ramMib: 32768 };
  const card: GpuInfo = {
    name: "NVIDIA graphics card",
    vendor: null,
    architecture: null,
    unified: false,
    noGpu: false,
    vramMib: null,
    modelHidden: true,
    detectedAt: 0,
  };
  it("counts the typed size as free, and any reading beats it", () => {
    expect(memoryPicture(card, none, typed)).toMatchObject({ ramTotalMib: 32768, ramAvailableMib: 32768 });
    expect(memoryPicture(card, { totalMib: 16384, availableMib: 9000 }, typed)).toMatchObject({
      ramTotalMib: 16384,
      ramAvailableMib: 9000,
    });
  });
  it("uses the Hugging Face profile's size until one is typed", () => {
    const listed = { ...DEFAULT_SETTINGS, hfRamMib: 65536 };
    expect(memoryPicture(card, none, listed)).toMatchObject({ ramTotalMib: 65536, ramAvailableMib: 65536 });
    expect(memoryPicture(card, none, { ...listed, ramMib: 32768 })).toMatchObject({ ramTotalMib: 32768 });
    expect(memoryPicture(card, { totalMib: 16384, availableMib: 9000 }, listed)).toMatchObject({ ramTotalMib: 16384 });
  });
  it("leaves shared memory unknown until there is a size", () => {
    const shared = { ...card, name: "Intel integrated graphics", unified: true };
    expect(memoryPicture(shared, none, DEFAULT_SETTINGS)).toMatchObject({
      kind: "unified",
      vramUnknown: true,
      ramTotalMib: null,
    });
    expect(memoryPicture(shared, none, typed)).toMatchObject({ vramUnknown: false, deviceTotalMib: 32768 });
  });
});

describe("vramFromHeaps", () => {
  it("sums the device-local heaps, in MiB (Brave with WebGPU developer features, RX 6600 XT)", () => {
    expect(
      vramFromHeaps([
        { size: 8541933568, properties: 1 },
        { size: 17140492288, properties: 30 },
      ])
    ).toBe(8146);
  });
  it("is null without heap data or without a device-local heap", () => {
    expect(vramFromHeaps(undefined)).toBeNull();
    expect(vramFromHeaps([])).toBeNull();
    expect(vramFromHeaps([{ size: 17140492288, properties: 30 }])).toBeNull();
  });
});

describe("integratedFromType", () => {
  it("reads WebGPU's adapter type, and says nothing when it is not given", () => {
    expect(integratedFromType("integrated GPU")).toBe(true);
    expect(integratedFromType("discrete GPU")).toBe(false);
    expect(integratedFromType(undefined)).toBeNull();
  });
});

describe("memoryPicture: where the VRAM total comes from", () => {
  const gpu: GpuInfo = {
    name: "AMD Radeon RX 6600 XT",
    vendor: "amd",
    architecture: "rdna-2",
    unified: false,
    noGpu: false,
    vramMib: 8146,
    detectedAt: 0,
  };
  const noBrowser: GpuInfo = { ...gpu, vramMib: null };
  const ram = { totalMib: 32768, availableMib: 20000 };
  it("the browser's reading is the total, and the whole card counts as free", () => {
    const m = memoryPicture(gpu, ram, DEFAULT_SETTINGS);
    expect(m.kind).toBe("vram");
    expect(m.deviceTotalMib).toBe(8146);
    expect(m.deviceFreeMib).toBe(8146);
    expect(m.vramUnknown).toBe(false);
    expect(m.measured).toBe(false);
    expect(m.totalFromBrowser).toBe(true);
    expect(m.totalFromSaved).toBeUndefined();
  });
  it("the browser's reading beats a remembered size", () => {
    const m = memoryPicture(gpu, ram, DEFAULT_SETTINGS, null, { mib: 12288, source: "hf" });
    expect(m.deviceTotalMib).toBe(8146);
    expect(m.totalFromBrowser).toBe(true);
  });
  it("without a reading, a remembered size is the total and says where it came from", () => {
    const hf = memoryPicture(noBrowser, ram, DEFAULT_SETTINGS, null, { mib: 8192, source: "hf" });
    expect(hf.vramUnknown).toBe(false);
    expect(hf.deviceTotalMib).toBe(8192);
    expect(hf.totalFromBrowser).toBe(false);
    expect(hf.totalFromSaved).toBe("hf");
    const typed = memoryPicture(noBrowser, ram, DEFAULT_SETTINGS, null, { mib: 4096, source: "manual" });
    expect(typed.deviceTotalMib).toBe(4096);
    expect(typed.totalFromSaved).toBe("manual");
  });
  it("in Manual the typed size beats the browser's reading and the helper's measurement", () => {
    const typed = { mib: 12288, source: "manual" as const, pinned: true };
    const m = memoryPicture(gpu, ram, DEFAULT_SETTINGS, null, typed);
    expect(m.deviceTotalMib).toBe(12288);
    expect(m.totalFromBrowser).toBe(false);
    expect(m.totalFromSaved).toBe("manual");
    const card = {
      name: "AMD Radeon RX 6600 XT",
      vendor: "AMD",
      integrated: false,
      dedicatedTotalMib: 8192,
      dedicatedUsedMib: 1000,
      sharedTotalMib: null,
      sharedUsedMib: null,
    } as HelperGpu;
    const h = memoryPicture(gpu, ram, DEFAULT_SETTINGS, card, typed);
    expect(h.measured).toBe(false);
    expect(h.deviceTotalMib).toBe(12288);
    expect(h.deviceFreeMib).toBe(12288);
  });
  it("in Manual with nothing typed yet the total is unknown", () => {
    const m = memoryPicture(gpu, ram, DEFAULT_SETTINGS, null, { mib: 0, source: "manual", pinned: true });
    expect(m.vramUnknown).toBe(true);
  });
  it("with nothing read and nothing remembered, the total stays unknown", () => {
    const m = memoryPicture(noBrowser, ram, DEFAULT_SETTINGS);
    expect(m.vramUnknown).toBe(true);
    expect(m.totalFromBrowser).toBeUndefined();
    expect(m.totalFromSaved).toBeUndefined();
  });
});

describe("memoryPicture: the card list is no longer a source", () => {
  it("a card with a name in the old list is still unknown until a source gives its size", () => {
    const gpu: GpuInfo = {
      name: "NVIDIA GeForce RTX 3060",
      vendor: null,
      architecture: null,
      unified: false,
      noGpu: false,
      vramMib: null,
      detectedAt: 0,
    };
    const m = memoryPicture(gpu, { totalMib: 32768, availableMib: 20000 }, DEFAULT_SETTINGS);
    expect(m.vramUnknown).toBe(true);
  });
});

describe("memoryPicture: Apple silicon's Metal limit", () => {
  const mac: GpuInfo = {
    name: "Apple M2 Pro",
    vendor: "apple",
    architecture: null,
    unified: true,
    noGpu: false,
    vramMib: null,
    detectedAt: 0,
  };
  const helper = (extra: Record<string, unknown> = {}) =>
    ({
      name: "Apple M2 Pro",
      vendor: "Apple",
      vendorId: 0x106b,
      deviceId: 0,
      integrated: true,
      dedicatedTotalMib: 0,
      sharedTotalMib: 32768,
      dedicatedUsedMib: null,
      sharedUsedMib: 8000,
      ...extra,
    }) as never;
  it("without a helper: the cautious older rule (two thirds below 36 GiB, three quarters above)", () => {
    expect(memoryPicture(mac, { totalMib: 32768, availableMib: 30000 }, DEFAULT_SETTINGS).deviceTotalMib).toBe(21845);
    expect(memoryPicture(mac, { totalMib: 65536, availableMib: 60000 }, DEFAULT_SETTINGS).deviceTotalMib).toBe(49152);
  });
  it("a helper that reports the macOS version gets the matching estimate", () => {
    const ram = { totalMib: 32768, availableMib: 30000 };
    expect(memoryPicture(mac, ram, DEFAULT_SETTINGS, helper({ macosVersion: "27.2.1" })).deviceTotalMib).toBe(25559);
    expect(memoryPicture(mac, ram, DEFAULT_SETTINGS, helper({ macosVersion: "14.5" })).deviceTotalMib).toBe(21845);
  });
  it("the helper's reading wins, capped at the pool", () => {
    const ram = { totalMib: 32768, availableMib: 30000 };
    expect(memoryPicture(mac, ram, DEFAULT_SETTINGS, helper({ gpuLimitMib: 28000 })).deviceTotalMib).toBe(28000);
    expect(memoryPicture(mac, ram, DEFAULT_SETTINGS, helper({ gpuLimitMib: 99999 })).deviceTotalMib).toBe(32768);
  });
  it("a helper without the field (older worker) falls back to the estimate", () => {
    expect(
      memoryPicture(mac, { totalMib: 32768, availableMib: 30000 }, DEFAULT_SETTINGS, helper()).deviceTotalMib
    ).toBe(21845);
  });
});

describe("withTensorLimit", () => {
  it("marks the cards taken for Vulkan as keeping scaled weights in RAM, with or without a limit", () => {
    const card = (name: string, maxBufferMib: number | null) =>
      ({ name, vendor: null, maxBufferMib }) as unknown as Parameters<typeof withTensorLimit>[1];
    const mem = { kind: "vram" } as Parameters<typeof withTensorLimit>[0];
    expect(withTensorLimit(mem, card("AMD Radeon RX 6600 XT", null)).noScaledOnGpu).toBe(true);
    expect(withTensorLimit(mem, card("NVIDIA GeForce RTX 4090", 2048)).noScaledOnGpu).toBeUndefined();
  });

  const vram = {
    kind: "vram" as const,
    deviceTotalMib: 8192,
    deviceFreeMib: 8192,
    ramTotalMib: 32768,
    ramAvailableMib: 20000,
    vramUnknown: false,
    measured: false,
  };
  const gpu = (name: string, vendor: string | null, maxBufferMib: number | null) => ({
    name,
    vendor,
    architecture: null,
    unified: false,
    noGpu: false,
    maxBufferMib,
    detectedAt: 0,
  });
  it("uses WebGPU's buffer limit on AMD and Intel", () => {
    expect(withTensorLimit(vram, gpu("AMD Radeon RX 6600 XT", "amd", 2048)).maxTensorMib).toBe(2048);
    expect(withTensorLimit(vram, gpu("Intel(R) Arc(TM) A770 Graphics", null, 4096)).maxTensorMib).toBe(4096);
  });
  it("skips NVIDIA, unknown limits and non-dedicated memory", () => {
    expect(withTensorLimit(vram, gpu("NVIDIA GeForce RTX 4090", null, 2048)).maxTensorMib).toBeUndefined();
    expect(withTensorLimit(vram, gpu("AMD Radeon RX 6600 XT", "amd", null)).maxTensorMib).toBeUndefined();
    expect(
      withTensorLimit({ ...vram, kind: "unified" }, gpu("AMD Radeon Graphics", "amd", 2048)).maxTensorMib
    ).toBeUndefined();
  });
  it("does not guess pooled sparse attention's path from the card", () => {
    expect(withTensorLimit(vram, gpu("NVIDIA GeForce RTX 3080", null, null)).pooledAttention).toBeUndefined();
    expect(withTensorLimit(vram, gpu("NVIDIA GeForce MX150", null, null)).pooledAttention).toBeUndefined();
  });
});

describe("memoryPicture: pooled sparse attention from the worker", () => {
  const ram = { totalMib: 32768, availableMib: 20000 };
  const card: GpuInfo = {
    name: "NVIDIA GeForce RTX 3080",
    vendor: "nvidia",
    architecture: "ampere",
    unified: false,
    noGpu: false,
    vramMib: 10240,
    detectedAt: 0,
  };
  const helper = (kvRows: HelperGpu["kvRows"]) =>
    ({
      name: "NVIDIA GeForce RTX 3080",
      vendor: "NVIDIA",
      integrated: false,
      dedicatedTotalMib: 10240,
      dedicatedUsedMib: 500,
      sharedTotalMib: null,
      sharedUsedMib: null,
      kvRows,
    }) as HelperGpu;
  it("follows llama.cpp's answer through the helper", () => {
    expect(
      memoryPicture(card, ram, DEFAULT_SETTINGS, helper({ build: "b13171", backend: "cuda", kvRows: true }))
        .pooledAttention
    ).toBe("kv_rows");
    expect(
      memoryPicture(card, ram, DEFAULT_SETTINGS, helper({ build: "b13171", backend: "cuda", kvRows: false }))
        .pooledAttention
    ).toBe("cuda_mask");
    expect(
      memoryPicture(card, ram, DEFAULT_SETTINGS, helper({ build: "b13171", backend: "vulkan", kvRows: false }))
        .pooledAttention
    ).toBeUndefined();
  });
  it("keeps the default without the worker's answer", () => {
    expect(memoryPicture(card, ram, DEFAULT_SETTINGS, helper(null)).pooledAttention).toBeUndefined();
    expect(memoryPicture(card, ram, DEFAULT_SETTINGS).pooledAttention).toBeUndefined();
  });
});

describe("memoryPicture: Metal flash-attention copy", () => {
  const ram = { totalMib: 32768, availableMib: 20000 };
  const apple: GpuInfo = {
    name: "Apple M1 Pro",
    vendor: "apple",
    architecture: "metal-3",
    unified: true,
    noGpu: false,
    vramMib: null,
    detectedAt: 0,
  };
  const amd: GpuInfo = {
    name: "AMD Radeon RX 6600 XT",
    vendor: "amd",
    architecture: "rdna-2",
    unified: false,
    noGpu: false,
    vramMib: 8146,
    detectedAt: 0,
  };
  it("is set on Apple and nowhere else", () => {
    expect(memoryPicture(apple, ram, DEFAULT_SETTINGS).faKvF16).toBe(true);
    expect(memoryPicture(amd, ram, DEFAULT_SETTINGS).faKvF16).toBeUndefined();
  });
});
