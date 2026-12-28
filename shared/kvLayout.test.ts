import { describe, expect, it } from "vitest";
import { buildKvLayout } from "./gguf.js";
import { estimateKvLayoutMib, estimateRuntimeExtrasMib, isKvLayout, placeWeightPools } from "./vramEstimate.js";

// Expected MiB figures are llama.cpp b11226's own `llama_kv_cache: size =`
// lines for the real files these headers come from (llama-fit-params -c 0 -v).
const base = {
  nextnLayers: 0,
  keyLength: null,
  valueLength: null,
  keyLengthSwa: null,
  valueLengthSwa: null,
  nEmbd: null,
  nHead: null,
  slidingWindow: null,
  swaPatternScalar: null,
  swaPatternArray: null,
  sharedKvLayers: 0,
  fullAttentionInterval: null,
};
const f16 = { cacheTypeK: "f16", cacheTypeV: "f16" };

describe("buildKvLayout", () => {
  // The three below: llama.cpp b12977 `llama_kv_cache: size =` lines at 64k
  // (llama-fit-params on sparse placeholders of the real Hugging Face files).
  it("gpt-oss without a pattern key: every second layer is full (load_swa_pattern(ml, 2))", () => {
    const layout = buildKvLayout({
      ...base,
      architecture: "gpt-oss",
      nLayer: 24,
      headCountKv: [8],
      keyLength: [64],
      valueLength: [64],
      slidingWindow: 128,
    })!;
    expect(layout.kinds).toBe("sf".repeat(12));
    expect(estimateKvLayoutMib(layout, { tokens: 65536, ...f16 })).toBeCloseTo(1536 + 18, -1);
  });

  it("a sparse-attention indexer adds one key per full layer, doubled when pooled (Qwen4-35B-A3B)", () => {
    const recurrent = Array.from({ length: 41 }, (_, i) => (i % 4 === 3 || i === 40 ? 0 : 1));
    const ratios = Array.from({ length: 41 }, (_, i) => (i % 4 === 3 || i === 40 ? 4 : 0));
    const h = {
      ...base,
      architecture: "qwen4exp",
      nLayer: 41,
      nextnLayers: 1,
      headCountKv: [2],
      keyLength: [256],
      valueLength: [256],
      recurrentLayers: recurrent,
    };
    const plain = buildKvLayout(h)!;
    const idx = buildKvLayout({ ...h, indexerKeyLength: 128, compressRatios: ratios })!;
    expect(estimateKvLayoutMib(plain, { tokens: 65536, ...f16 })).toBe(1280);
    // + "creating indexer KV cache": 10 layers x (128 raw + 128 pooled) x f16
    expect(estimateKvLayoutMib(idx, { tokens: 65536, ...f16 })).toBe(1280 + 320);
    expect(idx.indexer_pool).toBe(4);
    expect(plain.indexer_pool).toBeUndefined();
  });

  it("DeepSeek-V4.1's compressed cache: window keys everywhere, kv source layers keep 1/ratio rows of key + indexer key", () => {
    const ratios = [0, 0, ...Array(18).fill(2), ...Array(20).fill(1), 0, 0, 0];
    const layout = buildKvLayout({
      ...base,
      architecture: "deepseek41",
      nLayer: 43,
      nextnLayers: 3,
      headCountKv: [1],
      keyLength: [512],
      slidingWindow: 128,
      indexerKeyLength: 128,
      compressRatios: ratios,
      kvSourceLayers: [2, 8, 14, 20],
    })!;
    // llama.cpp at 256k: 30 (window) + 480 (CSA, 3 layers / 2) + 320 (HCA, 1 layer) = 830 MiB
    expect(estimateKvLayoutMib(layout, { tokens: 262144, ...f16 })).toBeCloseTo(830, -1);
  });

  it("looped blocks get a cache slot per pass (inkling2_loop: blocks 6-17 run 3 times)", () => {
    const pattern = Array.from({ length: 24 }, (_, i) => (i % 6 === 5 ? 0 : 1));
    const layout = buildKvLayout({
      ...base,
      architecture: "inkling2_loop",
      nLayer: 24,
      headCountKv: [8],
      keyLength: [128],
      valueLength: [128],
      slidingWindow: 1024,
      swaPatternArray: pattern,
      loopStart: 6,
      loopEnd: 18,
      loopCount: 3,
    })!;
    // full layers 5, 11, 17, 23 -- 11 and 17 three times: 8 slots of 8 x 128 x 2 x f16
    expect(layout.full_k + layout.full_v).toBe(8 * 8 * 128 * 2);
  });

  it("counts only every 4th layer of a Qwen3.5 hybrid (interval defaulted)", () => {
    const layout = buildKvLayout({
      ...base,
      architecture: "qwen35",
      nLayer: 32,
      headCountKv: [4],
      keyLength: [256],
      valueLength: [256],
    })!;
    expect(layout).toEqual({
      full_k: 8 * 4 * 256,
      full_v: 8 * 4 * 256,
      swa_k: 0,
      swa_v: 0,
      window: 0,
      kinds: "rrrf".repeat(8),
      full_max: 2 * 4 * 256,
    });
    expect(estimateKvLayoutMib(layout, { tokens: 262144, ...f16 })).toBe(8192);
  });

  it("honours an explicit full_attention_interval", () => {
    const layout = buildKvLayout({
      ...base,
      architecture: "x",
      nLayer: 40,
      headCountKv: [2],
      keyLength: [256],
      valueLength: [256],
      fullAttentionInterval: 4,
    })!;
    expect(estimateKvLayoutMib(layout, { tokens: 262144, ...f16 })).toBe(5120);
  });

  it("skips zero-head (recurrent) layers in a per-layer array", () => {
    const layout = buildKvLayout({
      ...base,
      architecture: "lfm2",
      nLayer: 4,
      headCountKv: [0, 8, 0, 8],
      keyLength: [64],
      valueLength: [64],
    })!;
    expect(layout.full_k).toBe(2 * 8 * 64);
  });

  it("splits Gemma-4 style per-layer SWA flags, swa head dims and shared KV layers", () => {
    // 6 layers, last 2 share KV; flags: swa,swa,global,swa,swa,global
    const layout = buildKvLayout({
      ...base,
      architecture: "gemma4",
      nLayer: 6,
      headCountKv: [8, 8, 2, 8, 8, 2],
      keyLength: [512],
      valueLength: [512],
      keyLengthSwa: 256,
      valueLengthSwa: 256,
      slidingWindow: 1024,
      swaPatternArray: [1, 1, 0, 1, 1, 0],
      sharedKvLayers: 2,
    })!;
    expect(layout).toEqual({
      full_k: 2 * 512,
      full_v: 2 * 512,
      swa_k: 3 * 8 * 256,
      swa_v: 3 * 8 * 256,
      window: 1024,
      kinds: "ssfsnn",
      full_max: 2 * 2 * 512,
    });
    // SWA cache = window + 512 ubatch cells, padded to 256.
    const mib = estimateKvLayoutMib(layout, { tokens: 262144, ...f16 })!;
    expect(mib).toBeCloseTo((2048 * 2 * 262144 + 12288 * 2 * 1536) / 1048576, 6);
  });

  it("uses the scalar SWA period like llama.cpp set_swa_pattern", () => {
    const layout = buildKvLayout({
      ...base,
      architecture: "gemma3",
      nLayer: 12,
      headCountKv: [4],
      keyLength: [128],
      valueLength: [128],
      slidingWindow: 512,
      swaPatternScalar: 6,
    })!;
    expect(layout.full_k).toBe(2 * 4 * 128); // layers 5 and 11
    expect(layout.swa_k).toBe(10 * 4 * 128);
  });

  // Gemma 2 GGUFs carry no sliding_window_pattern key; llama.cpp's loader hard-codes
  // set_swa_pattern(2). Gemma-2-2B (26 layers, 4 KV heads x 256) at ctx 32768:
  // llama-fit-params reports 13 full layers (K+V 4096 B per token and layer =
  // 1664 MiB) plus 13 window layers of 4608 cells (234 MiB) = 1898 MiB.
  it("alternates local and global layers for gemma2 when the file has no pattern key", () => {
    const layout = buildKvLayout({
      ...base,
      architecture: "gemma2",
      nLayer: 26,
      headCountKv: [4],
      keyLength: [256],
      valueLength: [256],
      slidingWindow: 4096,
    })!;
    expect(layout.kinds).toBe("sf".repeat(13));
    expect(layout.full_k).toBe(13 * 4 * 256);
    expect(layout.swa_k).toBe(13 * 4 * 256);
    expect(estimateKvLayoutMib(layout, { tokens: 32768, ...f16 })).toBeCloseTo(1898, 6);
    expect(estimateKvLayoutMib(layout, { tokens: 8192, ...f16 })).toBeCloseTo(650, 6);
  });

  it("lets a declared pattern override the per-architecture default", () => {
    const layout = buildKvLayout({
      ...base,
      architecture: "gemma2",
      nLayer: 12,
      headCountKv: [4],
      keyLength: [128],
      valueLength: [128],
      slidingWindow: 512,
      swaPatternScalar: 6,
    })!;
    expect(layout.full_k).toBe(2 * 4 * 128);
  });

  it("keeps the period-6 fallback for architectures without a known default", () => {
    const layout = buildKvLayout({
      ...base,
      architecture: "someunknownarch",
      nLayer: 12,
      headCountKv: [4],
      keyLength: [128],
      valueLength: [128],
      slidingWindow: 512,
    })!;
    expect(layout.kinds).toBe("sssssf".repeat(2));
  });

  // Phi-3-mini-4k declares sliding_window 2047 but llama.cpp disables Phi SWA:
  // 32 layers x 8192 cells x 2 x 3072 x 2 B = 3072 MiB at ctx 8192 (fit-params).
  it("caches every phi3 layer in full despite a declared sliding window", () => {
    const layout = buildKvLayout({
      ...base,
      architecture: "phi3",
      nLayer: 32,
      headCountKv: [32],
      keyLength: [96],
      valueLength: [96],
      slidingWindow: 2047,
    })!;
    expect(layout.kinds).toBe("f".repeat(32));
    expect(layout.swa_k).toBe(0);
    expect(layout.window).toBe(0);
    expect(estimateKvLayoutMib(layout, { tokens: 8192, ...f16 })).toBeCloseTo(3072, 6);
  });

  it("never sizes the SWA cache above the context", () => {
    const layout = { full_k: 0, full_v: 0, swa_k: 100, swa_v: 100, window: 4096 };
    expect(estimateKvLayoutMib(layout, { tokens: 1000, ...f16 })).toBeCloseTo((400 * 1000) / 1048576, 9);
  });

  it("MLA caches the latent as K only, no V (GigaChat3.1-10B, deepseek2: 1 872 MiB at 64k)", () => {
    const h = {
      ...base,
      architecture: "deepseek2",
      nLayer: 26,
      headCountKv: [1],
      keyLength: [576],
      valueLength: [512],
    };
    expect(estimateKvLayoutMib(buildKvLayout({ ...h, mla: true })!, { tokens: 65536, ...f16 })).toBe(1872);
    // a header without key_length_mla / value_length_mla keeps V
    expect(estimateKvLayoutMib(buildKvLayout(h)!, { tokens: 65536, ...f16 })).toBe(3536);
  });

  it("indexer keys only on indexer.types layers, k-pool rows of 2 (DSA) or 3 (hybrid) keys", () => {
    const mla = { ...base, mla: true, keyLength: [576], valueLength: [512], indexerKeyLength: 128 };
    // Hy4-flash style: 4 MLA layers, indexer on 2, value + gate per row
    const hy = buildKvLayout({
      ...mla,
      architecture: "hy_v4_flash",
      nLayer: 4,
      headCountKv: [1],
      indexerTypes: [1, 0, 1, 0],
      indexerKpool: 4,
    })!;
    expect(estimateKvLayoutMib(hy, { tokens: 65536, ...f16 })).toBe(((4 * 576 + 2 * 256) * 2 * 65536) / 1048576);
    // GLM-5.3-Flash style: recurrent hybrid, llama_memory_hybrid_idx rows of 3
    const g = buildKvLayout({
      ...mla,
      architecture: "glm5-next",
      nLayer: 8,
      keyLength: [512],
      headCountKv: [0, 0, 0, 1, 0, 0, 0, 1],
      indexerKpool: 4,
    })!;
    expect(g.full_k).toBe(2 * (512 + 384));
    expect(g.full_v).toBe(0);
  });

  it("GLM-DSA without indexer.types: every layer before 5.2, 1-1-then-every-4th from 5.2 on", () => {
    const h = {
      ...base,
      architecture: "glm-dsa",
      nLayer: 10,
      headCountKv: [1],
      keyLength: [576],
      valueLength: [512],
      mla: true,
      indexerKeyLength: 128,
    };
    expect(buildKvLayout({ ...h, trainedCtx: 202752 })!.full_k).toBe(10 * 576 + 10 * 128);
    // layers 0, 1, 2, 6
    expect(buildKvLayout({ ...h, trainedCtx: 1048576 })!.full_k).toBe(10 * 576 + 4 * 128);
  });

  it("returns null without head counts", () => {
    expect(buildKvLayout({ ...base, architecture: "llama", nLayer: 4, headCountKv: null })).toBeNull();
  });
});

describe("isKvLayout", () => {
  it("accepts the shape and rejects junk", () => {
    expect(isKvLayout({ full_k: 1, full_v: 1, swa_k: 0, swa_v: 0, window: 0 })).toBe(true);
    expect(isKvLayout({ full_k: "1", full_v: 1, swa_k: 0, swa_v: 0, window: 0 })).toBe(false);
    expect(isKvLayout({ full_k: -1, full_v: 1, swa_k: 0, swa_v: 0, window: 0 })).toBe(false);
    expect(isKvLayout(null)).toBe(false);
  });
});

describe("recurrent state + compute extras", () => {
  it("matches llama.cpp's recurrent size for Qwen3.5-4B (50.25 MiB)", () => {
    const layout = buildKvLayout({
      ...base,
      architecture: "qwen35",
      nLayer: 32,
      headCountKv: [4],
      keyLength: [256],
      valueLength: [256],
      ssmConvKernel: 4,
      ssmInnerSize: 4096,
      ssmStateSize: 128,
      ssmGroupCount: 16,
      vocab: 248320,
    })!;
    expect(layout.state_bytes! / 1048576).toBeCloseTo(50.25, 6);
    // logits 248320 x 512 x f32 = 485 MiB, + 64 scratch + 50.25 state
    expect(estimateRuntimeExtrasMib(layout)).toBeCloseTo(485 + 64 + 50.25, 6);
  });
});

describe("placeWeightPools", () => {
  const MiB = 1048576;
  const blocks = { dense: [100 * MiB, 100 * MiB], moe: [0, 0], output: 1 * MiB, other: 2 * MiB };
  it("keeps the token embedding in RAM for an untied model, even at full offload", () => {
    const b = { ...blocks, embed: 50 * MiB, output: 50 * MiB };
    const { gpuBytes, cpuBytes } = placeWeightPools(b, 2, 3);
    expect(gpuBytes).toBe(200 * MiB + 50 * MiB); // blocks + separate output.weight
    expect(cpuBytes).toBe(50 * MiB + 2 * MiB); // embedding + misc
  });
  it("puts a copy of a tied embedding on both sides once the output layer is offloaded", () => {
    const b = { ...blocks, embed: 50 * MiB };
    const full = placeWeightPools(b, 2, 3);
    expect(full.gpuBytes).toBe(200 * MiB + 1 * MiB + 50 * MiB);
    expect(full.cpuBytes).toBe(50 * MiB + 2 * MiB);
    // ngl == nLayer: output layer still on the CPU, so no GPU copy.
    expect(placeWeightPools(b, 2, 2).gpuBytes).toBe(200 * MiB);
  });
  it("counts a lookup table for one micro-batch's pages, or whole when asked", () => {
    const b = {
      ...blocks,
      embed: 50 * MiB,
      output: 50 * MiB,
      row_tables: 8000 * MiB,
      row_tables_token_rows: 16,
      row_tables_row_bytes: 0,
    };
    expect(placeWeightPools(b, 2, 3).cpuBytes).toBe(52 * MiB + 32 * MiB);
    expect(placeWeightPools(b, 2, 3, 0, true).cpuBytes).toBe(52 * MiB + 8000 * MiB);
  });
});

describe("buildKvLayout -- llama.cpp's own per-layer and no-cache keys", () => {
  const qwen = {
    ...base,
    architecture: "qwen35",
    nLayer: 8,
    headCountKv: [2],
    keyLength: [256],
    valueLength: [256],
    fullAttentionInterval: 4,
  };

  it("explicit recurrent_layers flags override full_attention_interval", () => {
    // Qwen3.5-2B "Longbook2": interval 4 in the header, every layer flagged recurrent.
    const layout = buildKvLayout({ ...qwen, recurrentLayers: new Array(8).fill(1) })!;
    expect(layout.kinds).toBe("rrrrrrrr");
    expect(layout.full_k).toBe(0);
    const mixed = buildKvLayout({ ...qwen, recurrentLayers: [1, 1, 0, 1, 1, 1, 1, 0] })!;
    expect(mixed.kinds).toBe("rrfrrrrf");
  });

  it("flags a model that keeps no cache", () => {
    expect(buildKvLayout({ ...qwen, noCache: true })!.no_cache).toBe(true);
    expect(buildKvLayout(qwen)!.no_cache).toBeUndefined();
  });

  it("flags a cacheless model that still scores over the vocabulary", () => {
    expect(buildKvLayout({ ...qwen, noCache: true, noCacheLogits: true })!.no_cache_logits).toBe(true);
    expect(buildKvLayout({ ...qwen, noCacheLogits: true })!.no_cache_logits).toBeUndefined();
  });
});

describe("buildKvLayout: a head narrower than the vocabulary", () => {
  it("doubles the logits rows when vocab_size_out pads back to the vocabulary (Apertus)", () => {
    const h = {
      ...base,
      architecture: "apertus",
      nLayer: 32,
      headCountKv: [8],
      keyLength: [128],
      valueLength: [128],
      vocab: 266752,
    };
    expect(buildKvLayout(h)!.vocab).toBe(266752);
    expect(buildKvLayout({ ...h, vocabOut: 131072 })!.vocab).toBe(2 * 266752);
    // a head as wide as the vocabulary is no padding
    expect(buildKvLayout({ ...h, vocabOut: 266752 })!.vocab).toBe(266752);
  });
});

describe("buildKvLayout: facts from llama.cpp b13171", () => {
  it("a layer that reads another layer's cache owns none (Mistral Large 4, attention.kv_source_map)", () => {
    const h = {
      ...base,
      architecture: "mistral-large4",
      nLayer: 4,
      headCountKv: [8],
      keyLength: [128],
      valueLength: [128],
    };
    const own = buildKvLayout(h)!;
    const shared = buildKvLayout({ ...h, kvSourceMap: [0, 1, 2, 1] })!;
    expect(shared.kinds).toBe("fffn");
    expect(shared.full_k).toBe((own.full_k * 3) / 4);
  });

  it("qwen3tts pads its small head to the vocabulary: two vocabulary-sized tensors", () => {
    const h = {
      ...base,
      architecture: "qwen3tts",
      nLayer: 2,
      headCountKv: [2],
      keyLength: [128],
      valueLength: [128],
      vocab: 155008,
    };
    expect(buildKvLayout(h)!.vocab).toBe(310016);
  });

  it("MiniMax Sparse Attention caches a K and a V for its indexer head (b13171)", () => {
    const h = {
      ...base,
      architecture: "minimax-m3",
      nLayer: 60,
      headCountKv: [8],
      keyLength: [128],
      valueLength: [128],
      indexerKeyLength: 128,
    };
    const layout = buildKvLayout(h)!;
    expect(layout.full_k).toBe(60 * (8 * 128 + 2 * 128));
  });
});
