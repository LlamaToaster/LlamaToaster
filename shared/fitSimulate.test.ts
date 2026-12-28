import { describe, expect, it } from "vitest";
import { blockCaches, simulateFit, simulateFitAt } from "./fitSimulate.js";
import type { KvLayout, TensorLayerBreakdown } from "./vramEstimate.js";

const MiB = 1048576;

// 8 blocks of 200 MiB, a 400 MiB untied output, a 300 MiB embedding; every
// 4th block full attention (kv 4 KiB/token), the rest recurrent.
const dense: TensorLayerBreakdown = {
  dense: new Array(8).fill(200 * MiB),
  moe: new Array(8).fill(0),
  embed: 300 * MiB,
  output: 400 * MiB,
  other: 0,
  max_dense: 50 * MiB,
  max_embed: 300 * MiB,
  max_output: 400 * MiB,
};
const layout: KvLayout = {
  full_k: 2 * 1024,
  full_v: 2 * 1024,
  swa_k: 0,
  swa_v: 0,
  window: 0,
  state_bytes: 8 * MiB,
  vocab: 100_000,
  kinds: "rrrfrrrf",
  full_max: 2048,
};
const base = { breakdown: dense, layout, nLayer: 8 };

describe("blockCaches", () => {
  it("puts full-context KV on the full-attention blocks only", () => {
    const c = blockCaches(layout, 8, 4096);
    expect(c.full).toEqual([false, false, false, true, false, false, false, true]);
    expect(c.bytes[3]).toBe(1024 * 2 * 2 * 4096);
    expect(c.bytes[0]).toBe((8 * MiB) / 6);
  });

  it("spreads evenly on a row read before kinds existed", () => {
    const { kinds: _k, ...old } = layout;
    const c = blockCaches(old, 8, 4096);
    expect(new Set(c.bytes).size).toBe(1);
  });
});

describe("simulateFitAt -- llama.cpp's placement", () => {
  it("-ngl 1 is the output layer alone", () => {
    const p = simulateFitAt({ ...base, ctx: 4096 }, { output: true, blocks: 0, movedBlocks: 0 })!;
    expect(p.layers_gpu).toBe(1);
    // output weight + logits (100k x 512 x 4 B + 12) + the 4 MiB KQ mask
    // beside them.
    expect(p.dev_used_mib).toBe(Math.round(400 + 195.3125 + 12 + 4));
  });

  it("a full-attention block on the CPU grows the compute buffer with context", () => {
    const all = simulateFitAt({ ...base, ctx: 262144 }, { output: true, blocks: 8, movedBlocks: 0 })!;
    const part = simulateFitAt({ ...base, ctx: 262144 }, { output: true, blocks: 4, movedBlocks: 0 })!;
    expect(part.compute_mib).toBeGreaterThan(all.compute_mib);
    // (4 KiB KV + 1 KiB mask) x 256k + scratch
    expect(part.compute_mib).toBe(1280 + 64);
  });

  it("-ngl 0 copies the output weight into the compute buffer", () => {
    const p = simulateFitAt({ ...base, ctx: 4096 }, { output: false, blocks: 0, movedBlocks: 0 })!;
    expect(p.compute_mib).toBe(Math.round(195.3125 + 12 + 400 + 4));
    expect(p.verdict).toBe("cpu_only");
  });
});

describe("simulateFitAt -- pooled sparse attention paths", () => {
  // QSA (qwen4exp): kpool 4, vocab 248320 (logits 485 + 12 MiB).
  const qsa: KvLayout = { ...layout, kinds: "ffffffff", vocab: 248320, indexer_pool: 4 };
  const at = (ctx: number, pooledAttention?: "kv_rows" | "cuda_mask", blocks = 8) =>
    simulateFitAt(
      { breakdown: dense, layout: qsa, nLayer: 8, ctx, pooledAttention },
      { output: true, blocks, movedBlocks: 0 }
    )!;

  it("mask path (Vulkan / ROCm): 20 bytes per (block, token)", () => {
    expect(at(262144).compute_mib).toBe(640);
    expect(at(1048576).compute_mib).toBe(2560);
  });

  it("K/V row lists (CUDA, Turing+): the row-list stage, the KQ mask beside the logits kept", () => {
    // llama-fit-params b13171, VX-Qwen4-35B-A3B-KO-Q8_0 on RTX 3090 / 3080:
    // 575 / 643 / 990 MiB at 256k / 512k / 1M.
    // 256k, 512k: logits 497 + mask 64 / 128; 1M: (ctx / 4) x (512 x 6 + 512) B + 94.
    expect(at(262144, "kv_rows").compute_mib).toBe(561);
    expect(at(524288, "kv_rows").compute_mib).toBe(625);
    expect(at(1048576, "kv_rows").compute_mib).toBe(990);
  });

  it("CUDA mask path (Pascal): 16 bytes per (block, token)", () => {
    // MX150 b13171, Qwen4-9b-Preview: 580 / 1032 / 2013 MiB at 256k / 512k / 1M.
    expect(at(524288, "cuda_mask").compute_mib).toBe(1024);
    expect(at(1048576, "cuda_mask").compute_mib).toBe(2048);
  });

  it("CUDA mask path copies no CPU layer's cache; the other paths do", () => {
    expect(at(262144, "cuda_mask", 4).compute_mib).toBe(at(262144, "cuda_mask").compute_mib);
    expect(at(262144, "kv_rows", 4).compute_mib).toBeGreaterThan(at(262144, "kv_rows").compute_mib);
    expect(at(262144, undefined, 4).compute_mib).toBeGreaterThan(at(262144).compute_mib);
  });

  it("changes nothing without an indexer pool", () => {
    const plain = { breakdown: dense, layout, nLayer: 8, ctx: 262144 };
    const place = { output: true, blocks: 4, movedBlocks: 0 };
    for (const pa of ["kv_rows", "cuda_mask"] as const) {
      expect(simulateFitAt({ ...plain, pooledAttention: pa }, place)!.compute_mib).toBe(
        simulateFitAt(plain, place)!.compute_mib
      );
    }
  });
});

describe("simulateFit -- the search", () => {
  it("full offload when everything fits", () => {
    expect(simulateFit({ ...base, ctx: 4096, freeMib: 8000, marginMib: 1024 })!.verdict).toBe("full");
  });

  it("drops blocks from the front, output kept", () => {
    const p = simulateFit({ ...base, ctx: 4096, freeMib: 2048, marginMib: 512 })!;
    expect(p.verdict).toBe("partial");
    expect(p.dev_used_mib).toBeLessThanOrEqual(2048 - 512);
    const one = simulateFit({ ...base, ctx: 4096, freeMib: 2048 + 200, marginMib: 512 })!;
    expect(one.layers_gpu).toBe(p.layers_gpu + 1);
  });

  it("MoE moves experts from the back before dropping any layer", () => {
    const moe: TensorLayerBreakdown = {
      ...dense,
      dense: new Array(8).fill(50 * MiB),
      moe: new Array(8).fill(400 * MiB),
      max_moe: 130 * MiB,
    };
    const p = simulateFit({ breakdown: moe, layout, nLayer: 8, ctx: 4096, freeMib: 3000, marginMib: 512 })!;
    expect(p.layers_gpu).toBe(9);
    expect(p.overflow_layers).toBeGreaterThan(0);
    expect(p.dev_used_mib).toBeLessThanOrEqual(3000 - 512);
  });
});

describe("simulateFit -- MoE boundary layer, as --fit splits it", () => {
  // 8 blocks: 50 MiB attention + router/shared, 400 MiB routed experts.
  // Per block the ffn groups: gate 140 (130 experts + 10 router/shared),
  // up 130, down 135 (130 + 5 shared) -- 405, the 5 left being the shared up
  // and router counted in dense.
  const moe: TensorLayerBreakdown = {
    ...dense,
    dense: new Array(8).fill(50 * MiB),
    moe: new Array(8).fill(400 * MiB),
    max_moe: 135 * MiB,
    ffn_gate: new Array(8).fill(140 * MiB),
    ffn_up: new Array(8).fill(130 * MiB),
    ffn_down: new Array(8).fill(135 * MiB),
  };
  const run = (freeMib: number, b = moe) =>
    simulateFit({ breakdown: b, layout, nLayer: 8, ctx: 4096, freeMib, marginMib: 0 })!;
  const at = (p: Parameters<typeof simulateFitAt>[1], b = moe) =>
    simulateFitAt({ breakdown: b, layout, nLayer: 8, ctx: 4096 }, p)!;

  it("keeps the boundary block's up and gate tensors when both fit (GATE)", () => {
    const moved3 = at({ output: true, blocks: 8, movedBlocks: 3 });
    const gate = at({ output: true, blocks: 8, movedBlocks: 3, boundary: "gate" });
    // GATE puts back the 400 MiB of experts and moves only ffn_down (135).
    expect(gate.dev_used_mib - moved3.dev_used_mib).toBe(400 - 135);
    const p = run(gate.dev_used_mib + 1);
    expect(p.overflow_layers).toBe(3);
    expect(p.dev_used_mib).toBe(gate.dev_used_mib);
  });

  it("falls back to ATTN, below plain expert offload, when UP does not fit", () => {
    const moved3 = at({ output: true, blocks: 8, movedBlocks: 3 });
    const up = at({ output: true, blocks: 8, movedBlocks: 3, boundary: "up" });
    const attn = at({ output: true, blocks: 8, movedBlocks: 3, boundary: "attn" });
    expect(up.dev_used_mib - moved3.dev_used_mib).toBe(400 - 140 - 135);
    // ATTN also moves the router and shared parts: 405 - 400 below moved3.
    expect(moved3.dev_used_mib - attn.dev_used_mib).toBe(5);
    const p = run(moved3.dev_used_mib + 50);
    expect(p.dev_used_mib).toBe(attn.dev_used_mib);
    expect(p.overflow_layers).toBe(3);
  });

  it("never moves a byte-exact part of a block (no movedBytes)", () => {
    const moved3 = at({ output: true, blocks: 8, movedBlocks: 3 });
    const moved2 = at({ output: true, blocks: 8, movedBlocks: 2 });
    // Room for 200 of the next block's 400 MiB experts: fit can't use it
    // byte-exactly; GATE needs 265, UP 125 fits.
    const p = run(moved3.dev_used_mib + 200);
    expect(p.dev_used_mib).toBe(moved3.dev_used_mib + 125);
    expect(p.dev_used_mib).toBeLessThan(moved2.dev_used_mib);
  });

  it("rows without the ffn group sums keep whole blocks only", () => {
    const { ffn_gate: _g, ffn_up: _u, ffn_down: _d, ...old } = moe;
    const moved3 = at({ output: true, blocks: 8, movedBlocks: 3 }, old);
    const p = run(moved3.dev_used_mib + 300, old);
    expect(p.dev_used_mib).toBe(moved3.dev_used_mib);
  });
});

describe("Vulkan keeps weights stored with a weight scale in RAM", () => {
  // 8 blocks: 50 MiB attention, 400 MiB experts; blocks 0-5's experts are
  // NVFP4 (scaled), blocks 6-7's are not -- Inkling-2-Mini's shape.
  const moe: TensorLayerBreakdown = {
    ...dense,
    dense: new Array(8).fill(50 * MiB),
    moe: new Array(8).fill(400 * MiB),
    max_moe: 135 * MiB,
    ffn_gate: new Array(8).fill(140 * MiB),
    ffn_up: new Array(8).fill(130 * MiB),
    ffn_down: new Array(8).fill(135 * MiB),
    scaled_dense: new Array(8).fill(0),
    scaled_moe: [400, 400, 400, 400, 400, 400, 0, 0].map((x) => x * MiB),
    scaled_output: 0,
  };
  const at = (p: Parameters<typeof simulateFitAt>[1], backend?: string) =>
    simulateFitAt({ breakdown: moe, layout, nLayer: 8, ctx: 4096, noScaledOnGpu: backend === "vulkan" }, p)!;
  const all = { output: true, blocks: 8, movedBlocks: 0 };

  it("on Vulkan the scaled experts leave the card and go to RAM", () => {
    const rocm = at(all, "rocm");
    const vk = at(all, "vulkan");
    expect(rocm.dev_used_mib - vk.dev_used_mib).toBe(2400);
    expect(vk.host_used_mib - rocm.host_used_mib).toBe(2400);
    expect(vk.kept_in_ram_mib).toBe(2400);
    expect(rocm).not.toHaveProperty("kept_in_ram_mib");
    // No backend given: as before.
    expect(at(all).dev_used_mib).toBe(rocm.dev_used_mib);
  });

  it("experts already moved off the GPU are not counted twice", () => {
    // Blocks 2-7's experts moved: only blocks 0-1's scaled experts were meant for the card.
    const vk = at({ output: true, blocks: 8, movedBlocks: 6 }, "vulkan");
    const rocm = at({ output: true, blocks: 8, movedBlocks: 6 }, "rocm");
    expect(vk.kept_in_ram_mib).toBe(800);
    expect(rocm.dev_used_mib - vk.dev_used_mib).toBe(800);
  });

  it("a boundary block keeps its scaled share in proportion", () => {
    // Boundary = block 2 (movedBlocks 6), "gate": only ffn_down (135 of 400) moves.
    const vk = at({ output: true, blocks: 8, movedBlocks: 6, boundary: "gate" }, "vulkan");
    expect(vk.kept_in_ram_mib).toBe(800 + 265);
  });

  it("the search fills the card with what it can really hold", () => {
    // Free enough for everything except the scaled experts: Vulkan fits it all.
    const vkAll = at(all, "vulkan");
    const p = simulateFit({
      breakdown: moe,
      layout,
      nLayer: 8,
      ctx: 4096,
      freeMib: vkAll.dev_used_mib + 1,
      marginMib: 0,
      noScaledOnGpu: true,
    })!;
    expect(p.verdict).toBe("full");
    expect(p.kept_in_ram_mib).toBe(2400);
    const r = simulateFit({
      breakdown: moe,
      layout,
      nLayer: 8,
      ctx: 4096,
      freeMib: vkAll.dev_used_mib + 1,
      marginMib: 0,
    })!;
    expect(r.overflow_layers).toBeGreaterThan(0);
  });
});

describe("models without a per-token cache", () => {
  it("embedding / encoder / classifier: no KV, flat small compute at any context", () => {
    const enc = { ...layout, no_cache: true };
    const short = simulateFitAt({ ...base, layout: enc, ctx: 4096 }, { output: true, blocks: 8, movedBlocks: 0 })!;
    const long = simulateFitAt({ ...base, layout: enc, ctx: 131072 }, { output: true, blocks: 8, movedBlocks: 0 })!;
    expect(short.kv_mib).toBe(0);
    expect(long.dev_used_mib).toBe(short.dev_used_mib);
    expect(long.compute_mib).toBe(64);
  });
  it("LFM3 decision model: no KV, but one ubatch of full-vocabulary logits", () => {
    const dec = { ...layout, no_cache: true, no_cache_logits: true, vocab: 128000 };
    const short = simulateFitAt({ ...base, layout: dec, ctx: 32000 }, { output: true, blocks: 8, movedBlocks: 0 })!;
    const long = simulateFitAt({ ...base, layout: dec, ctx: 128000 }, { output: true, blocks: 8, movedBlocks: 0 })!;
    expect(short.kv_mib).toBe(0);
    expect(long.dev_used_mib).toBe(short.dev_used_mib);
    expect(long.compute_mib).toBe(267);
  });
});

describe("expert copies with whole blocks on the CPU", () => {
  // 4 MoE blocks, 2 GiB expert tensors (GLM-5.3-class).
  const moeRow: TensorLayerBreakdown = {
    dense: new Array(8).fill(50 * MiB),
    moe: new Array(8).fill(6 * 1024 * MiB),
    embed: 300 * MiB,
    output: 400 * MiB,
    other: 0,
    max_moe: 2048 * MiB,
    max_output: 400 * MiB,
    max_embed: 300 * MiB,
  };
  it("reserves one expert tensor when -ngl leaves MoE blocks on the CPU", () => {
    const p = simulateFitAt({ ...base, breakdown: moeRow, ctx: 4096 }, { output: true, blocks: 4, movedBlocks: 0 })!;
    expect(p.compute_mib).toBe(2048 + 120 + 4);
  });
  it("does not when every block is on the GPU", () => {
    const p = simulateFitAt({ ...base, breakdown: moeRow, ctx: 4096 }, { output: true, blocks: 8, movedBlocks: 0 })!;
    expect(p.compute_mib).toBeLessThan(400);
  });
});

describe("tensors llama.cpp does not place", () => {
  it("leaves the MTP blocks out unless MTP drafting is on", () => {
    const b: TensorLayerBreakdown = { ...dense, mtp: 460 * MiB };
    const all = { output: true, blocks: 8, movedBlocks: 0 };
    const off = simulateFitAt({ ...base, breakdown: b, ctx: 4096 }, all)!;
    const plainRow = simulateFitAt({ ...base, ctx: 4096 }, all)!;
    expect(off.dev_used_mib).toBe(plainRow.dev_used_mib);
    expect(off.host_used_mib).toBe(plainRow.host_used_mib);
    const on = simulateFitAt({ ...base, breakdown: b, ctx: 4096, mtp: true }, all)!;
    expect(on.dev_used_mib).toBe(plainRow.dev_used_mib + 460);
    // With MTP on, the MTP weights sit in the last block: -ngl 2 already carries them.
    const ngl2 = simulateFitAt(
      { ...base, breakdown: b, ctx: 4096, mtp: true },
      { output: true, blocks: 1, movedBlocks: 0 }
    )!;
    expect(ngl2.dev_used_mib).toBe(
      simulateFitAt({ ...base, ctx: 4096 }, { output: true, blocks: 1, movedBlocks: 0 })!.dev_used_mib + 460
    );
  });

  describe("row lookup tables", () => {
    const all = { output: true, blocks: 8, movedBlocks: 0 };
    // Qwen4: 16 rows a token, 72 bytes a row.
    const engram: TensorLayerBreakdown = {
      ...dense,
      row_tables: 10_000 * MiB,
      row_tables_lazy: true,
      row_tables_kind: "engram",
      row_tables_token_rows: 16,
      row_tables_row_bytes: 72,
    };
    const at = (b: TensorLayerBreakdown, ctx = 16384, extra: object = {}) =>
      simulateFitAt({ ...base, breakdown: b, ctx, ...extra }, all)!;
    const host = (b: TensorLayerBreakdown, extra: object = {}) =>
      at(b, 16384, extra).host_used_mib - at(dense).host_used_mib;

    it("counts the pages one micro-batch reads, and keeps the rest on the SSD", () => {
      const p = at(engram);
      expect(p.dev_used_mib).toBe(at(dense).dev_used_mib);
      // 16 x 512 rows, a 4 KiB page and 72 bytes each: 32 MiB counted in memory with random tokens.
      expect(p.row_tables_mib).toBe(33);
      expect(host(engram)).toBe(33);
      expect(p.row_tables_file_mib).toBe(10_000);
      expect(p.row_tables_on_ssd).toBe(true);
      // 24 KiB a token: 384 MiB at 16k (measured 323-369 MiB at 15.9k tokens); never more than the table.
      expect(p.row_tables_cache_mib).toBe(384);
      expect(at(engram, 1_048_576).row_tables_cache_mib).toBe(10_000);
    });

    it("grows with the rows a token reads (DeepSeek-V4.1: 48)", () => {
      expect(at({ ...engram, row_tables_token_rows: 48, row_tables_row_bytes: 144 }).row_tables_mib).toBe(99);
    });

    it("counts no more for a table under 4 GiB, or one of an architecture that is not lazy", () => {
      expect(at({ ...engram, row_tables: 2_746 * MiB }).row_tables_mib).toBe(33);
      const gemma3n: TensorLayerBreakdown = {
        ...dense,
        row_tables: 1_440 * MiB,
        row_tables_kind: "ple",
        row_tables_token_rows: 1,
        row_tables_row_bytes: 5760,
      };
      expect(at(gemma3n).row_tables_mib).toBe(5);
      expect(at(gemma3n).row_tables_on_ssd).toBe(true);
    });

    it("never counts more than the table itself", () => {
      expect(at({ ...engram, row_tables: 10 * MiB }).row_tables_mib).toBe(10);
    });

    it("takes the ceiling of 64 rows for rows stored before the header's number was kept, 1 for per-layer embeddings", () => {
      const old: TensorLayerBreakdown = {
        ...dense,
        row_tables: 10_000 * MiB,
        row_tables_lazy: true,
        row_tables_kind: "engram",
      };
      expect(at(old).row_tables_mib).toBe(128);
      expect(at({ ...old, row_tables_kind: "ple" }).row_tables_mib).toBe(2);
    });

    it("loads the table whole without a memory map, unless --lazy-mode on applies", () => {
      expect(host(engram, { noMmap: true })).toBe(10_000);
      expect(at(engram, 16384, { noMmap: true }).row_tables_on_ssd).toBeUndefined();
      expect(host(engram, { noMmap: true, lazyOn: true })).toBe(33);
      const eager: TensorLayerBreakdown = { ...engram, row_tables_lazy: undefined };
      expect(host(eager, { noMmap: true, lazyOn: true })).toBe(10_000);
    });

    it("counts the minimum of a table kept in another file, and says it is missing", () => {
      const p = at({
        ...dense,
        row_tables_external: true,
        row_tables_kind: "engram",
        row_tables_token_rows: 48,
        row_tables_lazy: true,
      });
      expect(p.row_tables_mib).toBe(96);
      expect(p.row_tables_external).toBe(true);
      expect(p.row_tables_file_mib).toBeUndefined();
    });
  });

  it("reports the MTP head's size and whether it is loaded", () => {
    const b: TensorLayerBreakdown = { ...dense, mtp: 460 * MiB };
    const all = { output: true, blocks: 8, movedBlocks: 0 };
    expect(simulateFitAt({ ...base, breakdown: b, ctx: 4096 }, all)).toMatchObject({ mtp_mib: 460, mtp_loaded: false });
    expect(simulateFitAt({ ...base, breakdown: b, ctx: 4096, mtp: true }, all)).toMatchObject({
      mtp_mib: 460,
      mtp_loaded: true,
    });
    expect("mtp_mib" in simulateFitAt({ ...base, ctx: 4096 }, all)!).toBe(false);
  });
});

describe("dense blocks on the CPU", () => {
  // Apertus-70B-like FFN: ffn_up 189 MiB + ffn_down 276 MiB, 43 008 wide.
  const apertus: TensorLayerBreakdown = { ...dense, ffn_pair_max: 465 * MiB, ffn_rows: 43008 };
  const small: KvLayout = { ...layout, vocab: 32_000 };
  const input = { breakdown: apertus, layout: small, nLayer: 8, ctx: 16384 };

  it("reserve two FFN weight copies and the f32 FFN activations", () => {
    const p = simulateFitAt(input, { output: true, blocks: 4, movedBlocks: 0 })!;
    // 16 MiB mask + 465 MiB of weights + 2 x 512 x 43 008 x 4 B (168 MiB);
    // llama-fit-params b12977 reserves 664 MiB on Apertus-70B at -ngl 8.
    expect(p.compute_mib).toBe(16 + 465 + 168);
  });

  it("do not when every block is on the GPU", () => {
    const p = simulateFitAt(input, { output: true, blocks: 8, movedBlocks: 0 })!;
    expect(p.compute_mib).toBeLessThan(200);
  });

  it("leave a MoE model to its expert-copy stage", () => {
    const moe: TensorLayerBreakdown = { ...apertus, moe: new Array(8).fill(100 * MiB), max_moe: 10 * MiB };
    const p = simulateFitAt({ ...input, breakdown: moe }, { output: true, blocks: 4, movedBlocks: 0 })!;
    expect(p.compute_mib).toBeLessThan(200);
  });
});

describe("sparse-attention and recurrent-only compute", () => {
  it("a lightning indexer grows compute by its bytes per (cell, token) plus a base", () => {
    const dsa = { ...layout, indexer_bpp: 6, indexer_base: 300 };
    const p = simulateFitAt({ ...base, layout: dsa, ctx: 1048576 }, { output: true, blocks: 8, movedBlocks: 0 })!;
    expect(p.compute_mib).toBe(6 * 512 + 300);
  });

  it("with a full-attention block on the CPU, the indexer stage and the copied cache add up", () => {
    const dsa = { ...layout, indexer_bpp: 6, indexer_base: 300 };
    const p = simulateFitAt({ ...base, layout: dsa, ctx: 262144 }, { output: true, blocks: 4, movedBlocks: 0 })!;
    // 6 x 256k x 512 B + 300, + (4 KiB KV + 1 KiB mask) x 256k
    expect(p.compute_mib).toBe(768 + 300 + 1280);
  });

  it("recurrent-only models have no KQ mask: compute flat in context", () => {
    const rnn = { ...layout, full_k: 0, full_v: 0, full_max: 0, kinds: "rrrrrrrr" };
    const short = simulateFitAt({ ...base, layout: rnn, ctx: 4096 }, { output: true, blocks: 8, movedBlocks: 0 })!;
    const long = simulateFitAt({ ...base, layout: rnn, ctx: 1048576 }, { output: true, blocks: 8, movedBlocks: 0 })!;
    expect(long.compute_mib).toBe(short.compute_mib);
  });
});

describe("weight tensors above the device's largest buffer", () => {
  const GiB = 1024 * MiB;
  const big: TensorLayerBreakdown = {
    ...dense,
    output: 2.5 * GiB,
    max_output: 2.5 * GiB,
    moe: new Array(8).fill(3 * GiB),
    large_tensors: [...Array.from({ length: 8 }, (_, i) => [i, 3 * GiB, 1]), [-1, 2.5 * GiB, 0]],
  };
  const all = { output: true, blocks: 8, movedBlocks: 0 };

  it("stay in RAM when maxTensorMib is set (Vulkan 2 GiB)", () => {
    const p = simulateFitAt({ ...base, breakdown: big, ctx: 4096, maxTensorMib: 2048 }, all)!;
    const q = simulateFitAt({ ...base, breakdown: big, ctx: 4096 }, all)!;
    expect(q.dev_used_mib - p.dev_used_mib).toBeGreaterThanOrEqual(8 * 3072 + 2560 - 512);
    expect(p.host_used_mib - q.host_used_mib).toBe(8 * 3072 + 2560);
  });

  it("tensors under the limit still go to the device", () => {
    const p = simulateFitAt({ ...base, breakdown: big, ctx: 4096, maxTensorMib: 4096 }, all)!;
    const q = simulateFitAt({ ...base, breakdown: big, ctx: 4096 }, all)!;
    expect(p.dev_used_mib).toBe(q.dev_used_mib);
  });
});

describe("pinned output head", () => {
  const GiB = 1024 * MiB;
  const all = { output: true, blocks: 8, movedBlocks: 0 };
  it("a pinned untied output.weight does not turn into a tied embedding copy", () => {
    const b: TensorLayerBreakdown = {
      ...dense,
      embed: 3 * GiB,
      max_embed: 3 * GiB,
      output: 3 * GiB,
      max_output: 3 * GiB,
      large_tensors: [[-1, 3 * GiB, 0]],
    };
    const p = simulateFitAt({ ...base, breakdown: b, ctx: 4096, maxTensorMib: 2048 }, all)!;
    const q = simulateFitAt({ ...base, breakdown: b, ctx: 4096 }, all)!;
    expect(q.dev_used_mib - p.dev_used_mib).toBeGreaterThanOrEqual(3072 - 512);
  });
  it("a tied embedding larger than the buffer gets no device copy", () => {
    const b: TensorLayerBreakdown = { ...dense, embed: 3 * GiB, max_embed: 3 * GiB, output: 0, max_output: 0 };
    const p = simulateFitAt({ ...base, breakdown: b, ctx: 4096, maxTensorMib: 2048 }, all)!;
    const q = simulateFitAt({ ...base, breakdown: b, ctx: 4096 }, all)!;
    expect(q.dev_used_mib - p.dev_used_mib).toBeGreaterThanOrEqual(3072 - 512);
  });
});

describe("ternary weights on CUDA / ROCm", () => {
  const all = { output: true, blocks: 8, movedBlocks: 0 };
  const tq: TensorLayerBreakdown = {
    ...dense,
    ternary_tensors: Array.from({ length: 8 }, (_, i) => [i, 150 * MiB, 0]),
  };
  it("stay in RAM with noTernaryOnGpu", () => {
    const p = simulateFitAt({ ...base, breakdown: tq, ctx: 4096, noTernaryOnGpu: true }, all)!;
    const q = simulateFitAt({ ...base, breakdown: tq, ctx: 4096 }, all)!;
    expect(p.host_used_mib - q.host_used_mib).toBe(8 * 150);
    expect(q.dev_used_mib - p.dev_used_mib).toBeGreaterThanOrEqual(8 * 150 - 64);
  });
  it("a ternary tensor that is also over the buffer limit is pinned once", () => {
    const b: TensorLayerBreakdown = {
      ...dense,
      moe: [3072 * MiB, 0, 0, 0, 0, 0, 0, 0],
      large_tensors: [[0, 3072 * MiB, 1]],
      ternary_tensors: [[0, 3072 * MiB, 1]],
    };
    const p = simulateFitAt({ ...base, breakdown: b, ctx: 4096, noTernaryOnGpu: true, maxTensorMib: 2048 }, all)!;
    const q = simulateFitAt({ ...base, breakdown: b, ctx: 4096, maxTensorMib: 2048 }, all)!;
    expect(p.dev_used_mib).toBe(q.dev_used_mib);
  });
});

describe("KQ mask with block weights on the CPU", () => {
  it("ternary block weights on CUDA / ROCm: the mask leaves the device compute", () => {
    const tq: TensorLayerBreakdown = {
      ...dense,
      ternary_tensors: Array.from({ length: 8 }, (_, i) => [i, 150 * MiB, 0]),
    };
    const all = { output: true, blocks: 8, movedBlocks: 0 };
    const at = (ctx: number, noTernaryOnGpu: boolean) =>
      simulateFitAt({ ...base, breakdown: tq, ctx, noTernaryOnGpu }, all)!.compute_mib;
    expect(at(131072, true) - at(32768, true)).toBeLessThan(at(131072, false) - at(32768, false));
    expect(at(131072, false) - at(131072, true)).toBe(128);
  });
});

describe("one full-attention layer on the CPU in a hybrid MoE model", () => {
  const moeHybrid: TensorLayerBreakdown = {
    ...dense,
    dense: new Array(8).fill(20 * MiB),
    moe: new Array(8).fill(180 * MiB),
    max_moe: 60 * MiB,
  };
  const ctx = 262144;
  const at = (b: TensorLayerBreakdown, blocks: number) =>
    simulateFitAt({ ...base, breakdown: b, ctx }, { output: true, blocks, movedBlocks: blocks })!.compute_mib;
  it("keeps one cache copy, half of what two or more such layers keep", () => {
    expect(at(moeHybrid, 0) - at(moeHybrid, 4)).toBe((ctx * 2048) / MiB);
  });
  it("dense hybrids keep the full copy for one layer", () => {
    expect(at(dense, 4)).toBe(at(dense, 0));
  });
});

describe("MLA cache copied for CPU layers", () => {
  // GLM-4.7-Flash shape: latent 576 cached as K only, no V tensor.
  const mlaLayout = { ...layout, full_k: 576 * 8, full_v: 0, kinds: "ffffffff", full_max: 576, vocab: 1000 };
  it("holds the latent twice per token (as K and as the V view) plus the mask", () => {
    const ctx = 131072;
    const r = simulateFitAt({ ...base, layout: mlaLayout, ctx }, { output: true, blocks: 4, movedBlocks: 0 })!;
    expect(r.compute_mib).toBe(Math.round((ctx * (2 * 576 * 2 + 512 * 2)) / MiB + 64));
  });
});

describe("faKvF16 (Metal)", () => {
  // qwen3 4B-class: 8 KV heads x 128, every layer full attention.
  const q3Layout: KvLayout = {
    full_k: 4 * 1024,
    full_v: 4 * 1024,
    swa_k: 0,
    swa_v: 0,
    window: 0,
    state_bytes: 0,
    vocab: 151_936,
    kinds: "ffffffff",
    full_max: 2048,
  };
  const q3 = { ...base, layout: q3Layout };
  const all = { output: true, blocks: 8, movedBlocks: 0 };

  it("adds an F16 copy of the largest full layer's K+V beside the mask", () => {
    // 321-Code-AI on Metal b12977 at 256k: llama-fit-params 1342 MiB of compute.
    const r = simulateFitAt({ ...q3, ctx: 262144, faKvF16: true }, all)!;
    expect(r.compute_mib).toBe(256 + 1024 + 62);
    expect(simulateFitAt({ ...q3, ctx: 262144 }, all)!.compute_mib).toBeLessThan(700);
  });

  it("leaves short contexts at the logits stage", () => {
    const at = (faKvF16: boolean) => simulateFitAt({ ...q3, ctx: 32768, faKvF16 }, all)!.compute_mib;
    expect(at(true)).toBe(at(false));
  });

  it("does not apply when no full-attention layer is on the GPU", () => {
    const cpuOnly = { output: true, blocks: 0, movedBlocks: 0 };
    const at = (faKvF16: boolean) => simulateFitAt({ ...q3, ctx: 262144, faKvF16 }, cpuOnly)!.compute_mib;
    expect(at(true)).toBe(at(false));
  });
});

// Output head facts from llama.cpp b13171 (CUDA MX150 run; not backend-specific).
describe("output head", () => {
  const plain: KvLayout = { ...layout, state_bytes: 0, kinds: "ffffffff", full_max: 16 };

  it("a file with its own small output head has no tied copy of the embedding", () => {
    const smallHead: TensorLayerBreakdown = { ...dense, output: 5 * MiB, max_output: 5 * MiB };
    const tied = simulateFitAt(
      { ...base, breakdown: smallHead, ctx: 4096 },
      { output: true, blocks: 8, movedBlocks: 0 }
    )!;
    const own = simulateFitAt(
      { ...base, breakdown: { ...smallHead, own_head: true }, ctx: 4096 },
      { output: true, blocks: 8, movedBlocks: 0 }
    )!;
    expect(tied.dev_used_mib - own.dev_used_mib).toBeGreaterThan(250);
  });

  it("a model with no output head (classifier, embedding) gets no tied copy", () => {
    const noHead: TensorLayerBreakdown = { ...dense, output: 0, max_output: 0 };
    const run = (no_cache: boolean) =>
      simulateFitAt(
        { ...base, breakdown: noHead, layout: { ...plain, no_cache }, ctx: 4096 },
        { output: true, blocks: 8, movedBlocks: 0 }
      )!;
    expect(run(true).dev_used_mib).toBe(8 * 200 + 64);
  });

  it("gemma-embedding keeps its tied head on the GPU", () => {
    const noHead: TensorLayerBreakdown = { ...dense, output: 0, max_output: 0 };
    const run = (no_cache_head?: boolean) =>
      simulateFitAt(
        { ...base, breakdown: noHead, layout: { ...plain, no_cache: true, no_cache_head }, ctx: 4096 },
        { output: true, blocks: 8, movedBlocks: 0 }
      )!.dev_used_mib;
    expect(run(true)).toBeGreaterThan(run());
  });
});
