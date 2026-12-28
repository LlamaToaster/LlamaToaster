import { describe, expect, it } from "vitest";
import { buildTensorLayerBreakdown, rowTablesReadLazily } from "./gguf.js";
import { detectMoe } from "./moePlacement.js";

const t = (name: string, size: number) => ({ name, size });

describe("buildTensorLayerBreakdown: routed-expert tensor names", () => {
  it("counts the fused ffn_gate_up_exps stack (gemma-4 26B-A4B) as expert bytes", () => {
    const b = buildTensorLayerBreakdown(
      [
        t("blk.0.attn_q.weight", 100),
        t("blk.0.ffn_gate_inp.weight", 5),
        t("blk.0.ffn_gate_up_exps.weight", 300),
        t("blk.0.ffn_down_exps.weight", 150),
        t("blk.1.ffn_gate_up_exps.weight", 300),
        t("blk.1.ffn_down_exps.weight", 150),
      ],
      2
    );
    expect(b.moe).toEqual([450, 450]);
    expect(b.dense).toEqual([105, 0]);
    const moe = detectMoe(b);
    expect(moe.isMoe).toBe(true);
    expect(moe.moeLayers).toEqual([0, 1]);
    expect(moe.expertBytesPerLayer).toBe(450);
  });

  it("counts the split gate / up / down stacks and the _chexps variant", () => {
    const b = buildTensorLayerBreakdown(
      [
        t("blk.0.ffn_gate_exps.weight", 10),
        t("blk.0.ffn_up_exps.weight", 20),
        t("blk.0.ffn_down_exps.weight", 30),
        t("blk.1.ffn_gate_chexps.weight", 40),
      ],
      2
    );
    expect(b.moe).toEqual([60, 40]);
    expect(b.dense).toEqual([0, 0]);
  });

  it("counts the older per-expert tensors (ffn_gate.3.weight)", () => {
    const b = buildTensorLayerBreakdown([t("blk.0.ffn_gate.3.weight", 7), t("blk.0.ffn_up.0.weight", 8)], 1);
    expect(b.moe).toEqual([15]);
  });

  it("keeps the router, shared experts and plain dense FFN tensors dense", () => {
    const b = buildTensorLayerBreakdown(
      [
        t("blk.0.ffn_gate_inp.weight", 5),
        t("blk.0.ffn_gate_shexp.weight", 7),
        t("blk.0.ffn_up_shexp.weight", 8),
        t("blk.0.ffn_down_shexp.weight", 9),
        t("blk.1.ffn_gate.weight", 11),
        t("blk.1.ffn_up.weight", 12),
        t("blk.1.ffn_down.weight", 13),
        t("blk.1.ffn_gate_up.weight", 14),
      ],
      2
    );
    expect(b.moe).toEqual([0, 0]);
    expect(b.dense).toEqual([29, 50]);
    expect(detectMoe(b).isMoe).toBe(false);
  });

  it("detects leading dense blocks followed by MoE blocks with fused experts", () => {
    const b = buildTensorLayerBreakdown(
      [
        t("blk.0.ffn_gate.weight", 11),
        t("blk.1.ffn_gate_up_exps.weight", 200),
        t("blk.2.ffn_gate_up_exps.weight", 200),
      ],
      3
    );
    expect(detectMoe(b).moeLayers).toEqual([1, 2]);
  });

  it("sums each block's ffn_gate* / ffn_up* / ffn_down* tensors as --fit's patterns match them", () => {
    const b = buildTensorLayerBreakdown(
      [
        t("blk.0.attn_q.weight", 100),
        t("blk.0.ffn_gate_inp.weight", 5),
        t("blk.0.ffn_gate_shexp.weight", 7),
        t("blk.0.ffn_up_shexp.weight", 7),
        t("blk.0.ffn_down_shexp.weight", 7),
        t("blk.0.ffn_gate_exps.weight", 100),
        t("blk.0.ffn_up_exps.weight", 100),
        t("blk.0.ffn_down_exps.weight", 100),
        t("blk.0.ffn_norm.weight", 1),
        t("blk.1.ffn_gate_up_exps.weight", 300),
        t("blk.1.ffn_down_exps.weight", 150),
      ],
      2
    );
    expect(b.ffn_gate).toEqual([112, 300]);
    expect(b.ffn_up).toEqual([107, 0]);
    expect(b.ffn_down).toEqual([107, 150]);
  });

  it("records weights stored with a weight scale (NVFP4), scale included", () => {
    const b = buildTensorLayerBreakdown(
      [
        t("blk.0.attn_q.weight", 100),
        t("blk.0.ffn_gate_up_exps.weight", 300),
        t("blk.0.ffn_gate_up_exps.scale", 1),
        t("blk.0.ffn_down_exps.weight", 150),
        t("blk.0.ffn_down_exps.scale", 1),
        t("blk.1.attn_q.weight", 80),
        t("blk.1.attn_q.scale", 1),
        t("blk.1.ffn_gate_up_exps.weight", 400),
        t("output.weight", 50),
        t("output.scale", 1),
      ],
      2
    );
    expect(b.scaled_moe).toEqual([452, 0]);
    expect(b.scaled_dense).toEqual([0, 81]);
    expect(b.scaled_output).toBe(51);
    // The scale tensors still count in their block's buckets.
    expect(b.moe).toEqual([452, 400]);
  });

  it("adds no scaled fields to a file without weight scales", () => {
    const b = buildTensorLayerBreakdown([t("blk.0.attn_q.weight", 100), t("blk.0.ffn_down_exps.weight", 150)], 1);
    expect(b).not.toHaveProperty("scaled_moe");
    expect(b).not.toHaveProperty("scaled_dense");
    expect(b).not.toHaveProperty("scaled_output");
  });
});

describe("buildTensorLayerBreakdown: tensors llama.cpp does not place", () => {
  it("keeps the MTP blocks (the last nextn_predict_layers) out of dense and moe", () => {
    const b = buildTensorLayerBreakdown(
      [
        t("blk.0.attn_q.weight", 10),
        t("blk.0.ffn_up_exps.weight", 40),
        t("blk.1.attn_q.weight", 11),
        t("blk.1.ffn_up_exps.weight", 41),
        t("blk.2.nextn.eh_proj.weight", 7),
        t("blk.2.ffn_up_exps.weight", 42),
      ],
      3,
      1
    );
    expect(b.dense).toEqual([10, 11, 0]);
    expect(b.moe).toEqual([40, 41, 0]);
    expect(b.mtp).toBe(49);
    expect(b.max_moe).toBe(41);
  });

  it("never treats every block as MTP, whatever the key says", () => {
    const b = buildTensorLayerBreakdown([t("blk.0.attn_q.weight", 10), t("blk.1.attn_q.weight", 11)], 2, 5);
    expect(b.dense).toEqual([10, 0]);
    expect(b.mtp).toBe(11);
  });

  const r = (name: string, size: number, rows: number) => ({ name, size, rows });
  it("tells an engram from per-layer embeddings by row count against token_embd", () => {
    const qwen4 = buildTensorLayerBreakdown(
      [r("token_embd.weight", 10, 248320), r("per_layer_token_embd.weight", 900, 160003584)],
      1
    );
    expect(qwen4.row_tables).toBe(900);
    expect(qwen4.row_tables_kind).toBe("engram");
    const gemma = buildTensorLayerBreakdown(
      [r("token_embd.weight", 10, 262144), r("per_layer_token_embd.weight", 900, 262144)],
      1
    );
    expect(gemma.row_tables_kind).toBe("ple");
    // Fewer rows than the vocabulary: a stub, not a lookup table.
    const stub = buildTensorLayerBreakdown(
      [r("token_embd.weight", 10, 248320), r("per_layer_token_embd.weight", 4, 512)],
      1
    );
    expect("row_tables" in stub).toBe(false);
    expect(stub.other).toBe(4);
  });

  it("finds engram tables under the LFM3 and Needle2 names", () => {
    const lfm = buildTensorLayerBreakdown([t("blk.0.attn_q.weight", 5), t("blk.1.ngram.table.weight", 700)], 2);
    expect(lfm.row_tables).toBe(700);
    expect(lfm.row_tables_kind).toBe("engram");
    expect(lfm.dense[1]).toBe(0);
    const needle = buildTensorLayerBreakdown([t("engram.0.tables", 300), t("engram.0.key_proj", 7)], 1);
    expect(needle.row_tables).toBe(300);
    expect(needle.other).toBe(7);
  });

  it("puts per_layer_token_embd (Qwen4 engram, Gemma-3n per-layer embeddings) in row_tables, not other", () => {
    const b = buildTensorLayerBreakdown(
      [t("per_layer_token_embd.weight", 900), t("rope_freqs.weight", 3), t("token_embd.weight", 50)],
      1
    );
    expect(b.row_tables).toBe(900);
    expect(b.other).toBe(3);
    expect(b.embed).toBe(50);
    expect("row_tables_lazy" in b).toBe(false);
    expect(buildTensorLayerBreakdown([t("per_layer_token_embd.weight", 900)], 1, 0, true).row_tables_lazy).toBe(true);
  });

  it("knows which architectures read the table lazily", () => {
    // Decided in llama.cpp's model code: every table is lazy but Gemma-3n's.
    for (const a of ["gemma4", "qwen4exp", "deepseek41", "hy_v4_flash", "llama", null, undefined])
      expect(rowTablesReadLazily(a)).toBe(true);
    expect(rowTablesReadLazily("gemma3n")).toBe(false);
  });

  it("records how many rows a token reads and how long one is", () => {
    const engram = buildTensorLayerBreakdown(
      [r("token_embd.weight", 50, 100), r("per_layer_token_embd.weight", 72_000, 1000)],
      1,
      0,
      true,
      16
    );
    expect(engram).toMatchObject({ row_tables_token_rows: 16, row_tables_row_bytes: 72 });
    expect("row_tables_external" in engram).toBe(false);
    const ple = buildTensorLayerBreakdown(
      [r("token_embd.weight", 50, 100), r("per_layer_token_embd.weight", 700, 100)],
      1
    );
    expect(ple).toMatchObject({ row_tables_token_rows: 1, row_tables_row_bytes: 7 });
  });

  it("tells a model whose engram is in another file from one with a stub", () => {
    const away = buildTensorLayerBreakdown([r("token_embd.weight", 50, 100)], 1, 0, true, 48);
    expect(away).toMatchObject({
      row_tables_external: true,
      row_tables_token_rows: 48,
      row_tables_kind: "engram",
      row_tables_lazy: true,
    });
    expect("row_tables" in away).toBe(false);
    const stub = buildTensorLayerBreakdown(
      [r("token_embd.weight", 50, 100), r("per_layer_token_embd.weight", 4, 16)],
      1,
      0,
      true,
      16
    );
    expect("row_tables_external" in stub).toBe(false);
  });

  it("adds neither field when there is nothing to put in it", () => {
    const b = buildTensorLayerBreakdown([t("blk.0.attn_q.weight", 10)], 1);
    expect("mtp" in b).toBe(false);
    expect("row_tables" in b).toBe(false);
  });
});

describe("buildTensorLayerBreakdown: dense FFN copy size", () => {
  const MiB = 1048576;
  it("keeps the two largest dense FFN tensors of a block and the FFN width", () => {
    const b = buildTensorLayerBreakdown(
      [
        { name: "blk.0.ffn_up.weight", size: 189 * MiB, rows: 43008 },
        { name: "blk.0.ffn_down.weight", size: 276 * MiB, rows: 8192 },
        { name: "blk.0.attn_q.weight", size: 300 * MiB, rows: 8192 },
        { name: "blk.1.ffn_gate.weight", size: 50 * MiB, rows: 16384 },
        { name: "blk.1.ffn_up.weight", size: 50 * MiB, rows: 16384 },
        { name: "blk.1.ffn_down.weight", size: 80 * MiB, rows: 6144 },
      ],
      2
    );
    expect(b.ffn_pair_max).toBe(465 * MiB);
    expect(b.ffn_rows).toBe(43008);
  });

  it("ignores routed experts", () => {
    const b = buildTensorLayerBreakdown(
      [
        { name: "blk.0.ffn_up_exps.weight", size: 900 * MiB, rows: 128 },
        { name: "blk.0.ffn_down_exps.weight", size: 900 * MiB, rows: 128 },
      ],
      1
    );
    expect(b.ffn_pair_max).toBeUndefined();
  });
});

describe("buildTensorLayerBreakdown: large tensors", () => {
  it("lists every block or output tensor over 1 GiB with its block and expert flag", () => {
    const G = 1024 ** 3;
    const b = buildTensorLayerBreakdown(
      [
        t("blk.0.ffn_up_exps.weight", 2 * G),
        t("blk.1.attn_q.weight", G + 1),
        t("blk.1.ffn_down_exps.weight", G),
        t("output.weight", 3 * G),
        t("token_embd.weight", 3 * G),
      ],
      2
    );
    expect(b.large_tensors).toEqual([
      [0, 2 * G, 1],
      [1, G + 1, 0],
      [-1, 3 * G, 0],
    ]);
  });
});

describe("buildTensorLayerBreakdown: ternary tensors", () => {
  it("lists TQ1_0 / TQ2_0 block and output tensors", () => {
    const b = buildTensorLayerBreakdown(
      [
        { name: "blk.0.attn_q.weight", size: 10, type: 34 },
        { name: "blk.0.attn_norm.weight", size: 1, type: 0 },
        { name: "blk.1.ffn_up_exps.weight", size: 20, type: 35 },
        { name: "output.weight", size: 30, type: 35 },
      ],
      2
    );
    expect(b.ternary_tensors).toEqual([
      [0, 10, 0],
      [1, 20, 1],
      [-1, 30, 0],
    ]);
  });
});

describe("buildTensorLayerBreakdown: whole-file rules", () => {
  it("an encoder-only model's enc.blk.N are its blocks (t5encoder)", () => {
    const b = buildTensorLayerBreakdown(
      [
        { name: "token_embd.weight", size: 100 },
        { name: "enc.blk.0.attn_q.weight", size: 10 },
        { name: "enc.blk.1.attn_q.weight", size: 20 },
      ],
      2
    );
    expect(b.dense).toEqual([10, 20]);
    expect(b.other).toBe(0);
  });

  it("marks a file that carries its own output.weight", () => {
    expect(
      buildTensorLayerBreakdown(
        [
          { name: "token_embd.weight", size: 100 },
          { name: "output.weight", size: 1 },
        ],
        1
      ).own_head
    ).toBe(true);
    expect(buildTensorLayerBreakdown([{ name: "token_embd.weight", size: 100 }], 1).own_head).toBeUndefined();
  });
});
