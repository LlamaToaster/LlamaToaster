import { afterEach, describe, expect, it, vi } from "vitest";
import { notModelKind, onlyLookupTables, type HeaderFacts } from "./headerKind";
import { readModelFacts } from "./hfHeader";

const t = (name: string, ...dims: number[]) => ({ name, dims });

describe("onlyLookupTables", () => {
  it("knows a table file by its tensors, whatever the converter named them", () => {
    expect(onlyLookupTables([t("per_layer_token_embd.weight", 256, 768022850)])).toBe(true);
    expect(
      onlyLookupTables([t("blk.1.engram_embd.weight", 256, 384006168), t("blk.14.engram_embd.weight", 256, 384016682)])
    ).toBe(true);
    expect(onlyLookupTables([t("model.layers.1.engram_layer.embedding.weight", 96, 164994380)])).toBe(true);
    // Stored transposed.
    expect(onlyLookupTables([t("some.table", 320001536, 128)])).toBe(true);
    // Gemma's per-layer embeddings: one row per token, known by name.
    expect(onlyLookupTables([t("per_layer_token_embd.weight", 8960, 262144)])).toBe(true);
  });

  it("allows the token embeddings and small helpers beside the table", () => {
    expect(
      onlyLookupTables([t("per_layer_token_embd.weight", 160, 320001536), t("token_embd.weight", 2560, 248320)])
    ).toBe(true);
    expect(
      onlyLookupTables([
        t("ple.weight", 160, 320001536),
        t("ple.layer_multipliers", 3),
        t("ple.ngram_heads_offsets", 16),
      ])
    ).toBe(true);
    expect(
      onlyLookupTables([
        t("engram.meta.token_map", 129280),
        t("engram.meta.primes", 8, 3, 2),
        t("blk.1.engram_embed.weight", 256, 384006168),
        t("blk.1.engram_embed.scale", 8, 384006168),
      ])
    ).toBe(true);
  });

  it("a tiny test model with a table is still a model", () => {
    expect(
      onlyLookupTables([
        t("per_layer_token_embd.weight", 8, 262144),
        t("token_embd.weight", 8, 262144),
        t("blk.0.attn_q.weight", 8, 8),
      ])
    ).toBe(false);
    expect(
      onlyLookupTables([
        t("per_layer_token_embd.weight", 8, 262144),
        t("token_embd.weight", 8, 262144),
        t("output_norm.weight", 8),
      ])
    ).toBe(false);
  });

  it("a network's matrices written as one long row are not tables", () => {
    expect(
      onlyLookupTables([
        t("model.diffusion_model.emb_in.proj_out.weight", 39321600, 1),
        t("model.diffusion_model.blocks.0.attn.norm.weight", 128),
      ])
    ).toBe(false);
  });

  it("an engram adapter, tables with the network that reads them, is not a bare table", () => {
    expect(
      onlyLookupTables([
        t("engram.table.6.0", 32, 16384),
        t("engram.hidden_key.6", 1024, 64),
        t("engram.value.6", 64, 1024),
      ])
    ).toBe(false);
  });

  it("a model that keeps its table inside is a model", () => {
    expect(
      onlyLookupTables([
        t("per_layer_token_embd.weight", 128, 160003584),
        t("token_embd.weight", 2048, 248320),
        t("blk.0.attn_q.weight", 2048, 2048),
      ])
    ).toBe(false);
    expect(onlyLookupTables([t("token_embd.weight", 2048, 248320)])).toBe(false);
    expect(onlyLookupTables([])).toBe(false);
  });
});

/** A GGUF header with one string key and the given tensors. */
function gguf(tensors: { name: string; dims: number[] }[]): Uint8Array<ArrayBuffer> {
  const out: number[] = [];
  const u32 = (n: number) => out.push(...new Uint8Array(new Uint32Array([n]).buffer));
  const u64 = (n: number) => out.push(...new Uint8Array(new BigUint64Array([BigInt(n)]).buffer));
  const str = (s: string) => {
    u64(s.length);
    out.push(...new TextEncoder().encode(s));
  };
  u32(0x46554747);
  u32(3);
  u64(tensors.length);
  u64(1);
  str("general.type");
  u32(8);
  str("model");
  for (const x of tensors) {
    str(x.name);
    u32(x.dims.length);
    x.dims.forEach(u64);
    u32(0);
    u64(0);
  }
  return new Uint8Array(out);
}

describe("readModelFacts", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("reports a table split into parts, the first without tensors, as a table", async () => {
    vi.stubGlobal("fetch", async (url: string) => {
      const body = gguf(url.includes("00001-of") ? [] : [t("blk.1.engram_embd.weight", 256, 384006168)]);
      return new Response(body, {
        status: 206,
        headers: { "content-range": `bytes 0-${body.length - 1}/${body.length}` },
      });
    });
    await expect(readModelFacts("a/b", "m-engram-MXFP8-00001-of-00002.gguf")).rejects.toMatchObject({
      reason: "not_model",
      kind: "table",
    });
  });

  describe("a header with a file embedded in it", () => {
    // [magic, version, 1 tensor, 3 keys]: architecture, an 80 MB array, block_count, then the tensor.
    const u32 = (n: number) => [...new Uint8Array(new Uint32Array([n]).buffer)];
    const u64 = (n: number) => [...new Uint8Array(new BigUint64Array([BigInt(n)]).buffer)];
    const str = (s: string) => [...u64(s.length), ...new TextEncoder().encode(s)];
    const long = 80_000_000;
    const before = [
      ...u32(0x46554747),
      ...u32(3),
      ...u64(1),
      ...u64(3),
      ...str("general.architecture"),
      ...u32(8),
      ...str("llama"),
      ...str("app.files"),
      ...u32(9),
      ...u32(0),
      ...u64(long),
    ];
    const after = [
      ...str("llama.block_count"),
      ...u32(4),
      ...u32(1),
      ...str("engram.0.tables"),
      ...u32(2),
      ...u64(64),
      ...u64(40_000_000),
      ...u32(0),
      ...u64(0),
    ];
    const serve = (size: number) => {
      const asked: [number, number][] = [];
      vi.stubGlobal("fetch", async (_: string, init: { headers: { range: string } }) => {
        const [from, to] = init.headers.range.slice(6).split("-").map(Number);
        const body = new Uint8Array(Math.max(0, Math.min(to + 1, size) - from));
        for (const [at, part] of [
          [0, before],
          [before.length + long, after],
        ] as [number, number[]][]) {
          for (let i = Math.max(0, from - at); i < part.length && at + i - from < body.length; i++)
            body[at + i - from] = part[i];
        }
        asked.push([from, to]);
        return new Response(body, { status: 206, headers: { "content-range": `bytes ${from}-${to}/${size}` } });
      });
      return asked;
    };
    afterEach(() => vi.unstubAllGlobals());

    it("says so after the first request, and waits for a click", async () => {
      const asked = serve(3e9);
      await expect(readModelFacts("a/b", "m.gguf")).rejects.toMatchObject({
        reason: "too_large",
        message: expect.stringContaining("over 80 MB"),
      });
      expect(asked).toHaveLength(1);
    });

    it("jumps over the embedded file when asked to read it", async () => {
      const asked = serve(3e9);
      await expect(readModelFacts("a/b", "m.gguf", { long: true })).rejects.toMatchObject({
        reason: "not_model",
        kind: "table",
      });
      expect(asked.map(([from]) => from)).toEqual([0, before.length + long]);
    });

    it("a value longer than the file is a broken file", async () => {
      serve(1e6);
      await expect(readModelFacts("a/b", "m.gguf")).rejects.toMatchObject({ reason: "not_gguf" });
    });
  });

  describe("a DeepSeek-V4.1 model", () => {
    const u32 = (n: number) => [...new Uint8Array(new Uint32Array([n]).buffer)];
    const u64 = (n: number) => [...new Uint8Array(new BigUint64Array([BigInt(n)]).buffer)];
    const str = (s: string) => [...u64(s.length), ...new TextEncoder().encode(s)];
    const num = (key: string, n: number) => [...str(`deepseek41.${key}`), ...u32(4), ...u32(n)];
    const model = (heads: boolean) => {
      const kv = [
        [...str("general.architecture"), ...u32(8), ...str("deepseek41")],
        num("block_count", 1),
        num("embedding_length", 8),
        num("attention.head_count", 1),
        num("attention.head_count_kv", 1),
        num("context_length", 4096),
        ...(heads
          ? [
              [
                ...str("deepseek41.ple.head_vocab_sizes"),
                ...u32(9),
                ...u32(10),
                ...u64(48),
                ...Array.from({ length: 48 }, () => u64(16000057)).flat(),
              ],
            ]
          : []),
      ];
      const tensors = ["token_embd.weight", "blk.0.attn_q.weight", "output_norm.weight"].map((n, i) => [
        ...str(n),
        ...u32(2),
        ...u64(8),
        ...u64(8),
        ...u32(0),
        ...u64(i * 256),
      ]);
      return new Uint8Array([
        ...u32(0x46554747),
        ...u32(3),
        ...u64(tensors.length),
        ...u64(kv.length),
        ...kv.flat(),
        ...tensors.flat(),
      ]);
    };
    const serve = (files: Record<string, Uint8Array<ArrayBuffer>>) =>
      vi.stubGlobal("fetch", async (url: string) => {
        const body = files[url.split("/").pop()!];
        return new Response(body, {
          status: 206,
          headers: { "content-range": `bytes 0-${body.length - 1}/${body.length + 4096}` },
        });
      });

    it("whose table is in another file lists the repo's tables, told by their headers", async () => {
      serve({
        "m.gguf": model(true),
        "m-engram-Q8.gguf": gguf([t("per_layer_token_embd.weight", 256, 768_000_000, 1)]),
        "m-engram-IQ4.gguf": gguf([t("per_layer_token_embd.weight", 256, 768_000_000)]),
        "ple-7B.gguf": gguf([t("blk.0.attn_q.weight", 8, 8)]),
      });
      const facts = await readModelFacts("a/tables", "m.gguf", {
        tables: [
          { path: "m-engram-Q8.gguf", bytes: 768e6 * 272 },
          { path: "m-engram-IQ4.gguf", bytes: 768e6 * 144 },
          { path: "ple-7B.gguf", bytes: 5 },
        ],
      });
      expect(facts.breakdown).toMatchObject({ row_tables_external: true, row_tables_token_rows: 48 });
      expect(facts.tables).toEqual([
        { path: "m-engram-IQ4.gguf", bytes: 768e6 * 144, rowBytes: 144 },
        { path: "m-engram-Q8.gguf", bytes: 768e6 * 272, rowBytes: 272 },
      ]);
    });

    it("split in two, with the shared table as part 2, is read from part 1 alone", async () => {
      serve({ "m-00001-of-00002.gguf": model(true) });
      const facts = await readModelFacts("a/split", "m-00001-of-00002.gguf", { parts: ["m-00001-of-00002.gguf"] });
      expect(facts.breakdown.row_tables_external).toBe(true);
      expect(facts.tables).toEqual([]);
    });

    it("written for another engine is not supported", async () => {
      serve({ "m.gguf": model(false), "n-00001-of-00002.gguf": model(false) });
      await expect(readModelFacts("a/fork", "m.gguf")).rejects.toMatchObject({ reason: "unsupported" });
    });
  });

  it("reads a file with hundreds of thousands of tensors", async () => {
    const body = gguf([
      t("engram.0.tables", 64, 40000000),
      ...Array.from({ length: 150_000 }, (_, i) => t(`h${i}`, 1)),
    ]);
    vi.stubGlobal(
      "fetch",
      async () =>
        new Response(body, { status: 206, headers: { "content-range": `bytes 0-${body.length - 1}/${body.length}` } })
    );
    await expect(readModelFacts("a/b", "m.gguf")).rejects.toMatchObject({ reason: "not_model", kind: "table" });
  });
});

describe("notModelKind", () => {
  const h = (o: Partial<HeaderFacts>): HeaderFacts => ({
    architecture: "qwen4exp",
    type: "model",
    blocks: 3,
    mtpBlocks: 1,
    tensors: [
      t("token_embd.weight", 8, 8),
      t("blk.0.attn_q.weight", 8, 8),
      t("blk.1.attn_q.weight", 8, 8),
      t("blk.2.nextn.eh_proj.weight", 8, 8),
    ],
    ...o,
  });

  it("leaves models alone, with or without their MTP head, whatever the name says", () => {
    expect(notModelKind(h({}), "m-MTP-Q4_K_M.gguf")).toBeNull();
    expect(notModelKind(h({ tensors: h({}).tensors.slice(0, 3) }), "m-IQ2_XXS-imatrix.gguf")).toBeNull();
    expect(notModelKind(h({ blocks: null, mtpBlocks: null }))).toBeNull();
  });

  it("a looped model stores the blocks it repeats once, T5 has two stacks, BERT has no output_norm", () => {
    const ends = [t("token_embd.weight", 8, 8), t("output_norm.weight", 8)];
    expect(
      notModelKind(
        h({ architecture: "inkling2", blocks: 48, mtpBlocks: null, tensors: [...ends, t("blk.0.attn_q.weight", 8, 8)] })
      )
    ).toBeNull();
    expect(
      notModelKind(
        h({
          architecture: "t5",
          blocks: 1,
          mtpBlocks: null,
          tensors: [
            t("token_embd.weight", 8, 8),
            t("enc.blk.0.attn_q.weight", 8, 8),
            t("dec.blk.0.attn_q.weight", 8, 8),
          ],
        })
      )
    ).toBeNull();
    expect(
      notModelKind(
        h({
          architecture: "bert",
          blocks: 1,
          mtpBlocks: null,
          tensors: [t("token_embd.weight", 8, 8), t("blk.0.attn_q.weight", 8, 8)],
        })
      )
    ).toBeNull();
  });

  it("whole models with fewer blocks than they count", () => {
    const embd = t("token_embd.weight", 8, 8);
    const blk = (i: number) => t(`blk.${i}.attn_q.weight`, 8, 8);
    // HRM-Text: 12 stored blocks run 48 times, and no output_norm.
    expect(
      notModelKind(
        h({
          architecture: "hrm_text",
          blocks: 48,
          mtpBlocks: null,
          tensors: [embd, blk(0), blk(1), t("output.weight", 8, 8)],
        })
      )
    ).toBeNull();
    // Kokoro: one block for all 12 layers.
    expect(
      notModelKind(h({ architecture: "kokoro", blocks: 12, mtpBlocks: null, tensors: [embd, blk(0)] }))
    ).toBeNull();
    expect(
      notModelKind(h({ architecture: "static-embedding", blocks: 1, mtpBlocks: null, tensors: [embd] }))
    ).toBeNull();
  });

  it("an MTP head counted among the blocks is a head", () => {
    const ends = [t("token_embd.weight", 8, 8), t("output_norm.weight", 8)];
    expect(
      notModelKind(
        h({
          architecture: "iquest_q1",
          blocks: 89,
          mtpBlocks: null,
          tensors: [...ends, t("blk.88.nextn.eh_proj.weight", 8, 8), t("blk.88.attn_q.weight", 8, 8)],
        })
      )
    ).toBe("mtp");
    expect(
      notModelKind(
        h({
          architecture: "iquest_q1",
          blocks: 2,
          mtpBlocks: null,
          tensors: [...ends, t("blk.0.attn_q.weight", 8, 8), t("blk.1.nextn.eh_proj.weight", 8, 8)],
        })
      )
    ).toBeNull();
  });

  it("goes by architecture and type", () => {
    for (const [architecture, kind] of [
      ["gemma4_assistant", "mtp"],
      ["eagle4", "draft"],
      ["yue2_lora", "adapter"],
      ["l0xre-draft-head", "draft"],
      ["clinicdx_audio_proj", "mmproj"],
    ] as const) {
      expect(
        notModelKind(h({ architecture, type: null, blocks: null, mtpBlocks: null, tensors: [t("fc.weight", 8, 8)] }))
      ).toBe(kind);
    }
  });

  it("goes by architecture and type, more", () => {
    expect(notModelKind(h({ architecture: "dflash" }), "drafter.gguf")).toBe("dflash");
    expect(notModelKind(h({ architecture: "dflash" }), "dspark-m-Q8_0.gguf")).toBe("dspark");
    expect(notModelKind(h({ architecture: "deepseek41-dspark" }))).toBe("dspark");
    expect(notModelKind(h({ architecture: "eagle3" }))).toBe("eagle3");
    expect(notModelKind(h({ architecture: "gemma4-assistant" }))).toBe("mtp");
    expect(notModelKind(h({ type: "drafter" }))).toBe("draft");
    expect(notModelKind(h({ type: "adapter" }))).toBe("adapter");
    expect(notModelKind(h({ architecture: "clip", type: "mmproj" }), "projector-00000.gguf")).toBe("mmproj");
    expect(notModelKind(h({ architecture: null, type: "imatrix" }))).toBe("imatrix");
    expect(notModelKind(h({ architecture: "controlvector" }))).toBe("cvector");
  });

  it("tells a lone MTP head and a part of a model by the blocks in the file", () => {
    const [embd, b0, , mtp] = h({}).tensors;
    expect(notModelKind(h({ tensors: [embd, mtp] }))).toBe("mtp");
    expect(notModelKind(h({ blocks: null, mtpBlocks: null, tensors: [mtp] }))).toBe("mtp");
    expect(notModelKind(h({ tensors: [b0] }))).toBe("part");
    expect(notModelKind(h({ tensors: [embd] }))).toBe("part");
    // Slices of the network with one of its ends.
    expect(notModelKind(h({ blocks: 5, tensors: [embd, b0, t("blk.1.attn_q.weight", 8, 8)] }))).toBe("part");
    expect(notModelKind(h({ tensors: [h({}).tensors[2], t("output_norm.weight", 8)] }))).toBe("part");
    // Both ends and not one block between them.
    expect(notModelKind(h({ tensors: [embd, t("output_norm.weight", 8)] }))).toBe("part");
    // The blocks are there, named another way.
    expect(
      notModelKind(h({ architecture: "qwen3.5-flash", tensors: [embd, t("layers.0.mlp.fc.weight", 8, 8)] }))
    ).toBeNull();
    // One set of weights for every layer (BDH).
    expect(
      notModelKind(h({ architecture: "bdh", tensors: [embd, t("output.weight", 8, 8), t("bdh.encoder", 8, 8, 4)] }))
    ).toBeNull();
    // The embeddings of a model split by layers, with the output's extra tensors.
    expect(notModelKind(h({ architecture: "deepseek4", tensors: [embd, t("output_hc_fn.weight", 8, 4)] }))).toBe(
      "part"
    );
    // Another engine's names: no telling.
    expect(
      notModelKind(
        h({ architecture: "acestep-dit", type: null, tensors: [t("layers.0.self_attn.q_proj.weight", 8, 8)] })
      )
    ).toBeNull();
  });
});
