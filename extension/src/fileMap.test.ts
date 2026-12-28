import { describe, expect, it } from "vitest";
import { mapChipFiles, mapChipsBySize, modelParts, tableCandidates, tableFiles } from "./fileMap";

const f = (path: string, size = 1000) => ({ path, size });

describe("mapChipFiles", () => {
  it("never points a quant chip at an MTP head, a draft, a projector or an imatrix", () => {
    const files = [
      f("gemma-Q8_0.gguf", 9000),
      f("MTP/mtp-gemma-Q8_0.gguf", 400),
      f("dspark-gemma-Q4_0.gguf", 200),
      f("gemma-Q4_0.gguf", 5000),
      f("gemma-dflash-BF16.gguf", 300),
      f("mmproj-F32.gguf"),
      f("imatrix_unsloth.gguf"),
    ];
    const { models, drafts } = mapChipFiles(["Q8_0", "Q4_0", "BF16"], files);
    expect(models.get("Q8_0")).toBe("gemma-Q8_0.gguf");
    expect(models.get("Q4_0")).toBe("gemma-Q4_0.gguf");
    expect(models.has("BF16")).toBe(false);
    // Hugging Face badges those itself: nothing of ours.
    expect(drafts.size).toBe(0);
  });

  it("a quant glued to a prefix letter (PTQ1_0, PQ2_0) still maps, without stealing other labels' files", () => {
    const files = [
      f("m-Ternary-Bonsai-PTQ1_0.gguf"),
      f("m-Ternary-Bonsai-PQ2_0.gguf"),
      f("m-UD-IQ2_S.gguf"),
      f("m-Q2_K.gguf"),
    ];
    const { models } = mapChipFiles(["TQ1_0", "Q2_0", "UD-IQ2_S", "Q2_K", "Q2_S"], files);
    expect(models.get("TQ1_0")).toBe("m-Ternary-Bonsai-PTQ1_0.gguf");
    expect(models.get("Q2_0")).toBe("m-Ternary-Bonsai-PQ2_0.gguf");
    expect(models.get("UD-IQ2_S")).toBe("m-UD-IQ2_S.gguf");
    expect(models.has("Q2_S")).toBe(false);
  });

  it("same-named chips are told apart by the size on the chip", () => {
    const GB = 1e9;
    const files = [
      f("m-UD-DW-IQ3_S.gguf", 12.3 * GB),
      f("m-GSQ-RCO-IQ3_S.gguf", 11.8 * GB),
      f("m-Swift-GSQ-RCO-IQ3_S.gguf", 12.1 * GB),
      f("m-UD-IQ3_S.gguf", 12 * GB),
      f("m-Q4_K-00001-of-00002.gguf", 5 * GB),
      f("m-Q4_K-00002-of-00002.gguf", 4 * GB),
    ];
    const chips = [
      { label: "IQ3_S", gb: 12.1 },
      { label: "IQ3_S", gb: 12.3 },
      { label: "IQ3_S", gb: 11.8 },
      { label: "UD-IQ3_S", gb: 12 },
      { label: "Q4_K", gb: 9 },
      { label: "IQ3_S", gb: 30 },
      { label: "Q4_K", gb: null },
    ];
    expect(mapChipsBySize(chips, files)).toEqual([
      "m-Swift-GSQ-RCO-IQ3_S.gguf",
      "m-UD-DW-IQ3_S.gguf",
      "m-GSQ-RCO-IQ3_S.gguf",
      "m-UD-IQ3_S.gguf",
      "m-Q4_K-00001-of-00002.gguf",
      null,
      null,
    ]);
  });

  it("a repo of drafts only, which Hugging Face shows without a badge, gets our badge on every chip", () => {
    const { models, drafts } = mapChipFiles(
      ["Q4_0", "Q8_0"],
      [f("dspark-MiniCPM-Q4_0.gguf"), f("dspark-MiniCPM-Q8_0.gguf"), f("README.md")]
    );
    expect(models.size).toBe(0);
    expect([...drafts.values()].map((t) => t.label)).toEqual(["DSPARK", "DSPARK"]);
  });

  it("a part 2 the repo keeps once as an n-gram table is not one of the quant's own files", () => {
    // ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF
    const GB = 1e9;
    const files = [
      f("Q-GSQ-RCO-IQ3_S-00001-of-00002.gguf", 16.6 * GB),
      f("Q-GSQ-RCO-Q4_K_S-00001-of-00002.gguf", 20.9 * GB),
      f("mmproj-Q-BF16.gguf", 0.9 * GB),
      f("ngram/Q-ngram-Q8_0.gguf", 21.8 * GB),
      f("ngram/Q-ngram-BF16.gguf", 41 * GB),
    ];
    const chips = [
      { label: "IQ3_S", gb: 16.6 },
      { label: "Q4_K_S", gb: 20.9 },
      { label: "Q8_0", gb: 21.8 },
      { label: "BF16", gb: 41 },
    ];
    const { models, drafts } = mapChipFiles(
      chips.map((c) => c.label),
      files
    );
    expect([...models.keys()].sort()).toEqual(["IQ3_S", "Q4_K_S"]);
    expect([...drafts].map(([label, tag]) => [label, tag.label]).sort()).toEqual([
      ["BF16", "N-GRAM"],
      ["Q8_0", "N-GRAM"],
    ]);
    expect(mapChipsBySize(chips, files)).toEqual([
      "Q-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
      "Q-GSQ-RCO-Q4_K_S-00001-of-00002.gguf",
      null,
      null,
    ]);
    // The table is a separate file to get, whichever of them (hfHeader.ts tables).
    expect(modelParts("Q-GSQ-RCO-Q4_K_S-00001-of-00002.gguf", files)).toEqual(["Q-GSQ-RCO-Q4_K_S-00001-of-00002.gguf"]);
  });

  it("whole splits, a gap with no table and an ngram model stay as they are", () => {
    const whole = [f("m-Q4_K-00001-of-00002.gguf"), f("m-Q4_K-00002-of-00002.gguf"), f("my-ngram-7B-Q8_0.gguf")];
    expect(tableFiles(whole)).toEqual([]);
    expect(mapChipFiles(["Q8_0"], whole).models.get("Q8_0")).toBe("my-ngram-7B-Q8_0.gguf");
    expect(modelParts("m-Q4_K-00001-of-00002.gguf", whole)).toEqual([
      "m-Q4_K-00001-of-00002.gguf",
      "m-Q4_K-00002-of-00002.gguf",
    ]);
    expect(modelParts("m-Q4_K-00001-of-00002.gguf", [f("m-Q4_K-00001-of-00002.gguf")])).toEqual([
      "m-Q4_K-00001-of-00002.gguf",
      "m-Q4_K-00002-of-00002.gguf",
    ]);
  });

  it("a quant made with an imatrix is a model, an imatrix is not", () => {
    const files = [
      f("DeepSeek-V4-Flash-Q2_K-imatrix.gguf", 9000),
      f("DeepSeek-V4-Flash-imatrix.gguf", 10),
      f("m.imatrix.gguf", 10),
      f("NEO-IMATRIX-MAX.Q4_K_M.gguf", 9000),
    ];
    const { models } = mapChipFiles(["Q2_K-imatrix", "Q4_K_M", "imatrix"], files);
    expect([...models.values()].sort()).toEqual(["DeepSeek-V4-Flash-Q2_K-imatrix.gguf", "NEO-IMATRIX-MAX.Q4_K_M.gguf"]);
  });

  it("a chip with Hugging Face's MTP badge pairs with the model that has MTP in its name", () => {
    const files = [f("m-Q4_K_M.gguf", 20e9), f("m-MTP-Q4_K_M.gguf", 20.3e9), f("mtp-m-Q4_K_M.gguf", 1e9)];
    expect(
      mapChipsBySize(
        [
          { label: "Q4_K_M", gb: 20 },
          { label: "Q4_K_M", gb: 20.3, badged: true },
        ],
        files
      )
    ).toEqual(["m-Q4_K_M.gguf", "m-MTP-Q4_K_M.gguf"]);
  });

  it("finds a file whose quant is in the middle of its name, by size", () => {
    const files = [
      f("m-Layers37-42Q4KExperts-F16-chat-v2.gguf", 165e9),
      f("m-F16-chat.gguf", 156e9),
      f("m-Q8_0.gguf", 300e9),
    ];
    expect(
      mapChipsBySize(
        [
          { label: "F16", gb: 156 },
          { label: "F16", gb: 165 },
          { label: "Q8_0", gb: 300 },
        ],
        files
      )
    ).toEqual(["m-F16-chat.gguf", "m-Layers37-42Q4KExperts-F16-chat-v2.gguf", "m-Q8_0.gguf"]);
  });

  it("EAGLE3 drafts get our badge; a model named -MTP- stays a model", () => {
    expect(mapChipFiles(["F16"], [f("Qwen3-8B-speculator.eagle3-F16.gguf")]).drafts.get("F16")?.label).toBe("EAGLE3");
    expect(mapChipFiles(["Q4_K_M"], [f("Qwen3.6-27B-MTP-Q4_K_M.gguf")]).models.get("Q4_K_M")).toBe(
      "Qwen3.6-27B-MTP-Q4_K_M.gguf"
    );
  });
});

describe("tableCandidates", () => {
  it("finds the files that may be a separate table, a split one with all its parts' size", () => {
    const files = [
      f("DeepSeek-V4.1-Flash-IQ1_M-00001-of-00002.gguf", 10),
      f("DeepSeek-V4.1-Flash-IQ1_M-00002-of-00002.gguf", 20),
      f("engram/DeepSeek-V4.1-Flash-engram-IQ4_NL.gguf", 100),
      f("DeepSeek-V4.1-Flash-ngram-BF16-00001-of-00002.gguf", 200),
      f("DeepSeek-V4.1-Flash-ngram-BF16-00002-of-00002.gguf", 150),
      f("simple-Q4_K_M.gguf", 5),
      f("engram/README.md", 1),
    ];
    expect(tableCandidates(files)).toEqual([
      { path: "engram/DeepSeek-V4.1-Flash-engram-IQ4_NL.gguf", bytes: 100 },
      { path: "DeepSeek-V4.1-Flash-ngram-BF16-00001-of-00002.gguf", bytes: 350 },
    ]);
  });
});
