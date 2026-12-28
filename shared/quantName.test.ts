import { describe, expect, it } from "vitest";
import { extraQuant } from "./quantName.js";

describe("extraQuant", () => {
  it.each([
    ["m-Ternary-Bonsai-PTQ1_0.gguf", "TQ1_0"],
    ["m-Ternary-Bonsai-PQ2_0.gguf", "Q2_0"],
    ["m-L-TQ2_0-noPLE.gguf", "TQ2_0"],
    ["m-UD-TQ1_0.gguf", "UD-TQ1_0"],
    ["m-iMatrix-NVFP4-MTP.gguf", "NVFP4"],
  ])("reads %s", (file, quant) => {
    expect(extraQuant(file)).toBe(quant);
  });

  it.each(["model.gguf", "m-Q2_g64.gguf", "m-PQ4_0.gguf", "m-APTQ1_0.gguf", "mNVFP4x.gguf"])(
    "leaves %s unnamed",
    (file) => {
      expect(extraQuant(file)).toBeNull();
    }
  );
});
