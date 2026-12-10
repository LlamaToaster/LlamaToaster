import { describe, expect, it } from "vitest";
import { keepsNoMemory } from "./gguf.js";

describe("keepsNoMemory", () => {
  it("follows llama_model::create_memory", () => {
    expect(keepsNoMemory("clef", undefined, 0)).toBe(true);
    expect(keepsNoMemory("lfm3", false, 0)).toBe(true);
    expect(keepsNoMemory("lfm3", undefined, 0)).toBe(false);
    expect(keepsNoMemory("lfm2", false, 2)).toBe(true);
    expect(keepsNoMemory("lfm2", false, 0)).toBe(false);
    expect(keepsNoMemory("qwen3", false, 0)).toBe(false);
  });
});
