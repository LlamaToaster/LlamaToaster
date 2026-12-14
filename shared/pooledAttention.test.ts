import { describe, expect, it } from "vitest";
import { pooledAttentionFor } from "./pooledAttention.js";

describe("pooledAttentionFor", () => {
  it("follows llama.cpp's answer", () => {
    expect(pooledAttentionFor("cuda", true)).toBe("kv_rows");
    expect(pooledAttentionFor("cuda", false)).toBe("cuda_mask");
  });

  it("keeps the default mask path off CUDA when row lists are off", () => {
    expect(pooledAttentionFor("vulkan", false)).toBeUndefined();
    expect(pooledAttentionFor("rocm", false)).toBeUndefined();
    expect(pooledAttentionFor("vulkan", true)).toBe("kv_rows");
  });

  it("keeps the default without an answer, whatever the backend", () => {
    expect(pooledAttentionFor("cuda", undefined)).toBeUndefined();
    expect(pooledAttentionFor("cuda", null)).toBeUndefined();
    expect(pooledAttentionFor(undefined, undefined)).toBeUndefined();
  });
});
