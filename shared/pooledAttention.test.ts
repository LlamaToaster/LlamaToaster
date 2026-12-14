import { describe, expect, it } from "vitest";
import { cudaPooledAttention, nvidiaKvRows } from "./pooledAttention.js";

describe("nvidiaKvRows", () => {
  it("compute capability decides first: 7.5 and up", () => {
    expect(nvidiaKvRows({ computeCap: 8.6, name: "GeForce MX150" })).toBe(true);
    expect(nvidiaKvRows({ computeCap: 7.5 })).toBe(true);
    expect(nvidiaKvRows({ computeCap: 7.0 })).toBe(false);
    expect(nvidiaKvRows({ computeCap: 6.1 })).toBe(false);
  });

  it("then WebGPU's architecture", () => {
    expect(nvidiaKvRows({ architecture: "ampere" })).toBe(true);
    expect(nvidiaKvRows({ architecture: "lovelace" })).toBe(true);
    expect(nvidiaKvRows({ architecture: "pascal" })).toBe(false);
    expect(nvidiaKvRows({ architecture: "volta" })).toBe(false);
  });

  it("then the name: Turing and newer", () => {
    for (const name of [
      "NVIDIA GeForce RTX 3090",
      "NVIDIA GeForce RTX 2060",
      "NVIDIA TITAN RTX",
      "Quadro RTX 4000",
      "NVIDIA RTX A2000",
      "NVIDIA GeForce GTX 1660 SUPER",
      "NVIDIA GeForce GTX 1650",
      "NVIDIA GeForce MX450",
      "NVIDIA GeForce MX550",
      "Tesla T4",
      "NVIDIA A100-SXM4-80GB",
      "NVIDIA L4",
      "NVIDIA H100 PCIe",
    ]) expect(nvidiaKvRows({ name }), name).toBe(true);
  });

  it("then the name: older than Turing", () => {
    for (const name of [
      "NVIDIA GeForce MX150",
      "NVIDIA GeForce MX250",
      "NVIDIA GeForce MX350",
      "NVIDIA GeForce GTX 1080 Ti",
      "NVIDIA GeForce GTX 1050",
      "NVIDIA GeForce GTX 970",
      "NVIDIA GeForce GT 1030",
      "NVIDIA TITAN Xp",
      "NVIDIA TITAN V",
      "NVIDIA GeForce GTX TITAN X",
      "Quadro P4000",
      "Tesla P40",
      "Tesla V100-PCIE-16GB",
    ]) expect(nvidiaKvRows({ name }), name).toBe(false);
  });

  it("null when nothing tells", () => {
    expect(nvidiaKvRows({})).toBeNull();
    expect(nvidiaKvRows({ name: "NVIDIA GeForce 940MX" })).toBeNull();
    expect(nvidiaKvRows({ name: "Some GPU" })).toBeNull();
  });
});

describe("cudaPooledAttention", () => {
  it("maps to the calculator's paths", () => {
    expect(cudaPooledAttention({ name: "NVIDIA GeForce RTX 3080" })).toBe("kv_rows");
    expect(cudaPooledAttention({ name: "NVIDIA GeForce MX150" })).toBe("cuda_mask");
    expect(cudaPooledAttention({ name: "unknown" })).toBeUndefined();
  });
});
