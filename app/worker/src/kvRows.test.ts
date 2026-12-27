import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { kvRowsProbeArgs, parseKvRowsLog, readKvRowsRecord, writeKvRowsRecord } from "./kvRows.js";

describe("parseKvRowsLog", () => {
  it("reads llama.cpp's resolve_fused_ops answer", () => {
    // RTX 3090, b13171
    expect(parseKvRowsLog("0.01.2 I resolve_fused_ops: Flash Attention over K/V rows enabled\n")).toBe(true);
    // MX150, b13171: one fit attempt may still say enabled; any refusal wins
    expect(
      parseKvRowsLog(
        [
          "W resolve_fused_ops: layer 3 is assigned to device CUDA0 but Flash Attention over K/V rows is assigned to device CPU (usually due to missing support)",
          "W resolve_fused_ops: Flash Attention over K/V rows not supported, set to disabled",
          "I resolve_fused_ops: Flash Attention over K/V rows enabled",
        ].join("\n")
      )
    ).toBe(false);
  });

  it("is null when the build never decides (before b13156)", () => {
    expect(parseKvRowsLog("I resolve_fused_ops: fused top-k mask enabled\n")).toBeNull();
    expect(parseKvRowsLog("")).toBeNull();
  });
});

describe("kvRowsProbeArgs", () => {
  it("puts every layer on the GPU with flash attention on, no fit search", () => {
    const args = kvRowsProbeArgs("m.gguf");
    expect(args.join(" ")).toContain("-fa on");
    expect(args.join(" ")).toContain("-ngl 99");
    expect(args).not.toContain("-fitt");
  });
});

describe("kv-rows.json", () => {
  let dir: string | null = null;
  afterEach(() => {
    if (dir) rmSync(dir, { recursive: true, force: true });
    dir = null;
  });

  it("round-trips and rejects anything else", () => {
    dir = mkdtempSync(join(tmpdir(), "llamatoaster-kvrows-test-"));
    const p = join(dir, "kv-rows.json");
    expect(readKvRowsRecord(p)).toBeNull();
    const rec = { build: "b13171", backend: "cuda", kv_rows: false, checked_at: "2026-12-14T00:00:00.000Z" };
    writeKvRowsRecord(p, rec);
    expect(readKvRowsRecord(p)).toEqual(rec);
    writeKvRowsRecord(p, { ...rec, kv_rows: null });
    expect(readKvRowsRecord(p)?.kv_rows).toBeNull();
    writeFileSync(p, JSON.stringify({ build: "b13171", backend: "cuda", kv_rows: "yes" }));
    expect(readKvRowsRecord(p)).toBeNull();
    writeFileSync(p, "{");
    expect(readKvRowsRecord(p)).toBeNull();
  });
});
