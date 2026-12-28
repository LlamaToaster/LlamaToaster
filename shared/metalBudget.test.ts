import { describe, expect, it } from "vitest";
import { estimateMetalWorkingSetMib, macosMajor, metalBudgetNote, resolveMetalBudget } from "./metalBudget";

const GIB = 1024;

describe("macosMajor", () => {
  it("reads the major from a version or an OS name", () => {
    expect(macosMajor("27.2.1")).toBe(27);
    expect(macosMajor("macOS 14.5 (Sonoma)")).toBe(14);
    expect(macosMajor(null)).toBeNull();
    expect(macosMajor("macOS")).toBeNull();
  });
});

describe("estimateMetalWorkingSetMib", () => {
  it("before macOS 26: two thirds below 36 GiB, three quarters from there", () => {
    expect(estimateMetalWorkingSetMib(16 * GIB, 15)).toBe(Math.round((16 * GIB * 2) / 3));
    expect(estimateMetalWorkingSetMib(32 * GIB, 14)).toBe(21845);
    expect(estimateMetalWorkingSetMib(36 * GIB, 14)).toBe(27 * GIB);
    expect(estimateMetalWorkingSetMib(64 * GIB, 14)).toBe(48 * GIB);
  });
  it("macOS 26 and up: ~74% / ~78% / ~81% by RAM size, matching the measurements", () => {
    expect(estimateMetalWorkingSetMib(24 * GIB, 26)).toBeCloseTo(17.76 * GIB, -2);
    expect(estimateMetalWorkingSetMib(32 * GIB, 27)).toBe(25559);
    expect(estimateMetalWorkingSetMib(48 * GIB, 26)).toBeCloseTo(37.44 * GIB, -2);
    expect(estimateMetalWorkingSetMib(64 * GIB, 26)).toBeCloseTo(51.84 * GIB, -2);
    expect(estimateMetalWorkingSetMib(96 * GIB, 26)).toBeCloseTo(77.76 * GIB, -2);
  });
  it("without a version it uses the older, smaller rule", () => {
    expect(estimateMetalWorkingSetMib(32 * GIB)).toBe(21845);
    expect(estimateMetalWorkingSetMib(64 * GIB, null)).toBe(48 * GIB);
  });
  it("is 0 for no memory", () => {
    expect(estimateMetalWorkingSetMib(0)).toBe(0);
  });
});

describe("metalBudgetNote", () => {
  it("flags the estimate, names the basis and the override", () => {
    expect(metalBudgetNote("estimate", 27)).toMatch(/Estimate from RAM size and macOS 27.*iogpu\.wired_limit_mb/s);
    expect(metalBudgetNote("estimate", null)).toMatch(/version unknown/);
    expect(metalBudgetNote("listed")).toMatch(/llama\.cpp/);
  });
});

describe("resolveMetalBudget", () => {
  it("prefers what llama.cpp listed", () => {
    expect(resolveMetalBudget({ totalMib: 32 * GIB, listedMib: 21845, wiredLimitMib: 28000 })).toEqual({
      mib: 21845,
      source: "listed",
    });
  });
  it("uses a non-zero iogpu.wired_limit_mb next, capped at the installed RAM", () => {
    expect(resolveMetalBudget({ totalMib: 32 * GIB, wiredLimitMib: 28000 })).toEqual({ mib: 28000, source: "sysctl" });
    expect(resolveMetalBudget({ totalMib: 16 * GIB, wiredLimitMib: 99999 })).toEqual({
      mib: 16 * GIB,
      source: "sysctl",
    });
  });
  it("treats a zero sysctl as the default and falls back to the estimate", () => {
    expect(resolveMetalBudget({ totalMib: 64 * GIB, wiredLimitMib: 0 })).toEqual({ mib: 48 * GIB, source: "estimate" });
    expect(resolveMetalBudget({ totalMib: 32 * GIB, macosMajor: 27 })).toEqual({ mib: 25559, source: "estimate" });
  });
  it("is null without a RAM total", () => {
    expect(resolveMetalBudget({ totalMib: 0 })).toBeNull();
  });
});
