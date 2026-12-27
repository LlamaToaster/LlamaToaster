import { describe, expect, it } from "vitest";
import { rollStep, rollToward } from "./ctxTween";
import { ctxLabel } from "./ctxSlider";

describe("context value roll", () => {
  it("shows whole numbers only on the way", () => {
    expect(rollStep(5000)).toBe(5 * 1024); // "5k", not "4.88k"
    expect(rollStep(40000)).toBe(39 * 1024);
    expect(rollStep(200000)).toBe(195 * 1024);
    expect(rollStep(1_030_000)).toBe(1_048_576); // "1M", never "1006k"
    expect(rollStep(3_000_000)).toBe(3 * 1_048_576); // "3M", not "2.86M"
    expect(rollStep(300)).toBe(1024); // never "0k"
    for (let c = 1024; c < 10_485_760; c *= 1.07) expect(ctxLabel(rollStep(c))).not.toContain(".");
  });

  it("closes the gap smoothly and lands exactly on the target", () => {
    let cur = Math.log2(4096);
    const target = Math.log2(1048576);
    const seen: number[] = [];
    for (let t = 0; t < 60 && cur !== target; t++) seen.push((cur = rollToward(cur, target, 16)));
    expect(cur).toBe(target);
    // Monotonic, never past the target, and done within half a second.
    for (let i = 1; i < seen.length; i++) expect(seen[i]).toBeGreaterThanOrEqual(seen[i - 1]);
    expect(seen.every((v) => v <= target)).toBe(true);
    expect(seen.length * 16).toBeLessThan(500);
  });

  it("never steps away from the target, even on a negative frame time", () => {
    expect(rollToward(12, 20, -5)).toBe(12);
  });

  it("rolls down as well as up", () => {
    expect(rollToward(20, 12, 16)).toBeLessThan(20);
    expect(rollToward(20, 12, 16)).toBeGreaterThan(12);
  });
});

import { rollToward as rt2, TAU_SETTLED } from "./ctxTween";
import { test as t2, expect as e2 } from "vitest";
t2("a settled handle rolls faster than a moving one", () => {
  e2(Math.abs(rt2(0, 10, 16, TAU_SETTLED) - 10)).toBeLessThan(Math.abs(rt2(0, 10, 16) - 10));
});
