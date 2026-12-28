import { describe, expect, it } from "vitest";
import { deviceBudget } from "./fit";
import type { MemoryPicture } from "./hardware";
import { DEFAULT_SETTINGS } from "./settings";

const GB = 1024;
const pic = (kind: MemoryPicture["kind"]): MemoryPicture => ({
  kind,
  deviceTotalMib: kind === "unified" ? 21 * GB : 24 * GB,
  deviceFreeMib: kind === "unified" ? 17 * GB : 21 * GB,
  ramTotalMib: 32 * GB,
  ramAvailableMib: 17 * GB,
  vramUnknown: false,
  measured: true,
});

describe("deviceBudget: Keep free in RAM", () => {
  const s = {
    ...DEFAULT_SETTINGS,
    marginMode: "preset" as const,
    marginMib: 2 * GB,
    ramMarginMode: "preset" as const,
    ramMarginMib: 6 * GB,
  };

  it("on unified memory, the one lever (the GPU's) keeps the same amount free of the whole pool", () => {
    const b = deviceBudget(pic("unified"), s);
    expect(b.marginMib).toBe(2 * GB);
    expect(b.ramMarginMib).toBe(2 * GB);
  });

  it("unified memory fills the whole pool less what is kept free, as VRAM does (0 kept free = no reduction)", () => {
    const b = deviceBudget(pic("unified"), { ...s, marginMib: 0 });
    expect(b.freeMib).toBe(21 * GB);
    expect(b.marginMib).toBe(0);
  });

  it("with its own VRAM, RAM keeps its own lever", () => {
    const b = deviceBudget(pic("vram"), s);
    expect(b.marginMib).toBe(2 * GB);
    expect(b.ramMarginMib).toBe(6 * GB);
  });
});
