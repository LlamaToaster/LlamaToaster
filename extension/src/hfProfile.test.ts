import { describe, expect, it } from "vitest";
import {
  hfRamMib,
  hfVramMib,
  matchHfCard,
  matchHfMaker,
  pageHardware,
  skuCore,
  type HfHardwareItem,
} from "./hfProfile";

const ITEMS: HfHardwareItem[] = [
  { sku: ["GPU", "NVIDIA", "RTX 3090"], mem: 24, num: 2 },
  { sku: ["GPU", "NVIDIA", "RTX 3060"], mem: 12 },
  { sku: ["GPU", "NVIDIA", "RTX 3060 Laptop"], mem: 6 },
  { sku: ["GPU", "AMD", "RX 6600 XT"], mem: 8, isPrimary: true },
  { sku: ["GPU", "AMD", "RX 6600 XT"], mem: 8 },
  { sku: ["Apple Silicon", "-", "Apple M4"], mem: 16 },
];

describe("skuCore", () => {
  it("gives the same core for the profile's name and the browser's name", () => {
    expect(skuCore("RTX 3060")).toBe(skuCore("NVIDIA GeForce RTX 3060"));
    expect(skuCore("RX 6600 XT")).toBe(skuCore("AMD Radeon RX 6600 XT"));
    expect(skuCore("Arc B580")).toBe(skuCore("Intel(R) Arc(TM) B580 Graphics"));
  });
  it("keeps laptop cards apart from desktop cards", () => {
    expect(skuCore("RTX 3060 Laptop")).not.toBe(skuCore("NVIDIA GeForce RTX 3060"));
  });
});

describe("matchHfCard", () => {
  it("finds the user's card by name, and the primary entry when there are several", () => {
    expect(matchHfCard(ITEMS, "NVIDIA GeForce RTX 3060")?.mem).toBe(12);
    expect(matchHfCard(ITEMS, "AMD Radeon RX 6600 XT")?.isPrimary).toBe(true);
  });
  it("skips CPUs and Apple chips, and cards the profile doesn't list", () => {
    expect(matchHfCard(ITEMS, "Apple M4")).toBeNull();
    expect(matchHfCard(ITEMS, "NVIDIA GeForce RTX 4090")).toBeNull();
    expect(matchHfCard(ITEMS, "")).toBeNull();
  });
});

describe("matchHfMaker: the browser hides the model (Firefox)", () => {
  it("takes the maker's primary GPU, or the only one", () => {
    expect(matchHfMaker(ITEMS, "AMD graphics card")?.sku[2]).toBe("RX 6600 XT");
    expect(matchHfMaker(ITEMS.slice(0, 1), "NVIDIA graphics card")?.mem).toBe(24);
  });
  it("does not choose between several, or take another maker's", () => {
    expect(matchHfMaker(ITEMS, "NVIDIA graphics card")).toBeNull();
    expect(matchHfMaker(ITEMS, "Intel graphics card")).toBeNull();
  });
});

describe("hfVramMib", () => {
  it("gives the card's memory in MiB, by its name or, where the browser hides that, by its maker", () => {
    expect(hfVramMib(ITEMS, "NVIDIA GeForce RTX 3060")).toBe(12 * 1024);
    expect(hfVramMib(ITEMS, "AMD graphics card", true)).toBe(8 * 1024);
    expect(hfVramMib(ITEMS, "AMD graphics card")).toBeNull();
    expect(hfVramMib(ITEMS, "NVIDIA GeForce RTX 4090")).toBeNull();
  });
});

describe("hfRamMib", () => {
  const cpu = (mem: number, isPrimary?: boolean): HfHardwareItem => ({
    sku: ["CPU", "AMD", "Ryzen Zen 3 5000 (Ryzen 5)"],
    mem,
    num: 1,
    isPrimary,
  });
  it("reads the RAM picked with the processor, never a card's or a Mac's memory", () => {
    expect(hfRamMib([...ITEMS, cpu(32, true)], false)).toBe(32 * 1024);
    expect(hfRamMib(ITEMS, false)).toBeNull();
  });
  it("reads a Mac's unified memory on Apple silicon", () => {
    expect(hfRamMib([...ITEMS, cpu(32, true)], true)).toBe(16 * 1024);
  });
  it("takes the primary processor, or the size several share, and does not choose otherwise", () => {
    expect(hfRamMib([cpu(64), cpu(32, true)], false)).toBe(32 * 1024);
    expect(hfRamMib([cpu(64), cpu(64)], false)).toBe(64 * 1024);
    expect(hfRamMib([cpu(64), cpu(32)], false)).toBeNull();
  });
});

describe("pageHardware", () => {
  /** A page as far as pageHardware looks: elements with a data-props attribute. */
  const page = (...props: unknown[]) =>
    ({
      querySelectorAll: () =>
        props.map((p) => ({ getAttribute: () => (typeof p === "string" ? p : JSON.stringify(p)) })),
    }) as unknown as ParentNode;
  it("reads the signed-in user's list from the page's own data", () => {
    expect(pageHardware(page({ authLight: { u: { hardwareItems: ITEMS } } }))).toEqual(ITEMS);
  });
  it("never takes another user's list", () => {
    expect(pageHardware(page({ author: { hardwareItems: ITEMS } }, { u: { hardwareItems: ITEMS } }))).toEqual([]);
  });
  it("skips data it can't read, and is empty when nobody is signed in", () => {
    expect(pageHardware(page("{not json", { authLight: { u: { hardwareItems: [null, ITEMS[0]] } } }))).toEqual([
      ITEMS[0],
    ]);
    expect(pageHardware(page({ authLight: {} }, "null"))).toEqual([]);
    expect(pageHardware(page())).toEqual([]);
  });
});
