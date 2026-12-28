// @vitest-environment jsdom
// hfPage.ts on saved copies of Hugging Face's "Hardware compatibility" box
// (src/__fixtures__/hf-pages; `npm run capture-hf-pages` saves them again).
// Refresh them when Hugging Face may have changed its page: a failure here
// means content.ts would no longer find or read the chips.

import { beforeEach, describe, expect, it } from "vitest";
import { chipGb, chipLabel, findChipButtons, hardwareHead, hfBadge, pageIsDark, repoFromPath } from "./hfPage";
import qwen from "./__fixtures__/hf-pages/unsloth__Qwen3-8B-GGUF.html?raw";
import gemma from "./__fixtures__/hf-pages/unsloth__gemma-4-E4B-it-GGUF.html?raw";
import drafts from "./__fixtures__/hf-pages/z-lab__Qwen3.8-27B-DFlash2-GGUF.html?raw";

const PAGES = {
  qwen: { repo: "unsloth/Qwen3-8B-GGUF", html: qwen },
  gemma: { repo: "unsloth/gemma-4-E4B-it-GGUF", html: gemma },
  drafts: { repo: "z-lab/Qwen3.8-27B-DFlash2-GGUF", html: drafts },
};

function load(page: keyof typeof PAGES) {
  document.body.innerHTML = PAGES[page].html;
}

/** Every chip in the box, as Hugging Face shows it, before findChipButtons leaves any out. */
const allChips = () => [...document.querySelectorAll<HTMLElement>('div[class*="group/gguf"] button')];
const chipByText = (text: string) => allChips().find((b) => b.textContent!.replace(/\s+/g, " ").trim() === text)!;
const read = (chips: HTMLElement[]) => chips.map((b) => `${chipLabel(b)} ${chipGb(b)}`);

beforeEach(() => {
  document.body.innerHTML = "";
  document.documentElement.className = "";
});

describe("every saved page", () => {
  for (const page of Object.keys(PAGES) as (keyof typeof PAGES)[]) {
    it(`${PAGES[page].repo}: each chip has a quant name, a size and the box's heading`, () => {
      load(page);
      const chips = allChips();
      expect(chips.length).toBeGreaterThan(0);
      const box = document.body.firstElementChild;
      for (const b of chips) {
        expect(chipLabel(b)).toMatch(/^[A-Z0-9]+(?:[_-][A-Z0-9]+)*$/i);
        expect(chipGb(b)).toBeGreaterThan(0);
        // The toaster goes in the heading row, the notice at the end of the box.
        const where = hardwareHead(b)!;
        expect(where.box).toBe(box);
        expect(where.head?.textContent).toContain("Hardware compatibility");
        expect(where.head?.contains(b)).toBe(false);
      }
    });
  }
});

describe("findChipButtons", () => {
  it("takes every chip of a repo of models", () => {
    load("qwen");
    const chips = findChipButtons(document);
    expect(chips).toEqual(allChips());
    expect(chips).toHaveLength(25);
    expect(read(chips).slice(0, 3)).toEqual(["UD-IQ1_S 2.28", "UD-IQ1_M 2.4", "UD-IQ2_XXS 2.61"]);
    expect(read(chips)).toContain("Q4_K_M 5.03");
    expect(read(chips).at(-1)).toBe("BF16 16.4");
  });

  it("leaves out chips with Hugging Face's MTP badge that are far smaller than the models", () => {
    load("gemma");
    expect(allChips().filter((b) => hfBadge(b))).toHaveLength(3);
    const chips = findChipButtons(document);
    expect(chips).toHaveLength(21);
    expect(chips.some((b) => hfBadge(b))).toBe(false);
    expect(read(chips)).toContain("Q8_0 8.19");
    expect(read(chips)).toContain("BF16 15.1");
  });

  it("keeps a badged chip as big as the models of its bit level: it may be a whole model", () => {
    load("gemma");
    const mtp = chipByText("MTP BF16 172 MB");
    const size = [...mtp.querySelectorAll("span")].find((s) => s.textContent === "172 MB")!;
    // Against BF16 15.1 GB, Hugging Face's own thresholds: under 30% is a part, 30% and up may be a model.
    size.textContent = "4 GB";
    expect(findChipButtons(document)).not.toContain(mtp);
    size.textContent = "5 GB";
    expect(findChipButtons(document)).toContain(mtp);
    size.textContent = "15 GB";
    expect(findChipButtons(document)).toContain(mtp);
  });

  it("measures a badged chip against the largest model of its own bit level", () => {
    load("gemma");
    const mtp = chipByText("MTP Q8_0 98.7 MB");
    const size = [...mtp.querySelectorAll("span")].find((s) => s.textContent === "98.7 MB")!;
    // The 8-bit row's largest model is UD-Q8_K_XL 8.71 GB: 2 GB is 23% of it, 3 GB 34%
    // (against the whole repo's largest, BF16 15.1 GB, both would be parts; against its smallest, both models).
    size.textContent = "2 GB";
    expect(findChipButtons(document)).not.toContain(mtp);
    size.textContent = "3 GB";
    expect(findChipButtons(document)).toContain(mtp);
  });

  it("measures a badged chip against the smallest model when its own bit level has none", () => {
    load("gemma");
    const mtp = chipByText("MTP BF16 172 MB");
    [...mtp.querySelectorAll("span")].find((s) => s.textContent === "172 MB")!.textContent = "2 GB";
    // 2 GB is 13% of BF16 15.1 GB beside it...
    expect(findChipButtons(document)).not.toContain(mtp);
    // ...and 56% of the smallest model (UD-IQ2_M 3.55 GB) once the row has no plain chip.
    chipByText("BF16 15.1 GB").remove();
    expect(findChipButtons(document)).toContain(mtp);
  });

  it("takes the chips of a repo of drafts only: Hugging Face badges none of them", () => {
    load("drafts");
    const chips = findChipButtons(document);
    expect(read(chips)).toEqual(["Q4_K_M 1.14", "Q8_0 2.06", "BF16 3.86"]);
    expect(chips.map(hfBadge)).toEqual([null, null, null]);
  });

  it("takes no chip when every one carries a badge: there is no model to measure them against", () => {
    load("drafts");
    for (const b of allChips()) b.prepend(Object.assign(document.createElement("span"), { textContent: "DFLASH" }));
    expect(findChipButtons(document)).toEqual([]);
  });

  it("skips chips inside an inert part of the page and buttons with no text spans", () => {
    load("drafts");
    chipByText("BF16 3.86 GB").closest('div[class*="group/gguf"]')!.setAttribute("inert", "");
    chipByText("Q8_0 2.06 GB").parentElement!.append(
      Object.assign(document.createElement("button"), { textContent: "Show more" })
    );
    expect(read(findChipButtons(document))).toEqual(["Q4_K_M 1.14", "Q8_0 2.06"]);
  });

  it("finds nothing outside a GGUF box", () => {
    document.body.innerHTML = "<div><button><span>Q4_K_M</span> <span>4.9 GB</span></button></div>";
    expect(findChipButtons(document)).toEqual([]);
    expect(hardwareHead(document.querySelector("button")!)).toBeNull();
  });
});

describe("reading a chip", () => {
  it("reads the quant under Hugging Face's badge, not the badge", () => {
    load("gemma");
    const mtp = chipByText("MTP Q8_0 98.7 MB");
    expect(hfBadge(mtp)?.textContent).toBe("MTP");
    expect(chipLabel(mtp)).toBe("Q8_0");
    expect(chipGb(mtp)).toBeCloseTo(0.0987, 6);
  });

  it("still reads the same once content.ts has put its own mark and badge on the chip", () => {
    load("drafts");
    const b = chipByText("Q4_K_M 1.14 GB");
    // As renderChip and badgeChip do: our spans go first, with words a Hugging Face badge could have.
    b.prepend(Object.assign(document.createElement("span"), { className: "lt-mark", textContent: "⏳" }));
    b.prepend(Object.assign(document.createElement("span"), { className: "lt-badge", textContent: "DFLASH" }));
    expect(chipLabel(b)).toBe("Q4_K_M");
    expect(chipGb(b)).toBe(1.14);
    expect(hfBadge(b)).toBeNull();
    expect(findChipButtons(document)).toContain(b);
  });

  it("turns every unit Hugging Face prints into GB", () => {
    const chip = (size: string) =>
      Object.assign(document.createElement("button"), { innerHTML: `<span>Q4_0</span> <span>${size}</span>` });
    expect(chipGb(chip("512 KB"))).toBeCloseTo(0.000512, 9);
    expect(chipGb(chip("855 MB"))).toBeCloseTo(0.855, 9);
    expect(chipGb(chip("16.4 GB"))).toBe(16.4);
    expect(chipGb(chip("1.2 TB"))).toBe(1200);
    expect(chipGb(chip("big"))).toBeNull();
  });
});

describe("repoFromPath", () => {
  it("reads owner/name on a repo's main page only", () => {
    expect(repoFromPath("/unsloth/Qwen3-8B-GGUF")).toBe("unsloth/Qwen3-8B-GGUF");
    expect(repoFromPath("/unsloth/Qwen3-8B-GGUF/")).toBe("unsloth/Qwen3-8B-GGUF");
    expect(repoFromPath("/unsloth/Qwen3-8B-GGUF/tree/main")).toBeNull();
    expect(repoFromPath("/unsloth")).toBeNull();
    expect(repoFromPath("/")).toBeNull();
  });

  it("leaves out Hugging Face's own pages", () => {
    for (const path of [
      "/models/trending",
      "/datasets/foo",
      "/spaces/foo",
      "/docs/hub",
      "/settings/tokens",
      "/api/models",
    ])
      expect(repoFromPath(path)).toBeNull();
  });
});

it("pageIsDark follows Hugging Face's dark class on <html>", () => {
  expect(pageIsDark(document)).toBe(false);
  document.documentElement.classList.add("dark");
  expect(pageIsDark(document)).toBe(true);
});
