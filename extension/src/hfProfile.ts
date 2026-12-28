// The card and the RAM size a user picked in their Hugging Face hardware settings.
// Hugging Face puts the signed-in user's list into every page it serves them (the
// data its own header is drawn from), so it is read from the open page: nothing is
// asked or sent. The sizes are what the user gave on Hugging Face, not a measurement.

import { gpuKey } from "./gpuName";

export interface HfHardwareItem {
  /** Kind ("GPU", "CPU" or "Apple Silicon"), maker, model. */
  sku: string[];
  /** GB: a card's own memory, the RAM picked with a processor, or a Mac's unified memory. */
  mem?: number;
  num?: number;
  isPrimary?: boolean;
}

/** A card name reduced to what both lists share: "NVIDIA GeForce RTX 3060" and "RTX 3060" give "rtx 3060". */
export function skuCore(name: string): string {
  return gpuKey(name)
    .replace(/^(geforce|radeon) /, "")
    .replace(/ graphics$/, "");
}

/** The GPU entry on the user's list for this card, the primary one first. Null when none matches. */
export function matchHfCard(items: HfHardwareItem[], gpuName: string): HfHardwareItem | null {
  const want = skuCore(gpuName);
  if (!want) return null;
  const hits = items.filter(
    (i) =>
      Array.isArray(i.sku) &&
      i.sku[0] === "GPU" &&
      typeof i.mem === "number" &&
      i.mem > 0 &&
      skuCore(i.sku[2] ?? "") === want
  );
  return hits.find((i) => i.isPrimary) ?? hits[0] ?? null;
}

/** For a browser that tells the maker but not the model (Firefox): the user's GPU of that maker, when the
 * list leaves no choice: the primary one, or the only one. */
export function matchHfMaker(items: HfHardwareItem[], gpuName: string): HfHardwareItem | null {
  const maker = gpuName.split(" ")[0].toLowerCase();
  const own = items.filter(
    (i) =>
      Array.isArray(i.sku) &&
      i.sku[0] === "GPU" &&
      typeof i.mem === "number" &&
      i.mem > 0 &&
      String(i.sku[1] ?? "").toLowerCase() === maker
  );
  return own.find((i) => i.isPrimary) ?? (new Set(own.map((i) => `${i.sku[2]}|${i.mem}`)).size === 1 ? own[0] : null);
}

/** This card's memory in MiB from the user's list, or null when the list doesn't settle it. */
export function hfVramMib(items: HfHardwareItem[], gpuName: string, modelHidden = false): number | null {
  const hit = modelHidden ? matchHfMaker(items, gpuName) : matchHfCard(items, gpuName);
  return hit ? Math.round((hit.mem ?? 0) * 1024) : null;
}

/** The computer's RAM in MiB from the user's list: the size picked with the processor, or with the Mac on
 * Apple silicon. With several, the primary one, or the size they share; null when that leaves a choice. */
export function hfRamMib(items: HfHardwareItem[], apple: boolean): number | null {
  const own = items.filter(
    (i) =>
      Array.isArray(i.sku) && i.sku[0] === (apple ? "Apple Silicon" : "CPU") && typeof i.mem === "number" && i.mem > 0
  );
  const hit = own.find((i) => i.isPrimary) ?? (new Set(own.map((i) => i.mem)).size === 1 ? own[0] : null);
  return hit ? Math.round((hit.mem ?? 0) * 1024) : null;
}

/** The signed-in user's hardware list from a Hugging Face page; empty when nobody is signed in, the list is empty or the page has none. */
export function pageHardware(page: ParentNode): HfHardwareItem[] {
  for (const el of page.querySelectorAll('[data-props*="hardwareItems"]')) {
    try {
      const props = JSON.parse(el.getAttribute("data-props") ?? "") as {
        authLight?: { u?: { hardwareItems?: unknown } };
      } | null;
      // authLight.u is the visitor. Other parts of a page can describe other users.
      const items = props?.authLight?.u?.hardwareItems;
      if (Array.isArray(items)) return items.filter((i) => i && typeof i === "object") as HfHardwareItem[];
    } catch {
      // Not the JSON expected: try the next one.
    }
  }
  return [];
}
