// What content.ts reads from Hugging Face's own page: the repo in the address, the
// GGUF quant chips of the "Hardware compatibility" box, and what each chip says.
// Hugging Face changes its markup without notice, and this is the code that breaks
// when it does. hfPage.test.ts runs it on saved copies of the box
// (src/__fixtures__/hf-pages, refreshed by `npm run capture-hf-pages`).

import { HF_AUX_LABELS, hfAuxRole } from "../../shared/hfAuxFiles";

/** Hugging Face's dark theme puts a "dark" class on <html>. */
export function pageIsDark(doc: Document): boolean {
  return doc.documentElement.classList.contains("dark");
}

// First path parts that are Hugging Face's own pages, not a user or organisation.
const RESERVED = new Set([
  "models",
  "datasets",
  "spaces",
  "docs",
  "blog",
  "settings",
  "organizations",
  "papers",
  "collections",
  "join",
  "login",
  "pricing",
  "enterprise",
  "learn",
  "tasks",
  "api",
]);

/** "owner/name" on a model repo's main page, else null. */
export function repoFromPath(pathname: string): string | null {
  const m = /^\/([^/]+)\/([^/]+)\/?$/.exec(pathname);
  if (!m) return null;
  return RESERVED.has(m[1]) ? null : `${m[1]}/${m[2]}`;
}

const GGUF_ROW = 'div[class*="group/gguf"]';

/** The quant chips to mark: those Hugging Face shows (not inside an inert copy), without
 * badged files that are clearly not a model by themselves (mayBeModel). */
export function findChipButtons(root: ParentNode): HTMLElement[] {
  return [...root.querySelectorAll<HTMLElement>(`${GGUF_ROW} button`)]
    .filter((b) => !b.closest("[inert]") && b.querySelector("span"))
    .filter((b, _, all) => !hfBadge(b) || mayBeModel(b, all));
}

/** Hugging Face tags chips of files that are not a model by themselves with a
 * badge span before the quant name (<span>MTP</span> BF16 855 MB, also DFLASH
 * and DSPARK): an MTP head or a draft model, not the BF16 model. They are left
 * alone, so only Hugging Face's own tooltip shows on them. It goes by the file's
 * name, so whole models named "…-MTP-Q4_K_M" have the badge too (mayBeModel). */
const AUX_BADGES = new Set([...HF_AUX_LABELS, "mmproj", "imatrix"].map((l) => l.toLowerCase()));
export function hfBadge(btn: HTMLElement): HTMLSpanElement | null {
  return (
    [...btn.querySelectorAll<HTMLSpanElement>("span:not(.lt-badge)")].find((s) =>
      AUX_BADGES.has((s.textContent ?? "").trim().toLowerCase())
    ) ?? null
  );
}

/** A badged chip as big as the models beside it: its header is read to tell.
 * Hugging Face's own size test (hfAuxFiles.ts hfAuxRole): against the largest
 * model of the same bit level, else the smallest one. */
function mayBeModel(btn: HTMLElement, all: HTMLElement[]): boolean {
  const plain = all.filter((b) => !hfBadge(b));
  const sizes = (l: HTMLElement[]) => l.map(chipGb).filter((n): n is number => n != null);
  const level = sizes(plain.filter((b) => b.parentElement === btn.parentElement));
  const others = sizes(plain);
  const gb = chipGb(btn);
  if (gb == null || !others.length) return false;
  return hfAuxRole(gb, level.length ? Math.max(...level) : Math.min(...others)) !== "standalone";
}

/** The size Hugging Face prints on the chip, in GB (1e9). */
export function chipGb(btn: HTMLElement): number | null {
  // One span at a time: the chip's text as a whole reads "F16165 GB".
  const size = /^\s*(\d+(?:\.\d+)?)\s*(KB|MB|GB|TB)\s*$/i;
  const m = [...btn.querySelectorAll("span")].map((el) => size.exec(el.textContent ?? "")).find((x) => x != null);
  if (!m) return null;
  return Number(m[1]) * ({ kb: 1e-6, mb: 1e-3, gb: 1, tb: 1e3 } as Record<string, number>)[m[2].toLowerCase()];
}

/** The quant name on the chip ("Q4_K_M"), without Hugging Face's badge or our own spans. */
export function chipLabel(btn: HTMLElement): string {
  const badge = hfBadge(btn);
  return (
    [...btn.querySelectorAll("span:not(.lt-mark):not(.lt-badge)")].find((s) => s !== badge)?.textContent ?? ""
  ).trim();
}

/** The GGUF box around a chip, and its heading row ("Hardware compatibility" + log in / your hardware). */
export function hardwareHead(chipButton: HTMLElement): { box: HTMLElement; head: HTMLElement | null } | null {
  const grid = chipButton.closest(GGUF_ROW)?.parentElement;
  const box = grid?.parentElement;
  if (!grid || !box) return null;
  const head =
    [...box.children].find((el): el is HTMLElement => el !== grid && el instanceof HTMLElement && !el.contains(grid)) ??
    null;
  return { box, head };
}
