// The web page's own state: the settings it keeps in localStorage, a few DOM
// helpers, and the two redraws every part of the page calls.

import { PARAMS_STOPS, type HfSortField } from "./hfSearch";

export type MemType = "auto" | "vram" | "unified" | "cpu";

interface Prefs {
  repo: string;
  ctx: number;
  gpuName: string;
  /** Total VRAM typed in, GB; null = from the GPU table. */
  vramGb: number | null;
  memType: MemType;
  ramGb: number;
  keepVramGb: number;
  keepRamGb: number;
  query: string;
  sort: HfSortField;
  dir: "asc" | "desc";
  moreDetails: boolean;
  hideNotices: boolean;
  whatIf: boolean;
  whatIfRamGb: number | null;
  whatIfVramGb: number | null;
  /** The Parameters filter's two stops (indexes into PARAMS_STOPS). */
  paramsLo: number;
  paramsHi: number;
  legendOpen: boolean;
  /** Hugging Face username whose profile hardware is used. */
  hfUser: string;
  /** Keys (hwKey) of the profile items left unticked; everything else counts. */
  hfOff: string[];
}

const DEFAULT_PREFS: Prefs = {
  repo: "",
  ctx: 4096,
  gpuName: "",
  vramGb: null,
  memType: "auto",
  ramGb: 16,
  keepVramGb: 1,
  keepRamGb: 4,
  hfUser: "",
  hfOff: [],
  query: "",
  sort: "downloads",
  dir: "desc",
  moreDetails: false,
  hideNotices: false,
  whatIf: false,
  whatIfRamGb: null,
  whatIfVramGb: null,
  paramsLo: 0,
  paramsHi: PARAMS_STOPS.length - 1,
  legendOpen: true,
};
const STORE_KEY = "lt-web-prefs";

function loadPrefs(): Prefs {
  try {
    const raw = localStorage.getItem(STORE_KEY);
    if (raw) return { ...DEFAULT_PREFS, ...(JSON.parse(raw) as Partial<Prefs>) };
  } catch {
    // storage blocked: defaults
  }
  return { ...DEFAULT_PREFS };
}
export function savePrefs() {
  try {
    localStorage.setItem(STORE_KEY, JSON.stringify(prefs));
  } catch {
    // storage blocked: nothing is remembered
  }
}

export const prefs = loadPrefs();

export const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
export const gb = (mib: number) => `${(mib / 1024).toFixed(1)} GB`;

export function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  cls?: string,
  text?: string
): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
}

/* ---------- redrawing ---------- */

// Every part of the page redraws through these two. app.ts (render) and repoView.ts
// (renderRepos) hand them in before init(), so the parts below them can redraw
// without importing them back.
const notYet = () => {
  throw new Error("The page redrew before setRenderers()");
};
export let render: () => void = notYet;
export let renderRepos: () => void = notYet;
export function setRenderers(r: { render: () => void; renderRepos: () => void }) {
  render = r.render;
  renderRepos = r.renderRepos;
}
