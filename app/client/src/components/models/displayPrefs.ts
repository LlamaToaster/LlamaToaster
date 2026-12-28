// What the Models page remembers per browser: open sections, filters and sorting.

import { PARAMS_STOPS } from "../ParamsRangeSlider";
import { HF_SORT_OPTIONS, type HfSortField, SORT_OPTIONS, type SortDir, type SortField } from "./sortOptions";

// Remembers the manual-add panel's collapsed/expanded state across visits --
// defaults to collapsed (the common case is browsing/downloading from
// Hugging Face, not hand-entering a model).
const MANUAL_ADD_OPEN_KEY = "llamatoaster:models-manual-add-open";

export function loadManualAddOpen(): boolean {
  try {
    return localStorage.getItem(MANUAL_ADD_OPEN_KEY) === "1";
  } catch {
    return false;
  }
}

export function persistManualAddOpen(open: boolean): void {
  try {
    localStorage.setItem(MANUAL_ADD_OPEN_KEY, open ? "1" : "0");
  } catch {
    /* localStorage unavailable -- state just won't survive a refresh */
  }
}

// Which worker sections, and which model groups within them, the user has
// expanded -- everything starts collapsed, and what's open is purely a
// per-browser display preference, kept in localStorage (not sessionStorage)
// so it survives across visits on the same machine.
export const OPEN_WORKER_SECTIONS_KEY = "llamatoaster:models-open-worker-ids";
// Entries are openGroupKey() values -- the same model can sit under several
// workers' sections at once, each expanded independently.
export const OPEN_MODEL_GROUPS_KEY = "llamatoaster:models-open-group-keys";

export function loadStringList(key: string): string[] {
  try {
    const raw = localStorage.getItem(key);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed.filter((v): v is string => typeof v === "string") : [];
  } catch {
    return [];
  }
}

export function persistStringList(key: string, ids: string[]): void {
  try {
    localStorage.setItem(key, JSON.stringify(ids));
  } catch {
    /* localStorage unavailable -- open/collapsed state just won't survive a refresh */
  }
}

// Filter/sort choices for both the "My models" list and the HF search
// controls, remembered per browser like the open/collapsed state above.
// Separate from HF_SEARCH_STORAGE_KEY's session-scoped blob below: that one
// also carries fetched results (which go stale), these are pure preferences.
// A live session blob still wins for the HF controls, since its cached pages
// were fetched under exactly those settings.
const DISPLAY_PREFS_KEY = "llamatoaster:models-display-prefs";

export interface DisplayPrefs {
  authorFilter: string;
  familyFilter: string;
  paramsLoIndex: number;
  paramsHiIndex: number;
  sortField: SortField;
  sortDir: SortDir;
  hfParamsLoIndex: number;
  hfParamsHiIndex: number;
  hfSortField: HfSortField;
  hfSortDir: SortDir;
}

// Field-by-field so a value stored by an older build (renamed sort option,
// PARAMS_STOPS changed length) falls back to its default instead of feeding
// the UI something it can't render.
export function loadDisplayPrefs(): DisplayPrefs {
  let stored: Record<string, unknown> = {};
  try {
    const parsed: unknown = JSON.parse(localStorage.getItem(DISPLAY_PREFS_KEY) ?? "{}");
    if (parsed && typeof parsed === "object") stored = parsed as Record<string, unknown>;
  } catch {
    /* unavailable or corrupt -- defaults below */
  }
  const lastStop = PARAMS_STOPS.length - 1;
  const str = (v: unknown) => (typeof v === "string" ? v : "");
  const idx = (v: unknown, def: number) =>
    typeof v === "number" && Number.isInteger(v) && v >= 0 && v <= lastStop ? v : def;
  const oneOf = <T extends string>(v: unknown, allowed: readonly T[], def: T): T =>
    allowed.includes(v as T) ? (v as T) : def;
  const range = (loV: unknown, hiV: unknown): [number, number] => {
    const lo = idx(loV, 0);
    const hi = idx(hiV, lastStop);
    return lo <= hi ? [lo, hi] : [0, lastStop];
  };
  const dirs: SortDir[] = ["asc", "desc"];
  const [paramsLoIndex, paramsHiIndex] = range(stored.paramsLoIndex, stored.paramsHiIndex);
  const [hfParamsLoIndex, hfParamsHiIndex] = range(stored.hfParamsLoIndex, stored.hfParamsHiIndex);
  return {
    authorFilter: str(stored.authorFilter),
    familyFilter: str(stored.familyFilter),
    paramsLoIndex,
    paramsHiIndex,
    sortField: oneOf(
      stored.sortField,
      SORT_OPTIONS.map((o) => o.value),
      "created"
    ),
    sortDir: oneOf(stored.sortDir, dirs, "desc"),
    hfParamsLoIndex,
    hfParamsHiIndex,
    hfSortField: oneOf(
      stored.hfSortField,
      HF_SORT_OPTIONS.map((o) => o.value),
      "relevance"
    ),
    hfSortDir: oneOf(stored.hfSortDir, dirs, "desc"),
  };
}

export function persistDisplayPrefs(prefs: DisplayPrefs): void {
  try {
    localStorage.setItem(DISPLAY_PREFS_KEY, JSON.stringify(prefs));
  } catch {
    /* localStorage unavailable -- preferences just won't survive a refresh */
  }
}
