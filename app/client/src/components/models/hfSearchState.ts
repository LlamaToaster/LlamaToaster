// The current Hugging Face search, kept for as long as the tab lives.

import type { HfFileEntry, HfRepoSearchResult } from "../../types";
import type { HfSortField, SortDir } from "./sortOptions";

export interface HfPage {
  results: HfRepoSearchResult[];
  nextCursor: string | null;
}

// Display page size for the params-filtered results view -- matches HF's own
// raw per-request page size (app/server/src/hf.ts's "top 15"), just applied to
// the filtered list instead of the raw one. See filteredHfResults/
// visibleHfResults/goToNextHfPage in useHfSearch.ts.
export const HF_PAGE_SIZE = 15;

// Session-scoped (not localStorage) -- a search is "current" for as long as
// the tab lives, but stale HF result counts/likes shouldn't linger forever
// across separate visits the way a remembered sweep should.
const HF_SEARCH_STORAGE_KEY = "llamatoaster:hf-search";

interface PersistedHfSearch {
  query: string;
  pages: HfPage[];
  pageIndex: number;
  expandedRepo: string | null;
  filesByRepo: Record<string, HfFileEntry[]>;
  paramsLoIndex: number;
  paramsHiIndex: number;
  sortField: HfSortField;
  sortDir: SortDir;
}

export function loadPersistedHfSearch(): PersistedHfSearch | null {
  try {
    const raw = sessionStorage.getItem(HF_SEARCH_STORAGE_KEY);
    return raw ? (JSON.parse(raw) as PersistedHfSearch) : null;
  } catch {
    return null;
  }
}

export function persistHfSearch(state: PersistedHfSearch): void {
  try {
    sessionStorage.setItem(HF_SEARCH_STORAGE_KEY, JSON.stringify(state));
  } catch {
    /* sessionStorage unavailable -- search just won't survive a refresh */
  }
}
