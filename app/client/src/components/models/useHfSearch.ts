// The Hugging Face search on the Models page: the query, the pages fetched so
// far, the filter and sorting over them, and which repo is open.

import { type FormEvent, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../../api/client";
import type { HfFileEntry, HfRepoSearchResult } from "../../types";
import { paramsBFromText } from "../../utils";
import { paramsInRange } from "../ParamsRangeSlider";
import type { DisplayPrefs } from "./displayPrefs";
import { HF_PAGE_SIZE, type HfPage, loadPersistedHfSearch, persistHfSearch } from "./hfSearchState";
import { HF_SORT_SERVER_FIELD, type HfSortField, type SortDir } from "./sortOptions";

export type HfSearch = ReturnType<typeof useHfSearch>;

export function useHfSearch(initialPrefs: DisplayPrefs) {
  const [hfQuery, setHfQuery] = useState(() => loadPersistedHfSearch()?.query ?? "");
  // hfPages holds every raw HF search page fetched so far (each with its own
  // nextCursor), purely as a fetch cache -- it is NOT what's displayed.
  // hfPageIndex instead indexes into the FILTERED, flattened, re-chunked view
  // built below (filteredHfResults/visibleHfResults): "Prev" just moves the
  // index back (already-fetched raw pages are re-sliced, never refetched);
  // "Next" (goToNextHfPage) fetches more raw pages on demand, via HF's
  // forward-only opaque cursor (app/server/src/hf.ts), until the filtered buffer
  // covers the next display page or the cursor runs out.
  const [hfPages, setHfPages] = useState<HfPage[]>(() => loadPersistedHfSearch()?.pages ?? []);
  const [hfPageIndex, setHfPageIndex] = useState(() => loadPersistedHfSearch()?.pageIndex ?? 0);
  // Monotonic "search world" counter. Any change that invalidates already-fetched
  // HF pages -- a fresh query/sort (runFreshHfSearch) or a params-filter change
  // that re-chunks the filtered buffer -- bumps it. Every async fetch/fill path
  // captures it before awaiting and refuses to commit its (now stale) result
  // afterwards, so a slow in-flight pagination can never overwrite a newer
  // search's pages or advance the page index past what the current filter
  // actually matches (the "empty page" bug). See ensurePageFilled,
  // goToNextHfPage and runFreshHfSearch.
  const hfSearchEpochRef = useRef(0);
  const bumpHfSearchEpoch = () => {
    hfSearchEpochRef.current += 1;
  };
  // Count of user-triggered HF operations (fresh search / Next-page fill) still
  // in flight. Only the LAST one to finish clears the `searching` flag -- if a
  // superseded request drew its finally-run first, it mustn't re-enable the Next
  // button while a newer search is still placing its page-0: a Next clicked into
  // that gap would build on the half-replaced pages the epoch guard hasn't seen
  // yet. With Next kept disabled for the whole overlap, fills can only ever
  // start from a stable, current search world.
  const hfBusyRef = useRef(0);
  const [expandedRepo, setExpandedRepo] = useState<string | null>(() => loadPersistedHfSearch()?.expandedRepo ?? null);
  const [filesByRepo, setFilesByRepo] = useState<Record<string, HfFileEntry[]>>(
    () => loadPersistedHfSearch()?.filesByRepo ?? {}
  );
  const [hfMsg, setHfMsg] = useState("");
  const [searching, setSearching] = useState(false);

  const [hfParamsLoIndex, setHfParamsLoIndex] = useState(
    () => loadPersistedHfSearch()?.paramsLoIndex ?? initialPrefs.hfParamsLoIndex
  );
  const [hfParamsHiIndex, setHfParamsHiIndex] = useState(
    () => loadPersistedHfSearch()?.paramsHiIndex ?? initialPrefs.hfParamsHiIndex
  );
  const [hfSortField, setHfSortField] = useState<HfSortField>(
    () => loadPersistedHfSearch()?.sortField ?? initialPrefs.hfSortField
  );
  const [hfSortDir, setHfSortDir] = useState<SortDir>(() => loadPersistedHfSearch()?.sortDir ?? initialPrefs.hfSortDir);

  // Sort is applied server-side now (app/server/src/hf.ts) -- params filtering
  // stays client-side (HF's search API has no equivalent). Pages are built
  // FROM the filtered results, not the other way around: every fetched raw
  // HF page (hfPages) is flattened and filtered first, then re-chunked into
  // display pages of HF_PAGE_SIZE -- so a display page the user actually
  // navigates to always holds only matches, never a raw page's worth of
  // results that then turn out empty once filtered. goToNextHfPage below is
  // what keeps this buffer topped up as the user pages forward.
  const filteredHfResults = useMemo(
    () =>
      hfPages
        .flatMap((p) => p.results)
        .filter((r) => paramsInRange(paramsBFromText(r.id), hfParamsLoIndex, hfParamsHiIndex)),
    [hfPages, hfParamsLoIndex, hfParamsHiIndex]
  );
  const visibleHfResults = useMemo(
    () => filteredHfResults.slice(hfPageIndex * HF_PAGE_SIZE, (hfPageIndex + 1) * HF_PAGE_SIZE),
    [filteredHfResults, hfPageIndex]
  );
  // Whether Next could land on *something* -- either the filtered buffer
  // already holds enough for another page, or there's an unfetched raw
  // cursor that might. Shared by the Next button's disabled state and the
  // "no results" message, so that message never tells the user to "try
  // Next" when Next is actually a dead end.
  const hasMoreHfPages =
    filteredHfResults.length > (hfPageIndex + 1) * HF_PAGE_SIZE || !!hfPages[hfPages.length - 1]?.nextCursor;
  // Highest index the currently-filtered buffer can actually back a full page
  // with -- a hard floor against structurally-empty pages. hfPageIndex only
  // ever advances to a position the fill logic proved non-empty, but stale
  // sessionStorage restores and the narrow window between a filter change and
  // an in-flight commit could still point past the data; clamping here makes an
  // empty display page impossible regardless of how the index got there.
  const maxHfPageIndex = Math.max(0, Math.ceil(filteredHfResults.length / HF_PAGE_SIZE) - 1);

  useEffect(() => {
    setHfPageIndex((i) => Math.min(i, maxHfPageIndex));
  }, [maxHfPageIndex]);

  // Shows a default "top 15" HF listing on first load instead of leaving the
  // section blank until the user types something -- but only when there's
  // nothing already restored from sessionStorage (a real prior search, or
  // this same default listing from earlier in the tab's life), so revisiting
  // the page mid-session doesn't stomp on what the user was looking at.
  useEffect(() => {
    if (hfPages.length === 0) void handleSearch();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    persistHfSearch({
      query: hfQuery,
      pages: hfPages,
      pageIndex: hfPageIndex,
      expandedRepo,
      filesByRepo,
      paramsLoIndex: hfParamsLoIndex,
      paramsHiIndex: hfParamsHiIndex,
      sortField: hfSortField,
      sortDir: hfSortDir,
    });
  }, [
    hfQuery,
    hfPages,
    hfPageIndex,
    expandedRepo,
    filesByRepo,
    hfParamsLoIndex,
    hfParamsHiIndex,
    hfSortField,
    hfSortDir,
  ]);

  // Fetches page 0 fresh and replaces hfPages wholesale -- shared by the
  // search form's submit, and by the sort field/direction controls (which
  // must restart from page 0 since previously-cached pages are in the wrong
  // order once the sort changes). Takes field/dir as explicit params rather
  // than reading hfSortField/hfSortDir off state so a control's own onChange
  // can pass its *new* value without waiting a render for state to catch up.
  async function runFreshHfSearch(field: HfSortField, dir: SortDir) {
    // This replaces the entire search world -- any ensurePageFilled/Next fill
    // still in flight belongs to the old one and must not commit afterwards.
    bumpHfSearchEpoch();
    const epoch = hfSearchEpochRef.current;
    hfBusyRef.current += 1;
    setHfMsg("");
    setExpandedRepo(null);
    setSearching(true);
    try {
      const { results, nextCursor } = await api.searchHf({
        q: hfQuery,
        sort: HF_SORT_SERVER_FIELD[field],
        direction: field === "relevance" ? undefined : dir === "asc" ? 1 : -1,
      });
      // A newer query/sort/filter took over while we were fetching -- don't
      // stomp on its pages with this stale result.
      if (hfSearchEpochRef.current !== epoch) return;
      setHfPages([{ results, nextCursor }]);
      setHfPageIndex(0);
      if (!results.length) setHfMsg("No repos found.");
    } catch (err) {
      if (hfSearchEpochRef.current !== epoch) return;
      setHfMsg(`Search error: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      hfBusyRef.current -= 1;
      if (hfBusyRef.current <= 0) setSearching(false);
    }
  }

  // query may be empty (that's the default "top 15 by downloads" listing
  // shown before the user types anything). e is undefined when triggered
  // programmatically (on mount) rather than from the form's onSubmit.
  async function handleSearch(e?: FormEvent) {
    e?.preventDefault();
    await runFreshHfSearch(hfSortField, hfSortDir);
  }

  // Safety cap on how many raw HF pages one fill attempt will fetch through
  // -- a filter that matches almost nothing in the whole result set should
  // eventually give up rather than hammering HF's API in a loop.
  const MAX_AUTO_FETCH_PAGES = 8;
  // Where the cap last stopped a fill. The effect below re-runs on the pages
  // its own fill added, and without this it would start a new fill of eight
  // each time, right through to the end of HF's results. The listing is told
  // by its first page, which a fresh search replaces and a fill keeps.
  const cappedFillRef = useRef<{ listing: HfPage; index: number; lo: number; hi: number } | null>(null);
  const markFillCapped = (pages: HfPage[], index: number) => {
    cappedFillRef.current = { listing: pages[0], index, lo: hfParamsLoIndex, hi: hfParamsHiIndex };
  };
  const isFillCapped = () => {
    const at = cappedFillRef.current;
    return (
      at !== null &&
      at.listing === hfPages[0] &&
      at.index === hfPageIndex &&
      at.lo === hfParamsLoIndex &&
      at.hi === hfParamsHiIndex
    );
  };

  // Fetches further raw HF pages (via the last page's cursor) until the
  // filtered buffer covers a FULL display page at targetIndex, or the cursor
  // runs out, or the fetch cap is hit. This is what actually "groups items
  // onto pages according to the filter": a display page is built FROM the
  // filtered set (filteredHfResults above), so as long as this keeps that
  // set topped up, a page can only ever be non-full at the true end of the
  // results, never because a raw HF page happened to filter down to nothing.
  //
  // `epoch` is the search world the caller started under; if it moves on
  // mid-loop (fresh query/sort, or a filter change), the remaining fetches are
  // abandoned -- they'd only be discarded by the caller's epoch guard anyway --
  // so no more HF API calls are spent on a result set nobody is viewing.
  //
  // Called from two places: goToNextHfPage (targeting the page it's about
  // to advance to, or the current one while that is short) and the effect
  // below (targeting whatever page is *already* current -- covers landing on
  // an under-filled page without any Next click at all, e.g. right after a
  // fresh search or a filter change, which is exactly the "empty page" bug
  // this whole redesign exists to fix).
  async function ensurePageFilled(
    targetIndex: number,
    epoch: number
  ): Promise<{ pages: HfPage[]; filteredCount: number; capped: boolean }> {
    let pages = hfPages;
    const filterFn = (r: HfRepoSearchResult) => paramsInRange(paramsBFromText(r.id), hfParamsLoIndex, hfParamsHiIndex);
    let filteredCount = pages.flatMap((p) => p.results).filter(filterFn).length;
    const needed = (targetIndex + 1) * HF_PAGE_SIZE;
    let attempts = 0;
    while (filteredCount < needed && pages[pages.length - 1]?.nextCursor && attempts < MAX_AUTO_FETCH_PAGES) {
      if (epoch !== hfSearchEpochRef.current) break;
      const cursor = pages[pages.length - 1].nextCursor!;
      const { results, nextCursor } = await api.searchHf({
        q: hfQuery,
        sort: HF_SORT_SERVER_FIELD[hfSortField],
        direction: hfSortField === "relevance" ? undefined : hfSortDir === "asc" ? 1 : -1,
        cursor,
      });
      pages = [...pages, { results, nextCursor }];
      filteredCount = pages.flatMap((p) => p.results).filter(filterFn).length;
      attempts++;
    }
    // True only when the MAX_AUTO_FETCH_PAGES cap stopped the loop with the
    // cursor still live (vs. the cursor genuinely running out) -- lets callers
    // distinguish "there is genuinely nothing further" from "didn't dig far
    // enough yet, keep clicking Next".
    const capped = attempts >= MAX_AUTO_FETCH_PAGES && filteredCount < needed && !!pages[pages.length - 1]?.nextCursor;
    return { pages, filteredCount, capped };
  }

  async function goToNextHfPage() {
    setHfMsg("");
    setSearching(true);
    hfBusyRef.current += 1;
    const fromIndex = hfPageIndex;
    const epoch = hfSearchEpochRef.current;
    // A page the cap left short is topped up first: what is found next belongs
    // on it, and moving on at once would skip past those results.
    const isFull = filteredHfResults.length >= (fromIndex + 1) * HF_PAGE_SIZE;
    const targetIndex = isFull ? fromIndex + 1 : fromIndex;
    try {
      const { pages, filteredCount, capped } = await ensurePageFilled(targetIndex, epoch);
      // The query/sort/filter changed while the fill was fetching -- these
      // pages belong to an old search world. Drop them rather than overwriting
      // newer state (which could also advance the index past what the new,
      // narrower filter matches, landing on a fully empty page).
      if (hfSearchEpochRef.current !== epoch) return;
      if (pages !== hfPages) setHfPages(pages);
      // This page has had its eight; the next click digs further.
      if (capped) markFillCapped(pages, targetIndex);
      if (isFull && filteredCount > targetIndex * HF_PAGE_SIZE) {
        setHfPageIndex(targetIndex);
      } else if (capped) {
        // Reached MAX_AUTO_FETCH_PAGES with the cursor still live -- more
        // matches are plausibly a fetch or two away, so don't declare the
        // result set exhausted.
        setHfMsg(
          "Haven't pulled enough matching results yet -- click Next to keep looking, or widen the filter above."
        );
      } else if (filteredCount < (targetIndex + 1) * HF_PAGE_SIZE) {
        setHfMsg("No further results match your parameter filter.");
      }
    } catch (err) {
      if (hfSearchEpochRef.current !== epoch) return;
      setHfMsg(`Search error: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      hfBusyRef.current -= 1;
      if (hfBusyRef.current <= 0) setSearching(false);
    }
  }

  // Proactively tops up whatever page is *currently* shown -- without this,
  // only clicking Next ever filled a page, so the page you land on right
  // after a fresh search or a filter change (still index 0, or wherever a
  // sort/filter change reset to) could show a sparse or fully empty page
  // despite plenty of matches being just one more fetch away.
  useEffect(() => {
    if (isFillCapped()) return;
    let cancelled = false;
    const epoch = hfSearchEpochRef.current;
    void (async () => {
      try {
        const { pages, capped } = await ensurePageFilled(hfPageIndex, epoch);
        // `cancelled` covers this effect being torn down by a newer run; the
        // epoch check additionally covers the search world changing without a
        // re-run of this effect (e.g. a fresh query landing via runFreshHfSearch).
        if (!cancelled && hfSearchEpochRef.current === epoch) {
          if (capped) markFillCapped(pages, hfPageIndex);
          setHfPages((prev) => (pages === prev ? prev : pages));
        }
      } catch {
        // transient -- the user can still hit Next/Prev manually, which retries
      }
    })();
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [hfPageIndex, hfParamsLoIndex, hfParamsHiIndex, hfPages]);

  // No skip logic needed backward: filteredHfResults only ever grows (more
  // raw pages fetched, same filter), and Next above only ever advances
  // hfPageIndex to a position it already proved non-empty -- so re-slicing
  // an earlier window is always safe without touching the network.
  function goToPrevHfPage() {
    setHfMsg("");
    setHfPageIndex((i) => Math.max(0, i - 1));
  }

  async function toggleRepo(repoId: string) {
    if (expandedRepo === repoId) {
      setExpandedRepo(null);
      return;
    }
    setExpandedRepo(repoId);
    if (!filesByRepo[repoId]) {
      try {
        const files = await api.listHfFiles(repoId);
        setFilesByRepo((f) => ({ ...f, [repoId]: files }));
      } catch (err) {
        setHfMsg(`Files error: ${err instanceof Error ? err.message : String(err)}`);
      }
    }
  }

  return {
    hfQuery,
    setHfQuery,
    hfPages,
    hfPageIndex,
    setHfPageIndex,
    bumpHfSearchEpoch,
    expandedRepo,
    filesByRepo,
    hfMsg,
    setHfMsg,
    searching,
    hfParamsLoIndex,
    setHfParamsLoIndex,
    hfParamsHiIndex,
    setHfParamsHiIndex,
    hfSortField,
    setHfSortField,
    hfSortDir,
    setHfSortDir,
    visibleHfResults,
    hasMoreHfPages,
    runFreshHfSearch,
    handleSearch,
    goToNextHfPage,
    goToPrevHfPage,
    toggleRepo,
  };
}
