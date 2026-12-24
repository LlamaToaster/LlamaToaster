// Filters and sorting above "My models", and the Refresh button.

import type { Worker } from "../../types";
import { PARAMS_STOPS, ParamsRangeSlider } from "../ParamsRangeSlider";
import { SORT_OPTIONS, type SortField } from "./sortOptions";
import type { ModelCatalog } from "./useModelCatalog";
import type { ModelFilters } from "./useModelFilters";

export function ModelFilterBar({
  filters,
  workers,
  downloadWorker,
  setDownloadWorker,
  catalog,
}: {
  filters: ModelFilters;
  workers: Worker[];
  downloadWorker: string;
  setDownloadWorker: (id: string) => void;
  catalog: ModelCatalog;
}) {
  const {
    authorFilter,
    setAuthorFilter,
    familyFilter,
    setFamilyFilter,
    paramsLoIndex,
    setParamsLoIndex,
    paramsHiIndex,
    setParamsHiIndex,
    sortField,
    setSortField,
    sortDir,
    setSortDir,
    authorOptions,
    familyOptions,
  } = filters;
  const { refreshingModels, handleRefreshModels } = catalog;
  return (
    <div className="mt-3 flex flex-wrap items-end gap-3">
      <label className="flex flex-col gap-1.5 text-sm">
        <span className="text-muted">Author</span>
        <select
          value={authorFilter}
          onChange={(e) => setAuthorFilter(e.target.value)}
          className="rounded-lg border border-border-strong bg-surface px-3 py-1.5 text-fg outline-none focus:border-accent"
        >
          <option value="">All</option>
          {authorOptions.map((a) => (
            <option key={a} value={a}>
              {a}
            </option>
          ))}
        </select>
      </label>
      <label className="flex flex-col gap-1.5 text-sm">
        <span className="text-muted">Family</span>
        <select
          value={familyFilter}
          onChange={(e) => setFamilyFilter(e.target.value)}
          className="rounded-lg border border-border-strong bg-surface px-3 py-1.5 text-fg outline-none focus:border-accent"
        >
          <option value="">All</option>
          {familyOptions.map((f) => (
            <option key={f} value={f}>
              {f}
            </option>
          ))}
        </select>
      </label>
      <label className="flex flex-col gap-1.5 text-sm">
        <span className="text-muted">Parameters</span>
        <ParamsRangeSlider
          loIndex={paramsLoIndex}
          hiIndex={paramsHiIndex}
          onChange={(lo, hi) => {
            setParamsLoIndex(lo);
            setParamsHiIndex(hi);
          }}
        />
      </label>
      <label className="flex flex-col gap-1.5 text-sm">
        <span className="text-muted">Sort by</span>
        <div className="flex items-center gap-1.5">
          <select
            value={sortField}
            onChange={(e) => setSortField(e.target.value as SortField)}
            className="rounded-lg border border-border-strong bg-surface px-3 py-1.5 text-fg outline-none focus:border-accent"
          >
            {SORT_OPTIONS.map((o) => (
              <option key={o.value} value={o.value}>
                {o.label}
              </option>
            ))}
          </select>
          <button
            type="button"
            onClick={() => setSortDir((d) => (d === "asc" ? "desc" : "asc"))}
            className="rounded-lg border border-border-strong px-2.5 py-1.5 text-fg hover:border-accent/40"
            aria-label={sortDir === "asc" ? "Ascending" : "Descending"}
            title={sortDir === "asc" ? "Ascending" : "Descending"}
          >
            {sortDir === "asc" ? "↑" : "↓"}
          </button>
        </div>
      </label>
      {(authorFilter || familyFilter || paramsLoIndex !== 0 || paramsHiIndex !== PARAMS_STOPS.length - 1) && (
        <button
          type="button"
          onClick={() => {
            setAuthorFilter("");
            setFamilyFilter("");
            setParamsLoIndex(0);
            setParamsHiIndex(PARAMS_STOPS.length - 1);
          }}
          className="rounded-lg border border-border-strong px-3 py-1.5 text-sm text-muted hover:border-accent/40 hover:text-accent"
        >
          Clear filters
        </button>
      )}
      {workers.length > 1 && (
        // Refresh Models below acts on whichever worker downloadWorker
        // points at -- with 2+ workers and no prior interaction with
        // the "Download to worker" picker further down the page (the
        // only other control for this same state), downloadWorker
        // stayed "" and the button silently did nothing. Surfacing the
        // picker right here makes the target explicit instead of
        // depending on an unrelated section of the page.
        <label className="flex flex-col gap-1.5 text-sm">
          <span className="text-muted">Worker to refresh</span>
          <select
            value={downloadWorker}
            onChange={(e) => setDownloadWorker(e.target.value)}
            className="rounded-lg border border-border-strong bg-surface px-3 py-1.5 text-fg outline-none focus:border-accent"
          >
            <option value="">select…</option>
            {workers.map((w) => (
              <option key={w.id} value={w.id}>
                {w.displayName}
              </option>
            ))}
          </select>
        </label>
      )}
      <button
        type="button"
        onClick={handleRefreshModels}
        disabled={refreshingModels}
        className="rounded-lg border border-border-strong px-3 py-1.5 text-sm text-muted hover:border-accent/40 hover:text-accent disabled:opacity-50"
      >
        {refreshingModels ? "Refreshing..." : "Refresh Models"}
      </button>
    </div>
  );
}
