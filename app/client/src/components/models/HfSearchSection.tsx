// "Search & download (Hugging Face)" on the Models page.

import type { Worker } from "../../types";
import { formatRelativeTime, hfRepoUrl } from "../../utils";
import { IconChevronDown } from "../icons";
import { PARAMS_STOPS, ParamsRangeSlider } from "../ParamsRangeSlider";
import { HfRepoFiles, type RepoFilesContext } from "./HfRepoFiles";
import { HF_SORT_OPTIONS, type HfSortField, type SortDir } from "./sortOptions";
import type { HfSearch } from "./useHfSearch";

export function HfSearchSection({
  search,
  workers,
  setDownloadWorker,
  ...context
}: {
  search: HfSearch;
  workers: Worker[];
  setDownloadWorker: (id: string) => void;
} & RepoFilesContext) {
  const { downloadWorker } = context;
  const { pickWorkerWarning, setPickWorkerWarning, workerPickerRef } = context.downloads;
  const {
    hfQuery,
    setHfQuery,
    hfPages,
    hfPageIndex,
    setHfPageIndex,
    bumpHfSearchEpoch,
    expandedRepo,
    filesByRepo,
    hfMsg,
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
  } = search;
  return (
    <section className="mt-8">
      <h2 className="text-sm font-semibold text-muted">Search &amp; download (Hugging Face)</h2>
      <p className="mt-1 max-w-2xl text-sm text-muted">
        Search by model name, pick a repo to see its quant files, then download one straight to a worker's model
        directory. Large files can take a while -- progress is tracked under "Active downloads" above and survives a
        page refresh.
      </p>

      <form onSubmit={handleSearch} className="mt-3 flex flex-wrap items-end gap-3">
        <label className="flex flex-col gap-1.5 text-sm">
          <span className="text-muted">Model name</span>
          <input
            value={hfQuery}
            onChange={(e) => setHfQuery(e.target.value)}
            placeholder="e.g. llama-3-8b"
            className="w-64 rounded-lg border border-border-strong bg-surface px-3 py-1.5 text-fg outline-none focus:border-accent"
          />
        </label>
        <label className="flex flex-col gap-1.5 text-sm">
          <span className="text-muted">Download to worker</span>
          <select
            ref={workerPickerRef}
            value={downloadWorker}
            onChange={(e) => {
              setDownloadWorker(e.target.value);
              if (e.target.value) setPickWorkerWarning(false);
            }}
            className={`w-48 rounded-lg border bg-surface px-3 py-1.5 text-fg outline-none focus:border-accent ${
              pickWorkerWarning ? "border-danger" : "border-border-strong"
            }`}
          >
            <option value="">select…</option>
            {workers.map((w) => (
              <option key={w.id} value={w.id}>
                {w.displayName}
              </option>
            ))}
          </select>
        </label>
        <button
          type="submit"
          disabled={searching}
          className="rounded-lg bg-accent px-4 py-1.5 text-sm font-semibold text-accent-fg disabled:opacity-50"
        >
          {searching ? "Searching…" : "Search"}
        </button>
        {pickWorkerWarning && <span className="text-sm text-danger">Choose a worker above before downloading.</span>}
      </form>

      {hfPages.length > 0 && (
        <>
          <div className="mt-4 flex flex-wrap items-end gap-3">
            <label className="flex flex-col gap-1.5 text-sm">
              <span className="text-muted">Parameters</span>
              <ParamsRangeSlider
                loIndex={hfParamsLoIndex}
                hiIndex={hfParamsHiIndex}
                onChange={(lo, hi) => {
                  setHfParamsLoIndex(lo);
                  setHfParamsHiIndex(hi);
                  // A page index chosen under the old filter can point past
                  // what the new, narrower filter leaves in the buffer --
                  // back to page 1, same as changing sort already does.
                  setHfPageIndex(0);
                  // Bump the epoch too so any fill/advance that was mid-flight
                  // under the previous filter can't commit stale pages or
                  // re-advance the index afterwards.
                  bumpHfSearchEpoch();
                }}
              />
            </label>
            <label className="flex flex-col gap-1.5 text-sm">
              <span className="text-muted">Sort by</span>
              <div className="flex items-center gap-1.5">
                <select
                  value={hfSortField}
                  onChange={(e) => {
                    const field = e.target.value as HfSortField;
                    setHfSortField(field);
                    void runFreshHfSearch(field, hfSortDir);
                  }}
                  className="rounded-lg border border-border-strong bg-surface px-3 py-1.5 text-fg outline-none focus:border-accent"
                >
                  {HF_SORT_OPTIONS.map((o) => (
                    <option key={o.value} value={o.value}>
                      {o.label}
                    </option>
                  ))}
                </select>
                {hfSortField !== "relevance" && (
                  <button
                    type="button"
                    onClick={() => {
                      const dir: SortDir = hfSortDir === "asc" ? "desc" : "asc";
                      setHfSortDir(dir);
                      void runFreshHfSearch(hfSortField, dir);
                    }}
                    className="rounded-lg border border-border-strong px-2.5 py-1.5 text-fg hover:border-accent/40"
                    aria-label={hfSortDir === "asc" ? "Ascending" : "Descending"}
                    title={hfSortDir === "asc" ? "Ascending" : "Descending"}
                  >
                    {hfSortDir === "asc" ? "↑" : "↓"}
                  </button>
                )}
              </div>
            </label>
            {(hfParamsLoIndex !== 0 || hfParamsHiIndex !== PARAMS_STOPS.length - 1) && (
              <button
                type="button"
                onClick={() => {
                  setHfParamsLoIndex(0);
                  setHfParamsHiIndex(PARAMS_STOPS.length - 1);
                  setHfPageIndex(0);
                  bumpHfSearchEpoch();
                }}
                className="rounded-lg border border-border-strong px-3 py-1.5 text-sm text-muted hover:border-accent/40 hover:text-accent"
              >
                Clear filters
              </button>
            )}
          </div>
          {/* Since pages are now built FROM the filtered results (see filteredHfResults in useHfSearch.ts),
            this can now only be empty right at the start -- nothing fetched yet has matched.
            hfMsg covers the "Next looked and found nothing further" case with a more precise
            message, so this is skipped whenever hfMsg already has something more specific up. */}
          {visibleHfResults.length === 0 && !hfMsg && (
            <p className="mt-4 text-sm text-muted">
              No results match your parameter filter
              {hasMoreHfPages ? " yet -- try Next, or widen the filter above." : " -- widen the filter above."}
            </p>
          )}
          <div className="mt-4 flex flex-col gap-2">
            {visibleHfResults.map((r) => (
              <div key={r.id} className="overflow-hidden">
                <button
                  type="button"
                  onClick={() => toggleRepo(r.id)}
                  className="flex w-full items-center justify-between gap-3 bg-surface px-4 py-2.5 text-left text-sm hover:bg-white/5"
                >
                  <span className="min-w-0">
                    {r.id.includes("/") && <span className="text-muted">{r.id.slice(0, r.id.indexOf("/"))} / </span>}
                    <a
                      href={hfRepoUrl(r.id)}
                      target="_blank"
                      rel="noreferrer"
                      onClick={(e) => e.stopPropagation()}
                      className="font-semibold text-fg hover:text-accent hover:underline"
                      title="Open the model card on Hugging Face"
                    >
                      {r.id.slice(r.id.indexOf("/") + 1)}
                    </a>
                  </span>
                  <span className="flex shrink-0 items-center gap-3 text-xs text-muted">
                    {/* last_modified is absent on results restored from a session blob saved before it existed */}
                    {[
                      formatRelativeTime(r.last_modified) && `updated ${formatRelativeTime(r.last_modified)}`,
                      `${r.downloads.toLocaleString()} downloads`,
                      `${r.likes.toLocaleString()} likes`,
                      formatRelativeTime(r.created_at) && `added ${formatRelativeTime(r.created_at)}`,
                    ]
                      .filter(Boolean)
                      .join(" · ")}
                    <IconChevronDown
                      width={16}
                      height={16}
                      className={`transition-transform ${expandedRepo === r.id ? "rotate-180" : ""}`}
                    />
                  </span>
                </button>
                {expandedRepo === r.id && (
                  <div className="border-t border-border bg-surface-raised">
                    {!filesByRepo[r.id] ? (
                      <p className="px-4 py-3 text-sm text-muted">Loading files…</p>
                    ) : filesByRepo[r.id].length === 0 ? (
                      <p className="px-4 py-3 text-sm text-muted">No .gguf files found in this repo.</p>
                    ) : (
                      <HfRepoFiles repoId={r.id} files={filesByRepo[r.id]} {...context} />
                    )}
                  </div>
                )}
              </div>
            ))}
          </div>
          <div className="mt-3 flex items-center justify-center gap-3 text-sm">
            <button
              type="button"
              onClick={goToPrevHfPage}
              disabled={hfPageIndex === 0 || searching}
              className="rounded-lg border border-border-strong px-3 py-1.5 text-muted hover:border-accent/40 hover:text-accent disabled:cursor-not-allowed disabled:opacity-40 disabled:hover:border-border disabled:hover:text-muted"
            >
              ← Prev
            </button>
            <span className="text-muted">Page {hfPageIndex + 1}</span>
            <button
              type="button"
              onClick={() => void goToNextHfPage()}
              disabled={searching || !hasMoreHfPages}
              className="rounded-lg border border-border-strong px-3 py-1.5 text-muted hover:border-accent/40 hover:text-accent disabled:cursor-not-allowed disabled:opacity-40 disabled:hover:border-border disabled:hover:text-muted"
            >
              Next →
            </button>
          </div>
        </>
      )}
      {hfMsg && <p className="mt-3 text-sm text-muted">{hfMsg}</p>}
    </section>
  );
}
