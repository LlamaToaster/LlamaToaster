import { useEffect, useMemo, useRef, useState } from "react";
import { useParams } from "react-router-dom";
import { api } from "../api/client";
import { useTestView } from "../api/testView";
import { Chart } from "../components/Chart";
import { CurvesPanel, KneeChart } from "../components/CurvesPanel";
import { FillCurveChart } from "../components/FillCurveChart";
import { HardwareSummary } from "../components/HardwareSummary";
import { IconInfo } from "../components/icons";
import { FlowRunPanels, isFlowRun } from "../components/optimize/FlowRunPanels";
import { ProfileCards } from "../components/ProfileCards";
import { describeItemPhase, TestStatusPill } from "../components/StatusPill";
import { hardwareLine } from "../components/testDetail/hardwareLine";
import { ItemsTable } from "../components/testDetail/ItemsTable";
import {
  countStatuses,
  matchesStatusFilter,
  STATUS_FILTERS,
  type StatusFilter,
  TERMINAL_ITEM_STATUSES,
} from "../components/testDetail/itemStatus";
import { LegacyResultsTable } from "../components/testDetail/LegacyResultsTable";
import { ProbeSection } from "../components/testDetail/ProbeSection";
import { type LastLive, remainingTime } from "../components/testDetail/remainingTime";
import { mergedSortValue, vramAccuracyNotesOf } from "../components/testDetail/resultCells";
import { resultsChartConfig } from "../components/testDetail/resultsChart";
import { useMeasureMissingPoints } from "../components/testDetail/useMeasureMissingPoints";
import { type SortState, toggleSort } from "../components/Th";
import type { Model, ResultRow, Test, TestItem, Worker } from "../types";
import { formatElapsed, shortId } from "../utils";

export function TestDetail() {
  const { id = "" } = useParams();
  // Reads go through the view so the supervise console can render this same
  // page against its read-only /api/admin mirrors; `api` (module import) is
  // only used for the writes below -- pause/resume/stop, trigger -- which a
  // read-only viewer never reaches (their controls aren't rendered).
  const { api: view, readOnly } = useTestView();
  const [run, setRun] = useState<Test | null>(null);
  const [results, setResults] = useState<ResultRow[]>([]);
  const [items, setItems] = useState<TestItem[]>([]);
  const [now, setNow] = useState(() => Date.now());
  const [paused, setPaused] = useState(false);
  const [pausedSince, setPausedSince] = useState<number | null>(null);
  const [controlPending, setControlPending] = useState(false);
  const [controlError, setControlError] = useState("");
  // Subheader hardware line (arch/cpu/gpu/os) -- not on Test itself, so
  // resolved from the same GET /api/workers list WorkerCard/NewRun already
  // use, matched by run.worker_id. Best-effort: stays undefined (line just
  // omits those bits) for a run predating worker_id, or whose machine was
  // since deleted.
  const [workerInfo, setWorkerInfo] = useState<Worker | undefined>(undefined);
  // Only fetched when a run actually named an MTP draft model -- resolves
  // config.mtp_model_id (an id, not a filename) for the subheader's "draft
  // model: X" bit. The full registry is more than this needs, but there's no
  // get-one-model-by-id endpoint and this list is already fetched the same
  // way by Models.tsx/CustomTest.tsx.
  const [models, setModels] = useState<Model[]>([]);
  // N2 batching -- every run sharing this probe's root (itself included).
  // A group of one for a standalone run/other kinds, same as Tests.tsx's own
  // grouping -- see the fetch effect below for why this is scoped to probes.
  const [batchMembers, setBatchMembers] = useState<Test[]>([]);
  // Bumped every poll cycle while the run is running/scheduled -- unlike
  // run.status (which stays the SAME string value for the run's entire
  // in-flight duration), this actually changes every tick, so it's what
  // ProbeAttempts is keyed on below to refetch live instead of once at the
  // start and once at the end.
  const [pollTick, setPollTick] = useState(0);
  const timerRef = useRef<number | null>(null);
  // null = natural idx order (the sweep's own ordering) -- a running sweep's
  // default view shouldn't reshuffle mid-run; sorting only kicks in once the
  // user clicks a header.
  const [sort, setSort] = useState<SortState | null>(null);
  const [statusFilter, setStatusFilter] = useState<StatusFilter>("all");
  // Freezes each item's last live pp/tg reading, keyed by idx -- the worker
  // reuses one `live_tps` column for whichever phase is currently running,
  // so by the time an item moves from "processing" to "generating" the pp
  // reading is already overwritten server-side and gone from `items`. The
  // real averaged pp result only exists once the *whole* item (both phases)
  // finishes (see shared/types.ts's TestItemTerminalInput -- results are only
  // sent in the terminal update, never mid-item), so without this the PP
  // column would blank out for the entire tg phase instead of holding the
  // last thing it actually measured. Mutated directly during render (not in
  // an effect) so it's never a poll cycle behind what's on screen.
  const lastLiveRef = useRef<LastLive>({});
  useEffect(() => {
    lastLiveRef.current = {};
  }, [id]);

  // Keeps polling while the run is still in flight so results/status show up
  // without a manual refresh once the worker reports each item -- same
  // pattern as the Runs list page. 2s (not 5s) while running so the live
  // test list doesn't look stale against the worker's own ~2s tick cadence.
  useEffect(() => {
    let cancelled = false;
    async function poll() {
      const data = await view.getTest(id);
      if (cancelled) return;
      setRun(data.run);
      setResults(data.results ?? []);
      setItems(data.items ?? []);
      setPaused(data.paused ?? false);
      setPausedSince(data.paused_since ?? null);
      setPollTick((t) => t + 1);
      // Keep polling while scheduled too -- a scheduled run flips to
      // running on its own once whatever's ahead of it on that worker
      // finishes,
      // with no other signal telling this page to refresh.
      if (data.run.status === "running" || data.run.status === "scheduled") {
        timerRef.current = window.setTimeout(poll, 2000);
      }
    }
    void poll();
    return () => {
      cancelled = true;
      if (timerRef.current) window.clearTimeout(timerRef.current);
    };
  }, [view, id]);

  // N2 batching -- re-fetched on the same cadence as the run poll above
  // (while it's still non-terminal) so a sibling scenario added to this
  // batch from elsewhere (e.g. the Benchmark page, while this run is still
  // in flight -- item 6) shows up here without a manual reload. Scoped to
  // kind "probe" only: no other run kind ever has more than one non-terminal
  // sibling under its root, so this would just be a wasted request for them.
  const runKind = run?.kind;
  useEffect(() => {
    if (runKind !== "probe") {
      setBatchMembers([]);
      return;
    }
    let cancelled = false;
    view
      .getBatchMembers(id)
      .then((res) => {
        if (!cancelled) setBatchMembers(res.members);
      })
      .catch(() => {
        /* best-effort -- the page still works with just this run's own ladder */
      });
    return () => {
      cancelled = true;
    };
  }, [view, id, runKind, pollTick]);

  useEffect(() => {
    if (!run?.worker_id) return;
    let cancelled = false;
    view
      .listWorkers()
      .then((list) => {
        if (!cancelled) setWorkerInfo(list.find((w) => w.id === run.worker_id));
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [view, run?.worker_id]);

  useEffect(() => {
    if (!run?.config.mtp_model_id) return;
    let cancelled = false;
    view
      .listModels()
      .then((list) => {
        if (!cancelled) setModels(list);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [view, run?.config.mtp_model_id]);

  async function handlePauseToggle() {
    if (!run) return;
    setControlPending(true);
    setControlError("");
    try {
      if (paused) {
        await api.resumeTest(run.id);
        setPaused(false);
      } else {
        await api.pauseTest(run.id);
        setPaused(true);
      }
    } catch (err) {
      setControlError(err instanceof Error ? err.message : String(err));
    } finally {
      setControlPending(false);
    }
  }

  async function handleStop() {
    if (!run) return;
    const confirmed = window.confirm(
      "Stop this run? The test currently in flight is killed immediately; every remaining sweep combination is marked cancelled. This can't be undone."
    );
    if (!confirmed) return;
    setControlPending(true);
    setControlError("");
    try {
      await api.stopTest(run.id);
    } catch (err) {
      setControlError(err instanceof Error ? err.message : String(err));
    } finally {
      setControlPending(false);
    }
  }

  useEffect(() => {
    if (run?.status !== "running") return;
    const tickId = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(tickId);
  }, [run?.status]);

  const vramAccuracyNotes = vramAccuracyNotesOf(results);

  // A single sweep item can now yield up to two results (a pp row and a tg
  // row from one llama-bench process, see app/worker/src/jobs/sweepItem.ts's
  // runSweepItem) sharing the same idx -- group rather than overwrite.
  // Hoisted above chartConfig so both the chart and the merged table below
  // group on the same idx keys.
  // Memoized: visibleItems below sorts by it, and a fresh Map every render
  // re-sorted the table on every poll tick.
  const resultByIdx = useMemo(() => {
    const byIdx = new Map<number, ResultRow[]>();
    for (const r of results) {
      const existing = byIdx.get(r.idx);
      if (existing) existing.push(r);
      else byIdx.set(r.idx, [r]);
    }
    return byIdx;
  }, [results]);
  const chartConfig = resultsChartConfig(resultByIdx);

  const itemsCompleted = items.filter((it) => TERMINAL_ITEM_STATUSES.has(it.status)).length;
  // Items report in idx order (one llama-bench process at a time -- see
  // app/worker/src/jobs/sweep.ts's per-item loop), so the first non-terminal one is
  // whichever is currently in flight.
  const currentItem = items.find((it) => !TERMINAL_ITEM_STATUSES.has(it.status) && it.status !== "queued");

  // Mutated directly during render (not in an effect) so it's never a poll
  // cycle behind -- must run before the ETA calc and table cells below, both
  // of which read it. See lastLiveRef's own declaration above for why this
  // freeze is needed at all.
  for (const it of items) {
    if (it.status === "processing" && it.live_tps != null) {
      lastLiveRef.current[it.idx] = { ...lastLiveRef.current[it.idx], pp: it.live_tps };
    } else if (it.status === "generating" && it.live_tps != null) {
      lastLiveRef.current[it.idx] = { ...lastLiveRef.current[it.idx], tg: it.live_tps };
    }
  }

  // "Runs" in this app's own vocabulary means repeats (-r), not sweep
  // combinations -- see buildProgressUnits' comment in StatusPill.tsx. One
  // test item is one combination executed `repeats` times.
  const repeats = run?.config.sweep.repeats ?? 1;
  const totalRuns = items.length * repeats;

  const { etaMs, usingLiveFallback } = remainingTime({ items, resultByIdx, repeats, currentItem, lastLive: lastLiveRef.current });

  const statusCounts = useMemo(() => countStatuses(items), [items]);

  // Distinct from statusCounts.failed: a "done" item can still carry a
  // warning in its error field (e.g. an MTP reading flagged suspect -- see
  // app/worker/src/jobs/sweepItem.ts's bench.warning handling), which shows up as red
  // text in the table below but isn't a failure. The per-run log has real
  // extra detail in that case too, so the download link should cover it.
  const hasFlaggedItems = useMemo(() => items.some((it) => !!it.error), [items]);

  const visibleItems = useMemo(() => {
    const filtered = items.filter((it) => matchesStatusFilter(it.status, statusFilter));
    if (!sort) return filtered;
    const dir = sort.dir === "asc" ? 1 : -1;
    return [...filtered].sort((a, b) => {
      const av = mergedSortValue(a, resultByIdx.get(a.idx), sort.key);
      const bv = mergedSortValue(b, resultByIdx.get(b.idx), sort.key);
      if (typeof av === "number" && typeof bv === "number") return dir * (av - bv);
      return dir * String(av).localeCompare(String(bv));
    });
  }, [items, statusFilter, sort, resultByIdx]);

  const hw = workerInfo?.hardware;
  const hardwareBits = hardwareLine(run, workerInfo, results);

  const draftModel = run?.config.mtp_model_id ? models.find((m) => m.id === run.config.mtp_model_id) : undefined;

  // M2's stored answers travel with the run, so the curve can draw the
  // target marker without asking the user again.
  const runGoals = (run?.config as { goals?: { target_ctx?: number | null } } | undefined)?.goals;
  // A Benchmark sweep stage that measured prefill along a context's fill --
  // its rows are slices of one curve, not configurations to bar-chart or score.
  const fillCurveCtx = run?.config.fill_curve?.ctx ?? null;
  const { measureMsg, measureMissingPoints } = useMeasureMissingPoints(run);

  return (
    <div>
      <h1 className="m-0 font-display text-[32px] font-semibold leading-tight text-fg">
        Test <code className="text-lg text-muted">{shortId(id)}</code>
      </h1>
      {run && (
        <div className="mt-2 flex flex-col gap-1 text-sm text-muted">
          <p>
            Worker: <b className="text-fg">{run.worker_name}</b>
            {hw
              ? run.llama_cpp_backend
                ? ` · ${run.llama_cpp_backend} backend`
                : ""
              : hardwareBits.length > 0 && ` · ${hardwareBits.join(", ")}`}
          </p>
          {hw && <HardwareSummary hardware={hw} platform={workerInfo?.platform} layout="lines" />}
          <p>Llama.cpp version: {run.llama_cpp_build}</p>
          <p>
            Model: <span className="text-fg">{run.model_filename || `${shortId(run.model_id)}…`}</span>
            {draftModel && ` (draft model: ${draftModel.filename})`}
          </p>
          <p className="flex flex-wrap items-center gap-2">
            <TestStatusPill status={run.status} />
            {run.status === "running" && <span>· {formatElapsed(now - run.started_at)} elapsed</span>}
            {run.status === "running" && paused && (
              <span
                className="text-warning"
                title="A pause is ended automatically after 7 days: the test is stopped, and finished items keep their results."
              >
                · paused{pausedSince !== null && ` for ${formatElapsed(now - pausedSince)}`}
              </span>
            )}
            {run.error && <span className="text-danger">· {run.error}</span>}
          </p>
        </div>
      )}

      {run?.status === "running" && !readOnly && (
        <div className="mt-3 flex flex-wrap items-center gap-3">
          <button
            type="button"
            onClick={handlePauseToggle}
            disabled={controlPending}
            title={
              paused
                ? "Go on with the next measurement"
                : "Pause before the next measurement -- the one running now (including all its repeats) finishes first"
            }
            className="rounded-lg border border-border-strong px-3 py-1.5 text-sm font-semibold text-fg hover:border-accent/40 hover:text-accent disabled:opacity-50"
          >
            {paused ? "Resume" : "Pause"}
          </button>
          <button
            type="button"
            onClick={handleStop}
            disabled={controlPending}
            className="rounded-lg border border-danger/40 px-3 py-1.5 text-sm font-semibold text-danger hover:bg-danger-bg disabled:opacity-50"
          >
            Stop
          </button>
          {controlError && <span className="text-sm text-danger">{controlError}</span>}
        </div>
      )}

      {/* Optimization flow runs (fit map, speed tests, thread sweep). */}
      {run && isFlowRun(run) && (
        <FlowRunPanels
          run={run}
          items={items}
          results={results}
          model={models.find((m) => m.id === run.model_id) ?? null}
          refreshKey={pollTick}
        />
      )}

      {run?.kind === "probe" && (
        <ProbeSection run={run} testId={id} members={batchMembers} refreshKey={pollTick} />
      )}

      {/* M3 -- the scored cards. Only once measuring has stopped: scoring a
          half-finished run would rank on a moving target. */}
      {run && !isFlowRun(run) && (run.status === "done" || run.status === "partial") && fillCurveCtx == null && (
        <section className="mt-6">
          <h2 className="text-sm font-semibold text-muted">Scored profiles</h2>
          <div className="mt-3">
            <ProfileCards testId={id} refreshKey={run.status} modelId={run.model_id} workerId={run.worker_id ?? null} />
          </div>
        </section>
      )}

      {/* N1 + N5 -- the curve and the knee, both derived on read. */}
      {run && !isFlowRun(run) && (
        <section className="mt-6">
          <h2 className="text-sm font-semibold text-muted">Context curve &amp; concurrency</h2>
          <div className="mt-3 flex flex-col gap-3">
            <CurvesPanel
              modelId={run.model_id}
              workerId={run.worker_id ?? null}
              build={run.llama_cpp_build}
              targetCtx={runGoals?.target_ctx ?? null}
              onMeasureMissing={readOnly ? undefined : measureMissingPoints}
            />
            <KneeChart testId={id} />
            {measureMsg && <p className="text-xs text-muted">{measureMsg}</p>}
          </div>
        </section>
      )}

      {run && (run.status === "done" || run.status === "partial" || run.status === "failed") && (
        <section className="mt-6">
          {/* N7 -- the bundle carries its own methods section, so every
              shared number travels with the pipeline that produced it. */}
          <div className="mt-3 flex flex-wrap items-center gap-3">
            <a
              href={view.bundleExportUrl(id, "test")}
              className="rounded-lg border border-border-strong px-3 py-1.5 text-xs font-semibold text-fg hover:border-accent/40 hover:text-accent"
            >
              Export bundle ⤓
            </a>
            <a
              href={view.bundleExportUrl(id, "root")}
              className="rounded-lg border border-border-strong px-3 py-1.5 text-xs font-semibold text-muted hover:border-accent/40 hover:text-accent"
            >
              Export whole chain ⤓
            </a>
            <span className="text-[11px] leading-relaxed text-muted">
              The export embeds a rendered summary of the pipeline keyed to its method version — warmup, streaming
              clock, suspect filter, stddev floor — plus dataset hashes where quality rows exist. Imported rows are
              badged and never merge into local scoring unless opted in.
            </span>
          </div>
        </section>
      )}

      {/* A probe's own run_item is vestigial (see Tests.tsx's formatProbeParams
          comment): it exists only to satisfy the trigger route and carries
          no ResultRow at all, so every sweep-shaped column below (n_prompt,
          pp/tg tok/s, ttft, batch/ctk/fa, ...) would render blank. The
          "Context tests" panel above is the real, purpose-built table for a
          probe -- context/layers/RAM/VRAM per rung, every rung it ran. */}
      {items.length > 0 && run?.kind !== "probe" && (
        <section className="mt-6">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <h2 className="text-sm font-semibold text-muted">
              Tests ({itemsCompleted} of {items.length}) · Total runs: {totalRuns}
            </h2>
            <div className="flex flex-wrap items-baseline gap-3">
              {run?.status === "running" && etaMs != null && (
                <span
                  className="text-xs text-muted"
                  title={
                    usingLiveFallback
                      ? "Rough estimate from the current test's live in-progress speed (no test has finished yet to average) -- will firm up once the first test completes"
                      : "Estimated from the average measured pp/tg speed and each remaining test's token counts -- recalculated as more tests finish"
                  }
                >
                  Est. remaining{usingLiveFallback ? " (rough)" : ""}: {formatElapsed(etaMs)}
                </span>
              )}
              {currentItem && (
                <span className="text-xs text-muted">
                  Test {currentItem.idx + 1} of {items.length} — {describeItemPhase(currentItem)}
                </span>
              )}
            </div>
          </div>
          <div className="mt-2 flex flex-wrap gap-1.5">
            {STATUS_FILTERS.map((f) => (
              <button
                key={f.value}
                type="button"
                onClick={() => setStatusFilter(f.value)}
                className={`rounded-md border px-2.5 py-1 text-xs font-medium transition-colors ${
                  statusFilter === f.value
                    ? "border-accent/40 bg-accent/15 text-accent"
                    : "border-border text-muted hover:border-accent/40 hover:text-fg"
                }`}
              >
                {f.label} ({statusCounts[f.value]})
              </button>
            ))}
          </div>
          {vramAccuracyNotes.size > 0 && (
            <div className="mt-2 flex items-start gap-1.5 bg-surface px-3 py-2 text-xs text-muted">
              <IconInfo width={13} height={13} className="mt-0.5 flex-none" />
              <p>
                VRAM columns marked <IconInfo width={11} height={11} className="inline -translate-y-px" /> are
                approximate: {[...vramAccuracyNotes].join(" ")}
              </p>
            </div>
          )}
          {visibleItems.length === 0 ? (
            <p className="mt-3 text-sm text-muted">No tests match the current filter.</p>
          ) : (
            <ItemsTable
              items={visibleItems}
              resultByIdx={resultByIdx}
              sort={sort}
              onSort={(k) => setSort((prev) => toggleSort(prev, k))}
              repeats={repeats}
              lastLive={lastLiveRef.current}
            />
          )}
        </section>
      )}

      {/* Historical runs from before run_items existed have results but no
          items -- fall back to a plain results table rather than showing
          nothing for them. */}
      {items.length === 0 && results.length > 0 && <LegacyResultsTable results={results} />}

      {results.length > 0 && fillCurveCtx != null && (
        <div className="mt-6 border-t border-border pt-4">
          <span className="text-[11px] font-semibold text-muted">
            Prefill along the context fill · -c {fillCurveCtx.toLocaleString()}
          </span>
          <div className="mt-2">
            <FillCurveChart results={results} ctx={fillCurveCtx} />
          </div>
        </div>
      )}

      {results.length > 0 && fillCurveCtx == null && (
        <div className="relative mt-6 h-72">
          {chartConfig && <Chart config={chartConfig} />}
        </div>
      )}

      {(results.length > 0 || statusCounts.failed > 0) && (
        <p className="mt-3 space-x-4 text-sm">
          {results.length > 0 && (
            <a href={view.csvExportUrl(id)} download className="text-accent hover:underline">
              Export test CSV
            </a>
          )}
          {/* Shown once something failed outright, or once any "done" item
              still has a warning flagged (see hasFlaggedItems above) -- a
              fully clean run's per-run log has nothing more to add beyond
              the results table above. */}
          {(statusCounts.failed > 0 || hasFlaggedItems) && (
            <a href={view.testLogUrl(id)} download className="text-accent hover:underline">
              Download logs
            </a>
          )}
        </p>
      )}
    </div>
  );
}
