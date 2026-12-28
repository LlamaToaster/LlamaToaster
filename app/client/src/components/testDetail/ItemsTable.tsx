// The merged table of a test: one row per sweep item, live while it runs and
// final once it is done.

import type { ResultRow, TestItem } from "../../types";
import { formatFlashAttn } from "../../utils";
import { buildItemRepeatUnits, describeItemPhase, shortItemErrorLabel, StatusCircleStrip } from "../StatusPill";
import { type SortState, Th } from "../Th";
import { Tooltip } from "../Tooltip";
import {
  MEMORY_GROUP_DESCRIPTIONS,
  MERGED_COLUMN_DEFS,
  PRIMARY_COLUMN_DEFS,
  RAM_COLUMN_DEFS,
  VRAM_COLUMN_DEFS,
} from "./columns";
import { TERMINAL_ITEM_STATUSES } from "./itemStatus";
import type { LastLive } from "./remainingTime";
import {
  AccuracyIcon,
  fmtSpecDecode,
  gpuMemoryAccuracyTitle,
  memoryCells,
  resultFlagged,
  resultFlagTitle,
  testTypeLabel,
} from "./resultCells";

export function ItemsTable({
  items,
  resultByIdx,
  sort,
  onSort,
  repeats,
  lastLive,
}: {
  /** Already filtered and sorted. */
  items: TestItem[];
  resultByIdx: Map<number, ResultRow[]>;
  sort: SortState | null;
  onSort: (key: string) => void;
  repeats: number;
  lastLive: LastLive;
}) {
  return (
    <div className="mt-2 overflow-x-auto">
      <table className="w-full text-left text-xs">
        <thead>
          <tr className="text-muted">
            {PRIMARY_COLUMN_DEFS.map((c) => (
              <Th
                key={c.label}
                label={c.label}
                description={c.description}
                sortKey={c.sortKey}
                sort={sort}
                onSort={c.sortKey ? onSort : undefined}
                className={`${c.padX ?? "!px-1"} !py-1.5 border-b border-border`}
                rowSpan={2}
              />
            ))}
            <th colSpan={RAM_COLUMN_DEFS.length} className="border-b border-border px-1 py-1 text-center font-medium">
              <Tooltip text={MEMORY_GROUP_DESCRIPTIONS.ram}>RAM</Tooltip>
            </th>
            <th colSpan={VRAM_COLUMN_DEFS.length} className="border-b border-border px-1 py-1 text-center font-medium">
              <Tooltip text={MEMORY_GROUP_DESCRIPTIONS.vram}>VRAM</Tooltip>
            </th>
          </tr>
          <tr className="border-b border-border text-muted">
            {[...RAM_COLUMN_DEFS, ...VRAM_COLUMN_DEFS].map((c, i) => (
              <Th
                key={`${c.group}-${c.label}-${i}`}
                label={c.label}
                description={c.description}
                sortKey={c.sortKey}
                sort={sort}
                onSort={c.sortKey ? onSort : undefined}
                className={`${c.padX ?? "!px-1"} !py-1.5`}
              />
            ))}
          </tr>
        </thead>
        <tbody className="divide-y divide-border">
          {items.map((it) => (
            <ItemRow
              key={it.id}
              it={it}
              itemResults={resultByIdx.get(it.idx)}
              repeats={repeats}
              lastLive={lastLive[it.idx]}
            />
          ))}
        </tbody>
      </table>
    </div>
  );
}

function ItemRow({
  it,
  itemResults,
  repeats,
  lastLive,
}: {
  it: TestItem;
  itemResults: ResultRow[] | undefined;
  repeats: number;
  lastLive: LastLive[number] | undefined;
}) {
  const anyResult = itemResults?.[0];
  const ppResult = itemResults?.find((r) => r.test_type === "pp");
  const tgResult = itemResults?.find((r) => r.test_type === "tg");
  const mem = memoryCells(it, anyResult);
  const isTerminal = TERMINAL_ITEM_STATUSES.has(it.status);
  // Full text always goes in the cell's title/tooltip below;
  // the visible label is shortened to a constant per-status
  // word whenever there's an error/warning to show at all --
  // see shortItemErrorLabel's own comment for why (a raw
  // stderr tail or MTP warning message, even after
  // app/worker/src/bench.ts's tensor-load-spam collapsing,
  // routinely runs well past what this "11ch" column can
  // show without wrapping every other cell in the row down
  // with it).
  const detailTitle = it.error || (isTerminal ? it.detail || "" : describeItemPhase(it));
  const detailText = it.error
    ? shortItemErrorLabel(it.status)
    : detailTitle.length > 120
      ? `${detailTitle.slice(0, 120)}…`
      : detailTitle;
  const showLivePp = !isTerminal && it.status === "processing" && it.live_tps != null;
  const showLiveTg = !isTerminal && it.status === "generating" && it.live_tps != null;
  // Last live reading seen for a phase that's since moved on
  // (pp once tg starts running, or either while the item is
  // finalizing) -- see lastLiveRef in TestDetail.tsx for why this can't
  // just be read off `it.live_tps` at this point.
  const frozenPp = lastLive?.pp;
  const frozenTg = lastLive?.tg;
  const ttftSeconds = ppResult && ppResult.n_prompt > 0 ? ppResult.n_prompt / ppResult.avg_tps : null;
  // spec_drafted/spec_accepted only ever live on the tg row of
  // an MTP item (see fmtSpecDecode's own comment) -- the full
  // "accepted/drafted (rate%)" string goes in the tooltip,
  // the bare percentage in the cell itself to keep the column
  // narrow across the (much more common) non-MTP rows.
  const mtpAcceptTitle = it.mtp === "on" ? fmtSpecDecode(tgResult?.spec_drafted, tgResult?.spec_accepted) : undefined;
  const mtpAcceptPct =
    tgResult?.spec_drafted && tgResult?.spec_accepted != null
      ? (tgResult.spec_accepted / tgResult.spec_drafted) * 100
      : null;
  // Repeat-progress dots for this specific set of parameters,
  // one per repeat regardless of the item's own status --
  // see buildItemRepeatUnits (queued = all grey, done = all
  // solid, running = live per-repeat progress, etc.).
  const statusUnits = buildItemRepeatUnits(it, repeats);
  // M6 -- measured TTFT/E2E.
  const measuredTtftMs = ppResult?.ttft_ms_p50 ?? tgResult?.ttft_ms_p50 ?? null;
  const ttftSampleCount = ppResult?.ttft_n ?? tgResult?.ttft_n ?? null;
  const e2eMs = tgResult?.e2e_ms_mean ?? ppResult?.e2e_ms_mean ?? null;
  return (
    <>
      <tr className="!border-b-0">
        <td className="px-1 py-1.5 align-top text-muted">{it.idx + 1}</td>
        <td className={`px-1 py-1.5 align-top ${it.error ? "text-danger" : "text-muted"}`}>
          {/* Fixed to fit "processing" (the longest single word ever
            shown here) plus a hair of rendering buffer -- multi-word
            phrases like "generating tokens" wrap onto a second line
            via whitespace-normal instead of stretching the column;
            break-words is just a fallback for the rare longer outlier
            (an error message, or "benchmarking" on older
            --progress-less llama-bench builds). */}
          <div className="w-[11ch] whitespace-normal break-words" title={detailTitle}>
            {detailText}
          </div>
        </td>
        <td className="px-1 py-1.5 text-fg">{testTypeLabel(it.n_prompt, it.n_gen)}</td>
        <td className="pl-1 pr-0.5 py-1.5 text-muted">{it.n_prompt}</td>
        <td className="pl-0.5 pr-1 py-1.5 text-muted">{it.n_gen}</td>
        <td className="pl-1 pr-0.5 py-1.5 text-muted">{it.n_threads}</td>
        <td className="pl-0.5 pr-1 py-1.5 text-muted">{it.n_gpu_layers}</td>
        <td className="px-1 py-1.5 text-muted">
          {/* gpu_layers_resident_est is the worker's
            actually-GPU-resident estimate, written on every
            row where it was computable from llama.cpp's own
            post-allocation buffer report (preferred, see
            app/worker/src/bench.ts's parseModelBufferSizes) or
            the VRAM-sample heuristic -- see shared/types.ts's
            ResultRow.gpu_layers_resident_est. The claimed
            gpu_layers_loaded figure is the scheduler's
            pre-allocation plan; the estimate is where the
            weights really landed, so when the two disagree
            (yellow highlight) the claim was only partially
            (or not at all -- the driver silently serving the
            model from system RAM instead of erroring, seen on
            both NVIDIA/CUDA and AMD/Vulkan)
            fulfilled. The cell shows the estimate instead of
            endorsing the claim; the full story goes in the
            tooltip. */}
          {anyResult?.gpu_layers_loaded != null && anyResult?.total_model_layers != null ? (
            anyResult.gpu_layers_resident_est != null &&
            anyResult.gpu_layers_resident_est !== anyResult.gpu_layers_loaded ? (
              <span
                className="text-warning"
                title={
                  `llama.cpp claimed ${anyResult.gpu_layers_loaded}/${anyResult.total_model_layers} layers offloaded to GPU, ` +
                  `but its own post-allocation buffer report shows only ~${anyResult.gpu_layers_resident_est}/${anyResult.total_model_layers} ` +
                  `actually GPU-resident -- the rest of the weights landed in CPU/system memory. ` +
                  `A large gap means the driver may be silently serving the model from system RAM ` +
                  `instead of erroring (seen on both NVIDIA/CUDA and AMD/Vulkan); these speeds can then be CPU-class despite the claim.`
                }
              >
                ~{anyResult.gpu_layers_resident_est}/{anyResult.total_model_layers} ⚠
              </span>
            ) : (
              `${anyResult.gpu_layers_loaded}/${anyResult.total_model_layers}`
            )
          ) : isTerminal ? (
            "n/a"
          ) : (
            "—"
          )}
        </td>
        <td className="px-1 py-1.5 text-muted">{it.n_cpu_moe > 0 ? it.n_cpu_moe : "—"}</td>
        <td className="px-1 py-1.5 text-muted">{it.batch_size}</td>
        <td className="px-1 py-1.5 text-muted">{it.ubatch_size}</td>
        <td className="px-1 py-1.5 text-muted">{it.cache_type_k}</td>
        <td className="px-1 py-1.5 text-muted">{it.cache_type_v}</td>
        <td className="px-1 py-1.5 text-muted">{formatFlashAttn(it.flash_attn)}</td>
        <td className="px-1 py-1.5 text-muted">
          {it.mtp === "on" ? (
            <span title={mtpAcceptTitle}>MTP{mtpAcceptPct != null ? ` ${mtpAcceptPct.toFixed(1)}%` : ""}</span>
          ) : (
            "—"
          )}
        </td>
        <td className="px-1 py-1.5 text-muted">{it.mtp === "on" ? it.n_gpu_layers_draft : "—"}</td>
        <td className="px-1 py-1.5 text-muted">
          {it.mtp !== "on" ? (
            "—"
          ) : anyResult?.gpu_layers_loaded_draft != null && anyResult?.total_model_layers_draft != null ? (
            anyResult.gpu_layers_resident_est_draft != null &&
            anyResult.gpu_layers_resident_est_draft !== anyResult.gpu_layers_loaded_draft ? (
              <span
                className="text-warning"
                title={
                  `llama.cpp claimed ${anyResult.gpu_layers_loaded_draft}/${anyResult.total_model_layers_draft} draft-model layers offloaded to GPU, ` +
                  `but its own post-allocation buffer report shows only ~${anyResult.gpu_layers_resident_est_draft}/${anyResult.total_model_layers_draft} ` +
                  `actually GPU-resident -- the rest landed in CPU/system memory.`
                }
              >
                ~{anyResult.gpu_layers_resident_est_draft}/{anyResult.total_model_layers_draft} ⚠
              </span>
            ) : (
              `${anyResult.gpu_layers_loaded_draft}/${anyResult.total_model_layers_draft}`
            )
          ) : isTerminal ? (
            "n/a"
          ) : (
            "—"
          )}
        </td>
        <td className="px-1 py-1.5">
          {showLivePp ? (
            <span className="text-accent">{it.live_tps!.toFixed(1)}</span>
          ) : ppResult ? (
            <span
              className={resultFlagged(ppResult) ? "text-warning" : "text-fg"}
              title={
                resultFlagTitle(ppResult) ??
                `avg ${ppResult.avg_tps.toFixed(2)} ± ${ppResult.stddev_tps.toFixed(2)} tok/s`
              }
            >
              {ppResult.avg_tps.toFixed(2)}
              {resultFlagged(ppResult) ? " ⚠" : ""}
            </span>
          ) : !isTerminal && frozenPp != null ? (
            <span
              className="text-accent/70"
              title="Last measured prompt-processing speed -- generation is still running, final average isn't in yet"
            >
              {frozenPp.toFixed(1)}
            </span>
          ) : (
            "—"
          )}
        </td>
        <td className="px-1 py-1.5">
          {showLiveTg ? (
            <span className="text-accent">{it.live_tps!.toFixed(1)}</span>
          ) : tgResult ? (
            <span
              className={resultFlagged(tgResult) ? "text-warning" : "text-fg"}
              title={
                resultFlagTitle(tgResult) ??
                `avg ${tgResult.avg_tps.toFixed(2)} ± ${tgResult.stddev_tps.toFixed(2)} tok/s`
              }
            >
              {tgResult.avg_tps.toFixed(2)}
              {resultFlagged(tgResult) ? " ⚠" : ""}
            </span>
          ) : !isTerminal && frozenTg != null ? (
            <span
              className="text-accent/70"
              title="Last measured generation speed -- finalizing this test, final average isn't in yet"
            >
              {frozenTg.toFixed(1)}
            </span>
          ) : (
            "—"
          )}
        </td>
        <td
          className="px-1 py-1.5 text-muted"
          title={
            measuredTtftMs != null
              ? ttftSampleCount === 1
                ? "Measured from the streamed response -- a single-shot cold reading on a context-curve point, deliberately not rendered as a p50/p95"
                : `Measured from the streamed responses -- p50 across ${ttftSampleCount ?? "several"} samples`
              : "Derived: prompt tokens ÷ PP speed -- not a directly measured request latency"
          }
        >
          {measuredTtftMs != null ? (
            <>
              {(measuredTtftMs / 1000).toFixed(2)}s
              {ttftSampleCount === 1 && <span className="ml-0.5 text-[9px] text-muted">1-shot</span>}
            </>
          ) : ttftSeconds != null ? (
            <span title="derived, not measured">~{ttftSeconds.toFixed(2)}s</span>
          ) : (
            "—"
          )}
        </td>
        <td className="px-1 py-1.5 text-muted">{e2eMs != null ? `${(e2eMs / 1000).toFixed(1)}s` : "—"}</td>
        <td className="px-1 py-1.5 text-muted">
          {anyResult?.gpu_clock_mhz_min != null ? `${anyResult.gpu_clock_mhz_min} MHz` : "—"}
        </td>
        <td className="px-1 py-1.5 text-muted">
          {anyResult?.gpu_temp_c_max != null ? `${anyResult.gpu_temp_c_max} °C` : "—"}
        </td>
        <td className="px-1 py-1.5 text-muted">{mem.ramFree}</td>
        <td className="px-1 py-1.5 text-muted">{mem.ramUsedAvg}</td>
        <td className="px-1 py-1.5 text-muted">{mem.ramUsedMax}</td>
        <td className="px-1 py-1.5 text-muted">{mem.ramProcAvg}</td>
        <td className="px-1 py-1.5 text-muted">{mem.ramProcMax}</td>
        <td className="px-1 py-1.5 text-muted">
          <span className="inline-flex items-center gap-0.5">
            {mem.vramTotal}
            <AccuracyIcon
              title={gpuMemoryAccuracyTitle(anyResult?.gpu_memory_total_accuracy, anyResult?.gpu_memory_total_source)}
            />
          </span>
        </td>
        <td className="px-1 py-1.5 text-muted">
          <span className="inline-flex items-center gap-0.5">
            {mem.vramFree}
            <AccuracyIcon
              title={gpuMemoryAccuracyTitle(
                anyResult?.gpu_memory_free_start_accuracy,
                anyResult?.gpu_memory_free_start_source
              )}
            />
          </span>
        </td>
        <td className="px-1 py-1.5 text-muted">
          <span className="inline-flex items-center gap-0.5">
            {mem.vramUsedAvg}
            <AccuracyIcon
              title={gpuMemoryAccuracyTitle(
                anyResult?.gpu_memory_used_avg_accuracy,
                anyResult?.gpu_memory_used_avg_source
              )}
            />
          </span>
        </td>
        <td className="px-1 py-1.5 text-muted">
          <span className="inline-flex items-center gap-0.5">
            {mem.vramUsedMax}
            <AccuracyIcon
              title={gpuMemoryAccuracyTitle(
                anyResult?.gpu_memory_used_peak_accuracy,
                anyResult?.gpu_memory_used_peak_source
              )}
            />
          </span>
        </td>
        <td className="px-1 py-1.5 text-muted">
          <span className="inline-flex items-center gap-0.5">
            {mem.vramProcAvg}
            <AccuracyIcon
              title={gpuMemoryAccuracyTitle(
                anyResult?.gpu_memory_process_avg_accuracy,
                anyResult?.gpu_memory_process_avg_source
              )}
            />
          </span>
        </td>
        <td className="px-1 py-1.5 text-muted">
          <span className="inline-flex items-center gap-0.5">
            {mem.vramProcMax}
            <AccuracyIcon
              title={gpuMemoryAccuracyTitle(
                anyResult?.gpu_memory_process_peak_accuracy,
                anyResult?.gpu_memory_process_peak_source
              )}
            />
          </span>
        </td>
      </tr>
      <tr>
        <td colSpan={MERGED_COLUMN_DEFS.length} className="px-2 pb-1.5 pt-0">
          <StatusCircleStrip units={statusUnits} />
        </td>
      </tr>
    </>
  );
}
