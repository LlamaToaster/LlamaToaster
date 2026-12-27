import type { ResultRow, TestItem } from "../../types";
import { REPEAT_PROGRESS_RE } from "../StatusPill";
import { RUNNING_ITEM_STATUSES, TERMINAL_ITEM_STATUSES } from "./itemStatus";

/** Each item's last live pp/tg reading, by idx (see lastLiveRef in TestDetail.tsx). */
export type LastLive = Record<number, { pp?: number; tg?: number }>;

// Estimated time to finish every remaining run, recalculated on every
// poll. Preferably sourced from a stable pp/tg tok/s reading (from
// `results`), which only exists once at least one item has finished --
// before that, falls back to the currently-running item's own live/frozen
// reading (see below), since a sweep with a single combination and many
// repeats would otherwise never cross that gate before the run is
// basically over.
export function remainingTime({
  items,
  resultByIdx,
  repeats,
  currentItem,
  lastLive,
}: {
  items: TestItem[];
  resultByIdx: Map<number, ResultRow[]>;
  repeats: number;
  currentItem: TestItem | undefined;
  lastLive: LastLive;
}): { etaMs: number | null; usingLiveFallback: boolean } {
  let ppSpeedSum = 0;
  let ppSpeedCount = 0;
  let tgSpeedSum = 0;
  let tgSpeedCount = 0;
  for (const rs of resultByIdx.values()) {
    const pp = rs.find((r) => r.test_type === "pp");
    const tg = rs.find((r) => r.test_type === "tg");
    if (pp) {
      ppSpeedSum += pp.avg_tps;
      ppSpeedCount++;
    }
    if (tg) {
      tgSpeedSum += tg.avg_tps;
      tgSpeedCount++;
    }
  }
  const avgPpTps = ppSpeedCount > 0 ? ppSpeedSum / ppSpeedCount : null;
  const avgTgTps = tgSpeedCount > 0 ? tgSpeedSum / tgSpeedCount : null;

  // Fallback: no item has finished yet, so borrow the currently-running
  // item's own live reading (the exact value its PP/TG cells are showing --
  // `it.live_tps` for whichever phase is active right now, `lastLive`'s
  // frozen snapshot for the other one). A single in-flight sample is
  // noisier than a multi-repeat average, so this is only used when no real
  // average exists for that phase, and the UI marks it as a rough estimate.
  let usingLiveFallback = false;
  let effectivePpTps = avgPpTps;
  let effectiveTgTps = avgTgTps;
  if (avgPpTps == null && avgTgTps == null && currentItem) {
    const livePp =
      currentItem.status === "processing" && currentItem.live_tps != null
        ? currentItem.live_tps
        : lastLive[currentItem.idx]?.pp;
    const liveTg =
      currentItem.status === "generating" && currentItem.live_tps != null
        ? currentItem.live_tps
        : lastLive[currentItem.idx]?.tg;
    if (livePp != null || liveTg != null) {
      effectivePpTps = livePp ?? null;
      effectiveTgTps = liveTg ?? null;
      usingLiveFallback = true;
    }
  }

  // ttft (prompt tokens ÷ measured pp speed) plus generation time (gen
  // tokens ÷ measured tg speed) -- per-item rather than a flat average
  // seconds-per-run, since sweep combinations can have very different
  // n_prompt/n_gen values.
  const estimateRepeatSeconds = (it: TestItem): number => {
    let s = 0;
    if (it.n_prompt > 0 && effectivePpTps) s += it.n_prompt / effectivePpTps;
    if (it.n_gen > 0 && effectiveTgTps) s += it.n_gen / effectiveTgTps;
    return s;
  };
  let etaMs: number | null = null;
  if (effectivePpTps != null || effectiveTgTps != null) {
    let remainingSeconds = 0;
    for (const it of items) {
      if (TERMINAL_ITEM_STATUSES.has(it.status)) continue;
      let remainingRepeats = repeats;
      if (RUNNING_ITEM_STATUSES.has(it.status)) {
        const match = REPEAT_PROGRESS_RE.exec(it.detail ?? "");
        const doneRepeats = match ? Math.max(0, Number(match[1]) - 1) : 0;
        remainingRepeats = Math.max(0, repeats - doneRepeats);
      }
      remainingSeconds += remainingRepeats * estimateRepeatSeconds(it);
    }
    etaMs = remainingSeconds * 1000;
  }
  return { etaMs, usingLiveFallback };
}
