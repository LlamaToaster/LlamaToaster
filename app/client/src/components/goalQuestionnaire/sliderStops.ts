// The contexts the target slider can stop at.

import { computeCtxStops } from "../../../../../shared/probeLadder";

// The context-target slider stops now live in shared/probeLadder.ts, so the
// slider and the probe cannot disagree about what a legal context is --
// "Basic" granularity is defined as exactly this list.
const FINE_SLIDER_DIVISIONS = 4;

/**
 * The slider's own stops. "coarse" is the shared list unchanged; "fine" adds
 * evenly spaced values between each pair so the Custom Test page can express a
 * context the Benchmark page's coarser slider cannot.
 */
export function sliderStops(maxCtx: number, granularity: "coarse" | "fine"): number[] {
  const base = computeCtxStops(maxCtx);
  if (granularity === "coarse" || base.length < 2) return base;
  const out: number[] = [];
  for (let i = 0; i < base.length - 1; i++) {
    const from = base[i];
    const step = (base[i + 1] - from) / FINE_SLIDER_DIVISIONS;
    for (let d = 0; d < FINE_SLIDER_DIVISIONS; d++) out.push(Math.round(from + step * d));
  }
  out.push(base[base.length - 1]);
  return [...new Set(out.filter((v) => v > 0))].sort((a, b) => a - b);
}
