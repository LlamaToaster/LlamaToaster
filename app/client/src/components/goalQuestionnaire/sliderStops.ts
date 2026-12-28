// The contexts the target slider can stop at.

import { computeCtxStops } from "../../../../../shared/probeLadder";

// The base stops come from shared/probeLadder.ts, so the slider and the probe
// cannot disagree about what a legal context is.
const FINE_SLIDER_DIVISIONS = 4;

/**
 * The shared stops plus evenly spaced values between each pair, so a
 * hand-built grid can aim at a context between two shared stops.
 */
export function sliderStops(maxCtx: number): number[] {
  const base = computeCtxStops(maxCtx);
  if (base.length < 2) return base;
  const out: number[] = [];
  for (let i = 0; i < base.length - 1; i++) {
    const from = base[i];
    const step = (base[i + 1] - from) / FINE_SLIDER_DIVISIONS;
    for (let d = 0; d < FINE_SLIDER_DIVISIONS; d++) out.push(Math.round(from + step * d));
  }
  out.push(base[base.length - 1]);
  return [...new Set(out.filter((v) => v > 0))].sort((a, b) => a - b);
}
