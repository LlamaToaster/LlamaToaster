import { PROBE_LADDER_MIN_CTX } from "./vocabulary.js";

// --- The context grids -------------------------------------------------------
//
// Two different discrete grids on purpose:
//  - ctxLadderStops: power-of-two doublings from the hard floor up to the
//    model's own ceiling. Every context the probe loads is one of these.
//  - computeCtxStops: a fraction-of-trained-ctx ladder for the CLIENT's own
//    context-target slider display. Unrelated to what the probe tests; kept here
//    only so nothing else has to duplicate it.

/**
 * The discrete context ladder the probe loads: doublings from the hard floor up
 * to the model's own ceiling, which is always included exactly even when it is
 * not itself a power of two -- otherwise the true ceiling could never be reached.
 */
export function ctxLadderStops(maxCtx: number): number[] {
  const ceiling = Math.max(PROBE_LADDER_MIN_CTX, Math.floor(maxCtx));
  const stops: number[] = [];
  for (let v = PROBE_LADDER_MIN_CTX; v < ceiling; v *= 2) stops.push(v);
  stops.push(ceiling);
  return stops;
}

// Roughly 100/75/50/25/12.5/7.5/5/2.5/1% of the model's maximum context, each
// rounded to the nearest power of two and forced strictly below the stop before
// it so two fractions can never collide on the same tick once rounded. The
// client's own context-target slider grid ONLY.
const CTX_STOP_FRACTIONS = [1, 0.75, 0.5, 0.25, 0.125, 0.075, 0.05, 0.025, 0.01];

export function computeCtxStops(maxCtx: number): number[] {
  const out: number[] = [];
  let prev = Infinity;
  for (const frac of CTX_STOP_FRACTIONS) {
    let val = frac === 1 ? maxCtx : Math.pow(2, Math.round(Math.log2(Math.max(maxCtx * frac, 1))));
    val = Math.min(val, maxCtx);
    if (val >= prev) val = prev / 2;
    val = Math.max(1, Math.round(val));
    out.push(val);
    prev = val;
  }
  return out.reverse();
}

export function nearestStopIndex(stops: readonly number[], target: number): number {
  let best = 0;
  let bestDist = Math.abs(target - stops[0]);
  for (let i = 1; i < stops.length; i++) {
    const d = Math.abs(target - stops[i]);
    if (d < bestDist) {
      best = i;
      bestDist = d;
    }
  }
  return best;
}

/**
 * A verified context rounded down to something a slider can express. Every
 * context the ladder loads is already a stop; this exists for results stored
 * before `fine` was removed, which could land between two. Down, never up:
 * rounding a verified ceiling upward would claim a context that was never loaded.
 */
export function snapToSafeCtx(verifiedCtx: number, maxCtx: number): number {
  const stops = ctxLadderStops(maxCtx);
  const below = stops.filter((s) => s <= verifiedCtx);
  return below.length > 0 ? Math.max(...below) : Math.min(verifiedCtx, PROBE_LADDER_MIN_CTX);
}

export function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}
