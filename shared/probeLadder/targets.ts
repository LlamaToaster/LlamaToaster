// The two answers on the layer axis: target 2 (the claim fits free VRAM) and
// target 1 (nothing spills), as functions of the loads already made.

import type { BoundaryState, CleanState, LadderAttempt, LadderRung } from "./vocabulary.js";
import { clamp } from "./ctxGrid.js";

// --- Verdicts ---------------------------------------------------------------

export function loadsAt(history: readonly LadderAttempt[], ctx: number, ngl: number): LadderAttempt[] {
  return history.filter((h) => h.ctx === ctx && h.ngl === ngl);
}

/** Target 2's verdict. A load with no claim reading (a build that printed no
 * buffer sizes) falls back to its spill verdict rather than stalling. */
export function fitVerdict(h: LadderAttempt): boolean {
  return h.fitsFree ?? h.ok;
}

/** Target 1's verdict at one point: clean only when EVERY load there was clean,
 * so a control that spills overturns the first reading. Null when never loaded. */
export function cleanAt(history: readonly LadderAttempt[], ctx: number, ngl: number): boolean | null {
  const loads = loadsAt(history, ctx, ngl);
  return loads.length === 0 ? null : loads.every((h) => h.ok);
}

// --- Target 2 on the layer axis ---------------------------------------------

/**
 * Target 2 at one context. A load that fits carries DOWN the context axis and
 * one that does not carries UP it, because a claim only grows with context --
 * and `ceiling` (the answer at the context below) caps it from above.
 *
 * Next load, in order of preference: the claim prediction inside what is still
 * open; the caller's opener when nothing has been loaded here yet; bisection.
 */
export function fitStep(input: {
  history: readonly LadderAttempt[];
  ctx: number;
  nglMax: number;
  free: number;
  ceiling: number | null;
  opener: number | null;
}): { state: BoundaryState; next: number | null } {
  const { ctx, nglMax, free } = input;
  // An inconclusive load is still "tried" (it is never offered again), but it
  // decides nothing about the claim.
  const history = input.history.filter((h) => !h.inconclusive);
  const fits = history.filter((h) => h.ctx >= ctx && fitVerdict(h)).map((h) => h.ngl);
  const misses = history.filter((h) => h.ctx <= ctx && !fitVerdict(h)).map((h) => h.ngl);
  if (input.ceiling != null) misses.push(input.ceiling + 1);
  const knownFit = fits.length > 0 ? Math.max(...fits) : null;
  const missesAbove = misses.filter((m) => knownFit == null || m > knownFit);
  const firstMiss = missesAbove.length > 0 ? Math.min(...missesAbove) : null;

  const hereDecides = (n: number | null) => history.some((h) => h.ctx === ctx && (n == null || h.ngl === n));
  if (firstMiss === 0) {
    return { state: { value: null, resolved: true, source: hereDecides(0) ? "measured" : "implied" }, next: null };
  }
  if (knownFit != null && (knownFit >= nglMax || firstMiss === knownFit + 1)) {
    const measured = history.some((h) => h.ctx === ctx && (h.ngl === knownFit || h.ngl === firstMiss));
    return { state: { value: knownFit, resolved: true, source: measured ? "measured" : "implied" }, next: null };
  }

  const tried = new Set(input.history.filter((h) => h.ctx === ctx).map((h) => h.ngl));
  const lo = knownFit ?? -1;
  const hi = Math.min(firstMiss ?? nglMax + 1, nglMax + 1);
  const open = (n: number) => n > lo && n < hi && !tried.has(n);
  const state: BoundaryState = { value: knownFit, resolved: false, source: "unmeasured" };

  const guided = claimGuidedNgl(predictFitNgl(history, ctx, free), knownFit, firstMiss, nglMax, tried);
  if (guided != null) return { state, next: guided };
  if (tried.size === 0 && input.opener != null) {
    const opener = clamp(Math.round(input.opener), lo + 1, hi - 1);
    if (open(opener)) return { state, next: opener };
  }
  const mid = clamp(Math.floor((lo + hi) / 2), lo + 1, hi - 1);
  if (open(mid)) return { state, next: mid };
  for (let n = hi - 1; n > lo; n--) if (open(n)) return { state, next: n };
  return { state, next: null };
}

/**
 * Target 2's boundary at one context, predicted from claims already measured:
 * the most layers whose claim would stay below the free VRAM, or -1 when not
 * even 0 would. Null until two loads at one context give a per-layer cost.
 *
 * A claim is buffer sizes, so it is close to linear in layers -- ~405MiB a layer
 * on the RX 6600 XT sweep, a little more for the output layer. The prediction
 * extrapolates from the measured rung nearest the free line, so every load
 * sharpens it where it matters. Between two measured contexts the fixed part of
 * the claim (KV cache, compute buffer) is interpolated linearly; beyond them it
 * is extrapolated, and with only one context measured it is assumed not to grow,
 * which errs toward too many layers -- one failing load, never a missed one.
 *
 * Only ever a seed (claimGuidedNgl): every boundary it names is still loaded.
 */
export function predictFitNgl(history: readonly LadderAttempt[], ctx: number, freeVramMib: number): number | null {
  const byCtx = new Map<number, { ngl: number; claim: number }[]>();
  for (const h of history) {
    if (h.claimedMib == null || !(h.claimedMib > 0)) continue;
    byCtx.set(h.ctx, [...(byCtx.get(h.ctx) ?? []), { ngl: h.ngl, claim: h.claimedMib }]);
  }
  let perLayer: number | null = null;
  let span = 0;
  for (const rungs of byCtx.values()) {
    const low = rungs.reduce((a, b) => (b.ngl < a.ngl ? b : a));
    const high = rungs.reduce((a, b) => (b.ngl > a.ngl ? b : a));
    if (high.ngl - low.ngl > span) {
      span = high.ngl - low.ngl;
      perLayer = (high.claim - low.claim) / span;
    }
  }
  if (perLayer == null) {
    // One load only: its whole claim over its layer count overstates the cost
    // of a layer (the claim also holds the KV cache and compute buffer), so this
    // answer errs LOW -- the next load then fits, and two loads give the slope.
    const one = history.find((h) => h.ctx === ctx && h.ngl > 0 && h.claimedMib != null && h.claimedMib > 0);
    return one ? Math.ceil((freeVramMib * one.ngl) / one.claimedMib!) - 1 : null;
  }
  if (!(perLayer > 0)) return null;
  const slope = perLayer;

  const fixedPartAt = (c: number): number => {
    const rungs = byCtx.get(c)!;
    const nearest = rungs.reduce((a, b) => (Math.abs(freeVramMib - b.claim) < Math.abs(freeVramMib - a.claim) ? b : a));
    return nearest.claim - slope * nearest.ngl;
  };
  const measured = [...byCtx.keys()].sort((a, b) => a - b);
  let fixed: number;
  if (byCtx.has(ctx)) {
    fixed = fixedPartAt(ctx);
  } else {
    const below = measured.filter((c) => c < ctx);
    const above = measured.filter((c) => c > ctx);
    const pair =
      below.length > 0 && above.length > 0
        ? [below[below.length - 1], above[0]]
        : below.length >= 2
          ? below.slice(-2)
          : above.length >= 2
            ? above.slice(0, 2)
            : null;
    if (pair) {
      const [c1, c2] = pair;
      const f1 = fixedPartAt(c1);
      fixed = f1 + ((fixedPartAt(c2) - f1) * (ctx - c1)) / (c2 - c1);
    } else {
      fixed = fixedPartAt(measured[0]);
    }
  }
  return Math.ceil((freeVramMib - fixed) / slope) - 1;
}

/**
 * The layer count a prediction says to load next, inside what is still open:
 * above the most layers known to fit, below the fewest known not to. Once a
 * predicted boundary has been loaded and fit, the open interval starts one above
 * it, so the next move tests that neighbour and closes the bracket in two loads.
 * A prediction more than a layer outside the open interval has been contradicted
 * by real loads, and the caller bisects instead.
 */
export function claimGuidedNgl(
  predicted: number | null,
  knownFit: number | null,
  knownMiss: number | null,
  nglMax: number,
  tried: Set<number>
): number | null {
  if (predicted == null) return null;
  const lo = (knownFit ?? -1) + 1;
  const hi = Math.min(nglMax, (knownMiss ?? nglMax + 1) - 1);
  if (hi < lo || predicted < lo - 1 || predicted > hi + 1) return null;
  const target = clamp(predicted, lo, hi);
  return tried.has(target) ? null : target;
}

// --- Target 1 ----------------------------------------------------------------

/**
 * Target 1 on one axis, over the positions 0..cap (layer counts, or indices
 * into the context stops). `cleanOf(p)` is the verdict at a position: true
 * clean, false spilled, null never loaded.
 *
 * With A the highest clean position loaded and S the lowest spilling one above
 * it: bisect between them until S is A+1 -- where spill starts -- then load
 * A+2 and A+3. If one comes back clean it becomes A and the same rule runs
 * again from there; once A+1..A+3 (those not above the cap) all spilled, A is
 * the answer. A clean island more than two positions above spill is missed on
 * purpose: finding every one means loading everything below the cap.
 *
 * Nothing loaded yet: the opener if given, else the cap itself -- which in the
 * Wizard is the context below's answer, usually clean again in one load.
 */
export function cleanStep(input: {
  cap: number | null;
  cleanOf: (p: number) => boolean | null;
  opener?: number | null;
}): {
  value: number | null;
  resolved: boolean;
  next: number | null;
} {
  const { cap, cleanOf } = input;
  if (cap == null || cap < 0) return { value: null, resolved: true, next: null };

  let highestClean = -1;
  let anyLoaded = false;
  for (let p = 0; p <= cap; p++) {
    const v = cleanOf(p);
    if (v != null) anyLoaded = true;
    if (v === true) highestClean = p;
  }
  if (!anyLoaded) {
    const opener = input.opener != null ? clamp(Math.round(input.opener), 0, cap) : cap;
    return { value: null, resolved: false, next: opener };
  }
  const value = highestClean >= 0 ? highestClean : null;
  if (highestClean === cap) return { value, resolved: true, next: null };

  let lowestSpillAbove: number | null = null;
  for (let p = highestClean + 1; p <= cap; p++) {
    if (cleanOf(p) === false) {
      lowestSpillAbove = p;
      break;
    }
  }
  if (lowestSpillAbove == null) {
    // Nothing loaded above the highest clean position: grow toward the cap.
    return { value, resolved: false, next: Math.ceil((highestClean + cap + 1) / 2) };
  }
  if (lowestSpillAbove > highestClean + 1) {
    return { value, resolved: false, next: Math.floor((highestClean + lowestSpillAbove) / 2) };
  }
  for (const p of [highestClean + 2, highestClean + 3]) {
    if (p <= cap && cleanOf(p) == null) return { value, resolved: false, next: p };
  }
  return { value, resolved: true, next: null };
}

export function controlOf(history: readonly LadderAttempt[], rung: LadderRung | null): CleanState["control"] {
  if (rung == null) return "none";
  return loadsAt(history, rung.ctx, rung.ngl).length >= 2 ? "confirmed" : "pending";
}

export function judgedAt(history: readonly LadderAttempt[], rung: LadderRung | null): boolean {
  if (rung == null) return false;
  const loads = loadsAt(history, rung.ctx, rung.ngl);
  return loads.length > 0 && loads.every((h) => h.placementJudged === true);
}
