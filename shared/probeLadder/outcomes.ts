// What each probe mode concludes from the loads so far, and its next rung.

import {
  PROBE_LADDER_MIN_CTX,
  type BoundaryState,
  type CurveStop,
  type LadderAttempt,
  type LadderInput,
  type LadderRung,
  type ProbeOutcome,
} from "./vocabulary.js";
import { clamp, ctxLadderStops, nearestStopIndex } from "./ctxGrid.js";
import { cleanAt, cleanStep, controlOf, fitStep, fitVerdict, judgedAt } from "./targets.js";

// --- keep_context: context pinned --------------------------------------------

export function keepContextOutcome(
  history: readonly LadderAttempt[],
  input: LadderInput,
  nglMax: number,
  maxCtx: number,
  free: number | null
): ProbeOutcome {
  const ctx = clamp(Math.floor(input.candidateCtx), PROBE_LADDER_MIN_CTX, maxCtx);
  const seed = clamp(Math.floor(input.candidateNgl), 0, nglMax);
  const here = history.filter((h) => h.ctx === ctx);

  let cap = nglMax;
  let fit: LadderRung | null = null;
  if (free != null) {
    const step = fitStep({ history: here, ctx, nglMax, free, ceiling: null, opener: seed });
    if (!step.state.resolved)
      return { next: step.next == null ? null : { ctx, ngl: step.next }, clean: null, fit: null };
    if (step.state.value == null) return { next: null, clean: null, fit: null };
    cap = step.state.value;
    fit = { ctx, ngl: cap };
  }

  const clean = cleanStep({
    cap,
    cleanOf: (n) => cleanAt(here, ctx, n),
    opener: free == null ? seed : null,
  });
  if (!clean.resolved) return { next: clean.next == null ? null : { ctx, ngl: clean.next }, clean: null, fit };
  const answer = clean.value == null ? null : { ctx, ngl: clean.value };
  const control = controlOf(here, answer);
  return {
    next: control === "pending" ? answer : null,
    clean: answer ? { ...answer, control, judged: judgedAt(here, answer) } : null,
    fit,
  };
}

// --- fixed_offload: layers pinned --------------------------------------------

export function fixedOffloadOutcome(
  history: readonly LadderAttempt[],
  input: LadderInput,
  nglMax: number,
  maxCtx: number,
  free: number | null
): ProbeOutcome {
  const ngl = clamp(Math.floor(input.candidateNgl), 0, nglMax);
  const stops = ctxLadderStops(maxCtx);
  const here = history.filter((h) => h.ngl === ngl);
  const seedIdx = nearestStopIndex(stops, clamp(Math.floor(input.candidateCtx), PROBE_LADDER_MIN_CTX, maxCtx));
  const loadsAtIdx = (i: number) => here.filter((h) => h.ctx === stops[i]);

  let capIdx = stops.length - 1;
  let fit: LadderRung | null = null;
  if (free != null) {
    // A claim only grows with context: a fit carries down the stops, a miss up.
    let knownFit = -1;
    const misses: number[] = [];
    stops.forEach((_, i) => {
      const loads = loadsAtIdx(i).filter((h) => !h.inconclusive);
      if (loads.length === 0) return;
      if (loads.some(fitVerdict)) knownFit = Math.max(knownFit, i);
      else misses.push(i);
    });
    // A miss at or below a known fit contradicts it (a flaky load): trust the
    // fit and ignore that miss, but keep every miss above it.
    const firstMiss = Math.min(stops.length, ...misses.filter((i) => i > knownFit));
    const resolved = firstMiss === 0 || knownFit === stops.length - 1 || firstMiss === knownFit + 1;
    if (!resolved) {
      const tried = new Set(here.map((h) => h.ctx));
      let nextIdx: number;
      if (knownFit < 0 && firstMiss === stops.length) nextIdx = seedIdx;
      else if (firstMiss === stops.length) nextIdx = Math.ceil((knownFit + stops.length) / 2);
      else nextIdx = Math.floor((knownFit + firstMiss) / 2);
      nextIdx = clamp(nextIdx, knownFit + 1, firstMiss - 1);
      const next = tried.has(stops[nextIdx]) ? null : { ctx: stops[nextIdx], ngl };
      return { next, clean: null, fit: null };
    }
    if (firstMiss === 0) return { next: null, clean: null, fit: null };
    capIdx = knownFit;
    fit = { ctx: stops[capIdx], ngl };
  }

  const cleanOfIdx = (i: number) => {
    const loads = loadsAtIdx(i);
    return loads.length === 0 ? null : loads.every((h) => h.ok);
  };
  const clean = cleanStep({ cap: capIdx, cleanOf: cleanOfIdx, opener: free == null ? seedIdx : null });
  if (!clean.resolved) return { next: clean.next == null ? null : { ctx: stops[clean.next], ngl }, clean: null, fit };
  const answer = clean.value == null ? null : { ctx: stops[clean.value], ngl };
  const control = controlOf(here, answer);
  return {
    next: control === "pending" ? answer : null,
    clean: answer ? { ...answer, control, judged: judgedAt(here, answer) } : null,
    fit,
  };
}

// --- frontier: the Wizard ------------------------------------------------------

/**
 * Both targets at every context stop, smallest first:
 *
 *   1. target 2 here, capped by target 2 at the stop below. Nothing fits here
 *      means nothing fits above either -- after the pending control below, the
 *      probe ends.
 *   2. the control of the stop below's no-spill answer.
 *   3. target 1 here, capped by target 2 here and by the stop below's no-spill
 *      answer -- a larger context never tries more layers than a smaller one
 *      held clean.
 *
 * The first load at the smallest stop is the estimate's layer count, never
 * every layer: after two loads the claim prediction takes over, and a
 * full-offload load of a model larger than VRAM is the slowest load there is.
 */
export function frontierStops(input: LadderInput, maxCtx: number): number[] {
  if (!input.stops || input.stops.length === 0) return ctxLadderStops(maxCtx);
  const s = [...new Set(input.stops.map((c) => Math.floor(c)))]
    .filter((c) => c >= PROBE_LADDER_MIN_CTX && c <= maxCtx)
    .sort((a, b) => a - b);
  return s.length > 0 ? s : ctxLadderStops(maxCtx);
}

export function minOf(a: number | null, b: number | null): number | null {
  if (a == null) return b;
  if (b == null) return a;
  return Math.min(a, b);
}

export function frontierOutcome(
  history: readonly LadderAttempt[],
  input: LadderInput,
  nglMax: number,
  maxCtx: number,
  free: number | null
): ProbeOutcome {
  const stops = frontierStops(input, maxCtx);
  const explicitStops = !!input.stops && input.stops.length > 0;
  const capAt = (ctx: number): number | null => {
    const c = input.capNgl?.(ctx);
    return c == null ? null : clamp(Math.floor(c), 0, nglMax);
  };
  const curve: CurveStop[] = [];
  const unmeasured = (ctx: number): CurveStop => ({
    ctx,
    fit: free == null ? null : { value: null, resolved: false, source: "unmeasured" },
    clean: { value: null, resolved: false, source: "unmeasured", control: "none", judged: false },
  });
  const finish = (next: LadderRung | null, from: number, nextClaimOnly = false): ProbeOutcome => {
    for (let j = from; j < stops.length; j++) curve.push(unmeasured(stops[j]));
    return { ...summarise(curve, next, null), nextClaimOnly: next != null && nextClaimOnly };
  };
  const estimate = (ctx: number): number | null => {
    if (!input.calculateNgl) return null;
    const safe = clamp(Math.round(input.calculateNgl(ctx)), 0, nglMax);
    return safe;
  };

  for (let i = 0; i < stops.length; i++) {
    const ctx = stops[i];
    const below = i > 0 ? curve[i - 1] : null;
    let fitState: BoundaryState | null = null;

    if (free != null) {
      const ceiling = minOf(below?.fit?.value ?? null, capAt(ctx));
      const seeded = explicitStops ? estimate(ctx) : null;
      const step = fitStep({
        history,
        ctx,
        nglMax,
        free,
        ceiling,
        opener: i === 0 ? estimate(ctx) : seeded != null ? minOf(seeded, ceiling) : ceiling,
      });
      if (!step.state.resolved) {
        curve.push({ ctx, fit: step.state, clean: unmeasured(ctx).clean });
        // Every stop below is resolved by now, so its no-spill answer already
        // bounds target 1 here (step 3's cap).
        const claimOnly =
          below != null && step.next != null && (below.clean.value == null || step.next > below.clean.value);
        return finish(step.next == null ? null : { ctx, ngl: step.next }, i + 1, claimOnly);
      }
      fitState = step.state;
    }

    if (below && below.clean.control === "pending" && below.clean.value != null) {
      curve.push({ ctx, fit: fitState, clean: unmeasured(ctx).clean });
      return finish({ ctx: below.ctx, ngl: below.clean.value }, i + 1);
    }

    if (fitState && fitState.value == null) {
      curve.push({
        ctx,
        fit: fitState,
        clean: { value: null, resolved: true, source: "implied", control: "none", judged: false },
      });
      for (let j = i + 1; j < stops.length; j++) {
        curve.push({
          ctx: stops[j],
          fit: { value: null, resolved: true, source: "implied" },
          clean: { value: null, resolved: true, source: "implied", control: "none", judged: false },
        });
      }
      return summarise(curve, null, ctx);
    }

    const capHere = capAt(ctx);
    const baseCap = below
      ? below.clean.value == null
        ? null
        : Math.min(below.clean.value, fitState?.value ?? nglMax)
      : (fitState?.value ?? nglMax);
    const cap = baseCap == null ? null : capHere == null ? baseCap : Math.min(baseCap, capHere);
    const clean = cleanStep({
      cap,
      cleanOf: (n) => cleanAt(history, ctx, n),
      opener: (i === 0 || explicitStops) && free == null ? estimate(ctx) : null,
    });
    if (!clean.resolved) {
      curve.push({
        ctx,
        fit: fitState,
        clean: { value: clean.value, resolved: false, source: "unmeasured", control: "none", judged: false },
      });
      return finish(clean.next == null ? null : { ctx, ngl: clean.next }, i + 1);
    }
    const answer = clean.value == null ? null : { ctx, ngl: clean.value };
    curve.push({
      ctx,
      fit: fitState,
      clean: {
        value: clean.value,
        resolved: true,
        source: history.some((h) => h.ctx === ctx) ? "measured" : "implied",
        control: controlOf(history, answer),
        judged: judgedAt(history, answer),
      },
    });
  }

  const last = curve[curve.length - 1];
  const next =
    last && last.clean.control === "pending" && last.clean.value != null
      ? { ctx: last.ctx, ngl: last.clean.value }
      : null;
  return summarise(curve, next, null);
}

/** The Wizard's headline answers, plus the whole curve. Target 1's headline --
 * the stored ceiling -- is the largest context whose answer a control confirmed;
 * only when none was confirmed (the budget ran out first) does an unconfirmed
 * one stand in, labelled by its `control`. Target 2 needs no control. */
export function summarise(curve: CurveStop[], next: LadderRung | null, nothingFitsFrom: number | null): ProbeOutcome {
  let confirmed: ProbeOutcome["clean"] = null;
  let unconfirmed: ProbeOutcome["clean"] = null;
  let fit: LadderRung | null = null;
  for (const stop of curve) {
    if (stop.clean.resolved && stop.clean.value != null) {
      const answer = { ctx: stop.ctx, ngl: stop.clean.value, control: stop.clean.control, judged: stop.clean.judged };
      if (stop.clean.control === "confirmed") confirmed = answer;
      else unconfirmed = answer;
    }
    if (stop.fit?.resolved && stop.fit.value != null) fit = { ctx: stop.ctx, ngl: stop.fit.value };
  }
  return { next, clean: confirmed ?? unconfirmed, fit, curve, nothingFitsFrom };
}
