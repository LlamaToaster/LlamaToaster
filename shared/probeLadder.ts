// The context test's search, as pure functions of the loads already made, so
// the whole ladder is testable without a GPU and a stored probe can be replayed
// from its probe_attempts rows. The process/HTTP plumbing that consumes this
// lives in app/worker/src/jobs/probe.ts.
//
// Two answers come out of the same loads:
//
//   target 2, FITS FREE VRAM -- the most layers whose llama.cpp GPU claim stays
//     below what `llama-server --list-devices` reported free before the first
//     load. A claim is buffer sizes, which only grow with layers and with
//     context, so this boundary bisects -- and after two loads at one context
//     the per-layer claim predicts it outright (predictFitNgl).
//
//   target 1, NO SPILL -- the most layers whose GPU memory all stayed in VRAM.
//     Spill does NOT grow steadily with layers: on the RX 6600 XT at 1,024
//     tokens 5 layers spilled 159MiB while 6 spilled nothing, the same at four
//     contexts. So the search finds where spill starts, then loads the two
//     layer counts above the first spilling one, and repeats from any that
//     comes back clean (cleanStep).
//
// Every scenario runs target 2 before target 1, because target 2 caps it: a
// claim larger than free VRAM cannot all sit in VRAM. Nor does spill grow
// steadily with context -- 8 layers spilled at 1k, 2k and 8k and not at 16k --
// so no verdict is carried between contexts. Instead a larger context may never
// use more layers than the smaller one's no-spill answer (the Wizard's ceiling).
//
// Each no-spill answer is loaded a second time (the control), because the first
// load of a session has measured differently from later ones. In the Wizard the
// control runs after the next context's target 2, so other loads sit between
// the two and the next context's ceiling is never taken from an unconfirmed
// answer.
//
// This file picks the next load; the pieces live in probeLadder/: the
// vocabulary, the two targets on the layer axis, each mode's outcome, and the
// context grids.

export * from "./probeLadder/vocabulary.js";
export { computeCtxStops, ctxLadderStops, snapToSafeCtx } from "./probeLadder/ctxGrid.js";
export { predictFitNgl } from "./probeLadder/targets.js";

import {
  PROBE_ANCHOR_NGL,
  PROBE_LADDER_MIN_CTX,
  PROBE_MAX_LOADS,
  type CurveStop,
  type LadderAttempt,
  type LadderInput,
  type LadderRung,
  type ProbeMode,
  type ProbeOutcome,
} from "./probeLadder/vocabulary.js";
import { clamp, ctxLadderStops } from "./probeLadder/ctxGrid.js";
import { fitVerdict, loadsAt } from "./probeLadder/targets.js";
import { fixedOffloadOutcome, frontierOutcome, keepContextOutcome, summarise } from "./probeLadder/outcomes.js";

/** The next load, or null when the ladder is finished or out of budget. */
export function nextLadderRung(input: LadderInput): LadderRung | null {
  const maxLoads = input.maxLoads ?? PROBE_MAX_LOADS;
  if (input.history.length >= maxLoads) return null;
  return probeOutcome(input).next;
}

/**
 * Everything a probe has established so far and what to load next. The search
 * (nextLadderRung) and every display of a probe's result call this same
 * function, so they cannot disagree about what was found.
 */
export function probeOutcome(input: LadderInput): ProbeOutcome {
  const nglMax = Math.max(0, Math.floor(input.nglMax));
  const maxCtx = Math.max(PROBE_LADDER_MIN_CTX, Math.floor(input.maxCtx));
  const history = input.history.filter((h) => h.ngl >= 0 && h.ngl <= nglMax);
  const free = input.freeVramMib ?? null;

  if (input.anchored) {
    const gate = anchorGate(history, input.mode, nglMax, maxCtx, free);
    if (gate) return gate;
  }

  switch (input.mode) {
    case "custom": {
      const ctx = clamp(Math.floor(input.candidateCtx), PROBE_LADDER_MIN_CTX, maxCtx);
      const ngl = clamp(Math.floor(input.candidateNgl), 0, nglMax);
      const loads = loadsAt(history, ctx, ngl);
      if (loads.length === 0) return { next: { ctx, ngl }, clean: null, fit: null };
      const clean = loads.every((h) => h.ok);
      return {
        next: null,
        clean: clean ? { ctx, ngl, control: "none", judged: loads.every((h) => h.placementJudged === true) } : null,
        fit: free != null && loads.some((h) => fitVerdict(h)) ? { ctx, ngl } : null,
      };
    }
    case "keep_context":
      return keepContextOutcome(history, input, nglMax, maxCtx, free);
    case "fixed_offload":
      return fixedOffloadOutcome(history, input, nglMax, maxCtx, free);
    case "frontier":
      return frontierOutcome(history, input, nglMax, maxCtx, free);
  }
}

/**
 * The anchor before anything else. Both loads are needed: the first is what
 * every later load is measured against, the second how far two identical loads
 * differ. A failed anchor ends the probe -- nothing else can be judged -- and
 * one whose claim did not fit free VRAM means nothing fits at any placement.
 * Null once both loads are in and clean: the mode's own search takes over, and
 * counts them as the anchor point's load and control.
 */
function anchorGate(
  history: readonly LadderAttempt[],
  mode: ProbeMode,
  nglMax: number,
  maxCtx: number,
  free: number | null
): ProbeOutcome | null {
  const anchor = { ctx: PROBE_LADDER_MIN_CTX, ngl: Math.min(PROBE_ANCHOR_NGL, nglMax) };
  const loads = loadsAt(history, anchor.ctx, anchor.ngl);
  const failed = loads.find((h) => !h.ok);
  if (failed) {
    const nothingFits = free != null && !failed.inconclusive && fitVerdict(failed) === false;
    if (!nothingFits || mode !== "frontier") return { next: null, clean: null, fit: null };
    const curve: CurveStop[] = ctxLadderStops(maxCtx).map((ctx) => ({
      ctx,
      fit: { value: null, resolved: true, source: ctx === anchor.ctx ? "measured" : "implied" },
      clean: { value: null, resolved: true, source: "implied", control: "none", judged: false },
    }));
    return summarise(curve, null, anchor.ctx);
  }
  if (loads.length < 2) return { next: anchor, clean: null, fit: null, nextIsAnchor: true };
  return null;
}
