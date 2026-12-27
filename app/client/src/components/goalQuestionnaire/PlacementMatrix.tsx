// GPU layers against context: the offload slider, the two memory bars and the cards that test a placement.

import { useMemo, useState } from "react";
import { type DualPoolFit, maxAffordableContext, type SuggestionResult } from "../../vramEstimate";
import { PROBE_LADDER_MIN_CTX, PROBE_MAX_LOADS, type ProbeMode, snapToSafeCtx } from "../../../../../shared/probeLadder";
import { ModeCard } from "./ModeCard";
import { PoolBar } from "./PoolBar";
import { TargetsPinGroup } from "./TargetsPinGroup";
import type { ApplyTarget, GoalQuestionnaireProps, PlacementVerifyResult } from "./types";

/**
 * What clicking a card puts on the sliders: its verified rung when it has
 * one, its starting point otherwise. See the call site for why the context
 * is snapped down rather than applied exactly.
 */
function appliedConfig(
  result: PlacementVerifyResult | null,
  start: { ngl: number; ctx: number },
  trainedCtx: number | null,
  targetCtx?: number,
  target: ApplyTarget = "clean"
): { ngl: number; ctx: number } {
  if (!result) return start;
  // Target 2 can exist on a probe that found no no-spill answer and ended
  // "failed"; target 1 only ever comes from a verified one.
  if (target === "fit" && result.status !== "verified" && result.status !== "failed" && result.status !== "failed_oom") return start;
  if (target === "clean" && result.status !== "verified") return start;
  if (target === "fit") {
    const fitCurve = result.fitCurve;
    if (fitCurve && fitCurve.length > 0) {
      const wanted = targetCtx ?? start.ctx;
      const atOrBelow = fitCurve.filter((p) => p.ctx <= wanted);
      const point = atOrBelow.length > 0 ? atOrBelow[atOrBelow.length - 1] : fitCurve[0];
      return { ngl: point.ngl, ctx: point.ctx };
    }
    if (result.fit) return { ngl: result.fit.ngl, ctx: snapToSafeCtx(result.fit.ctx, trainedCtx ?? result.fit.ctx) };
    return start;
  }
  // A curve has no single answer to apply, so it answers the question the user
  // has already asked with the context slider: the measured point at the
  // largest context they are still willing to accept. Applying the curve's own
  // top end instead would routinely set 0 layers, since the largest context
  // that loads is usually the one that put nothing on the GPU.
  if (result.curve && result.curve.length > 0) {
    const wanted = targetCtx ?? start.ctx;
    const atOrBelow = result.curve.filter((p) => p.ctx <= wanted);
    const point = atOrBelow.length > 0 ? atOrBelow[atOrBelow.length - 1] : result.curve[0];
    return { ngl: point.ngl, ctx: point.ctx };
  }
  if (result.verifiedCtxTokens == null) return start;
  return {
    ngl: result.measuredNgl ?? start.ngl,
    ctx: snapToSafeCtx(result.verifiedCtxTokens, trainedCtx ?? result.verifiedCtxTokens),
  };
}

// The three ProbeModes the Targets card can dispatch as -- every pin
// combination except "nothing pinned" (that's the Wizard card instead).
const TARGETS_FAMILY_MODES: ProbeMode[] = ["keep_context", "fixed_offload", "custom"];

// What the Wizard card dispatches as. It used to be "max_gpu", which reports
// ONE placement: the most layers that fit at the cheapest context, then the
// largest context at that placement. "frontier" answers the question that
// single corner cannot -- what context COSTS in layers -- by resolving a layer
// boundary per context stop, and reports the whole staircase.
const WIZARD_MODE: ProbeMode = "frontier";

// The Step-2 fit matrix: an offload slider paired with the context slider
// above it, live dual-pool (VRAM+RAM) indicators, an inaccuracy warning, and
// the Tested-configurations row -- Wizard and Targets, each able to fire a
// real probe at its own starting point.
export function PlacementMatrix({
  placement,
  dualFit,
  suggestions,
  ctx,
  trainedCtx,
  affordability,
  onApplyConfig,
}: {
  placement: NonNullable<GoalQuestionnaireProps["placement"]>;
  dualFit: DualPoolFit | null;
  suggestions: SuggestionResult | null;
  ctx: number;
  trainedCtx: number | null;
  affordability: GoalQuestionnaireProps["affordability"];
  onApplyConfig: (ngl: number, ctx: number) => void;
}) {
  // Two scenarios, not six modes: Wizard is nothing pinned (the frontier
  // search, see WIZARD_MODE); Targets pins context, offload, or both onto
  // whichever underlying ProbeMode answers that combination. Selecting a
  // card IS clicking it; both cards can be queued together, exactly as
  // several of the old six could be -- purely local, ephemeral UI state,
  // same as the set it replaces.
  const [wizardSelected, setWizardSelected] = useState(false);
  const [targetsSelected, setTargetsSelected] = useState(false);
  // Which of the three pin combinations Targets dispatches as -- a single
  // three-way choice (Context / Offload / Both) rather than two independent
  // toggles, since "nothing pinned" isn't a legal Targets state (that
  // combination is the Wizard card instead). Defaulting to context-only
  // matches the old keep_context card's default reading.
  const [targetsPin, setTargetsPin] = useState<"ctx" | "ngl" | "both">("ctx");
  const [running, setRunning] = useState(false);

  const targetsMode: ProbeMode =
    targetsPin === "both" ? "custom" : targetsPin === "ngl" ? "fixed_offload" : "keep_context";
  const selectedScenarioCount = (wizardSelected ? 1 : 0) + (targetsSelected ? 1 : 0);
  const targetsFamilyBusy = TARGETS_FAMILY_MODES.some(
    (m) => placement.verifyResults[m]?.status === "pending" || placement.heldModes.has(m)
  );

  function setPin(which: "ctx" | "ngl" | "both"): void {
    // A probe already running under one pin combination keeps running under
    // that combination's own mode key when the pin changes -- see
    // targetsFamilyBusy below -- so reassigning the pin mid-run would let a
    // second probe fire while the first is still loading the model.
    if (targetsFamilyBusy) return;
    setTargetsPin(which);
  }

  // Suppresses the "might not fit" warning once a real test has already run
  // at exactly this (ngl, ctx) -- a completed result (verified or failed)
  // already answers the question the estimate can only guess at.
  const alreadyTestedCurrentConfig = Object.values(placement.verifyResults).some(
    (r) => r != null && r.status !== "pending" && r.ngl === placement.ngl && r.ctx === ctx
  );

  // Where each mode STARTS. The estimate only picks the starting point; the
  // probe measures the rest, which is the whole reason these are called
  // tested rather than suggested configurations. Modes that search from the
  // user's own placement (everything but max_gpu/max_context) all start at
  // exactly the same (ngl, ctx) shown above -- what differs between them is
  // which axis the search moves, not where it begins; shared/probeLadder.ts's
  // own estimate (estimateSafeNgl/maxAffordableContext) supplies the target
  // those searches bisect TOWARD, computed worker-side once a probe is
  // actually running.
  const modeStarts = useMemo<Record<ProbeMode, { ngl: number; ctx: number }>>(() => {
    const affordable = maxAffordableContext({
      totalMib: affordability?.totalMib ?? 0,
      weightsMib: affordability?.weightsMib ?? null,
      nLayer: placement.kvLayerCount,
      nHeadKv: affordability?.nHeadKv ?? 0,
      headDimK: affordability?.headDimK,
      headDimV: affordability?.headDimV,
      nEmbd: affordability?.nEmbd,
      nHead: affordability?.nHead,
      cacheTypeK: "f16",
      cacheTypeV: "f16",
      slidingWindow: affordability?.slidingWindow,
      trainedCtx,
    });
    // A zero/unknown affordability must not become a zero-token start: fall
    // back to what the user is already looking at rather than a fake number.
    const maxCtxStart = affordable.tokens > 0 ? Math.min(affordable.tokens, trainedCtx ?? affordable.tokens) : ctx;
    return {
      max_gpu: { ngl: placement.nglMax, ctx: PROBE_LADDER_MIN_CTX },
      // Same opening rung as max_gpu -- every layer at the cheapest context --
      // but it carries on across the context ladder instead of stopping at the
      // placement that rung settles on.
      frontier: { ngl: placement.nglMax, ctx: PROBE_LADDER_MIN_CTX },
      // ngl is a placeholder for the payload only: max_context searches for
      // its own starting layer count worker-side (bestNglForMaxContext), so
      // the card renders this one as "searched" rather than as a promise --
      // see ModeCard's own start line.
      max_context: { ngl: placement.ngl, ctx: maxCtxStart },
      keep_context: { ngl: placement.ngl, ctx },
      balanced: { ngl: placement.ngl, ctx },
      fixed_offload: { ngl: placement.ngl, ctx },
      custom: { ngl: placement.ngl, ctx },
    };
  }, [placement, affordability, trainedCtx, ctx]);

  // The Run test button's handler -- fires whichever of the two scenario
  // cards are checked via placement.onRunModes (Benchmark.tsx's runModes),
  // which threads a shared batch root through both of them so they collapse
  // into one Runs-list row instead of each 409ing or becoming its own root.
  // Left checked afterward (not cleared) so re-clicking Run test is a no-op
  // for a scenario already running -- onRunModes itself skips anything
  // still pending. targetsMode is resolved at click time, not selection
  // time, so flipping a pin after checking Targets but before running picks
  // up the new combination.
  async function handleRunTest(): Promise<void> {
    const modes: ProbeMode[] = [];
    if (wizardSelected) modes.push(WIZARD_MODE);
    if (targetsSelected) modes.push(targetsMode);
    if (modes.length === 0) return;
    setRunning(true);
    try {
      await placement.onRunModes(modes, modeStarts);
    } finally {
      setRunning(false);
    }
  }

  const lockedReason =
    placement.locked === "cpu"
      ? "This machine has no GPU — every layer runs on CPU. Nothing to trade here."
      : placement.locked === "unified"
        ? "Metal / shared-memory GPU — VRAM and RAM are the same physical pool, so offload placement costs nothing and buys nothing. Every layer runs on GPU for speed."
        : null;

  return (
    <div className="mt-3 border-t border-border pt-3">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <span className="text-[13.5px] text-fg">
          Placement · GPU ↔ CPU layers
          <small className="mt-0.5 block text-[11px] font-normal text-muted">
            paired with the context above — together they decide what fits
          </small>
        </span>
        <span className="font-mono text-[13.5px] font-bold text-fg">
          {placement.ngl} / {placement.nglMax} layers on GPU
        </span>
      </div>

      <div className="mt-3 px-0.5">
        <input
          type="range"
          min={0}
          max={placement.nglMax}
          step={1}
          value={placement.ngl}
          disabled={placement.locked != null}
          onChange={(e) => placement.onNglChange(Number(e.target.value))}
          aria-label="GPU layers offloaded, CPU/RAM the rest"
          aria-disabled={placement.locked != null}
          className={`w-full ${placement.locked != null ? "cursor-not-allowed opacity-40" : "cursor-pointer"}`}
        />
      </div>
      {lockedReason && <p className="mt-1.5 text-[11px] leading-relaxed text-muted">{lockedReason}</p>}

      {dualFit && (
        <div className="mt-3 flex flex-col gap-2">
          {dualFit.unifiedPool ? (
            <PoolBar label="Unified memory (GPU + CPU)" fit={dualFit.gpu} />
          ) : (
            <>
              <PoolBar label="VRAM" fit={dualFit.gpu} />
              <PoolBar label="RAM" fit={dualFit.cpu} />
            </>
          )}
        </div>
      )}

      <div className="mt-2 flex items-center gap-2 rounded-lg border border-warning/20 bg-warning/5 px-3 py-2 text-[11px] leading-relaxed text-muted">
        <p>
          <b className="text-fg">Estimate only, not a guarantee.</b> Flat per-layer average — weakest for
          Mixture-of-Experts models — and doesn't account for the real compute/scratch buffer, which varies with
          batch size and architecture. Verify below before trusting it for a real run.
          {placement.poolHaircutFrac > 0 && (
            <>
              {" "}
              A recent verify came back short, so free memory above is shown with a{" "}
              {Math.round(placement.poolHaircutFrac * 100)}% safety margin until the next successful verify.
            </>
          )}
        </p>
        {dualFit?.fits === false && suggestions?.outcome === "cannot_run" && !alreadyTestedCurrentConfig && (
          <span
            className="shrink-0 self-center text-[15px] text-danger"
            title="May fail to run. Test results will show the actual outcome."
            aria-label="May fail to run. Test results will show the actual outcome."
          >
            ⚠️
          </span>
        )}
      </div>

      {dualFit?.fits === false && suggestions?.outcome === "unknown" && (
        <p className="mt-3 rounded-lg border border-dashed border-border p-3 text-[12px] leading-relaxed text-muted">
          Not enough data to suggest a fix yet — waiting on a live memory reading from this machine, or this model's
          KV geometry.
        </p>
      )}

      {/* Tested configurations -- always shown, not only when the current
          combo fails to fit. Each card is a real search mode: clicking the
          card body both selects it for the next Run test click (highlighted
          = selected) and moves the sliders to its starting point, or once
          verified, to what it actually proved. */}
      <div className="mt-3 border-t border-border pt-3">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <span className="text-[13.5px] text-fg">
            Tested configurations
            <small className="mt-0.5 block text-[11px] font-normal text-muted">
              the estimate picks where each one starts — testing measures the rest
            </small>
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              title="Selects both cards -- click again to clear the selection. Run test still has to be clicked to actually fire them"
              onClick={() => {
                const bothOn = wizardSelected && targetsSelected;
                setWizardSelected(!bothOn);
                setTargetsSelected(!bothOn);
              }}
              className="rounded-lg border border-accent px-2.5 py-1 text-[11px] font-semibold text-accent hover:bg-accent/10"
            >
              Select all
            </button>
            <button
              type="button"
              title="Runs every checked card -- fired together they collapse into one row on the Runs list, and more can be checked and run again later while these are still going"
              disabled={selectedScenarioCount === 0 || running}
              onClick={() => void handleRunTest()}
              className="rounded-lg bg-accent px-2.5 py-1 text-[11px] font-bold text-accent-fg disabled:opacity-40"
            >
              {running ? "Running…" : `Run test${selectedScenarioCount > 0 ? ` (${selectedScenarioCount})` : ""}`}
            </button>
          </div>
        </div>
        <p className="mt-1.5 text-[11px] leading-relaxed text-muted">
          Every test finds two answers: the most layers whose GPU memory all stays in VRAM (no spill), and the most whose
          llama.cpp claim fits the free VRAM llama-server reports. Each no-spill answer is loaded a second time to confirm it.
        </p>

        {Object.values(placement.verifyResults).some((r) => r?.status === "failed_unsupported") && (
          <p className="mt-1.5 rounded-lg border border-danger/40 bg-danger/10 px-2.5 py-1.5 text-[11px] font-semibold leading-relaxed text-danger">
            This model can't be tested on this machine right now — llama-server rejects its own generated output the
            same way at every placement, so every other card below would just fail identically. See the failing
            card's own message for detail, or the run's log for the raw diagnostic.
          </p>
        )}

        <div className="mt-2 flex flex-wrap gap-2">
          {(() => {
            const wizardStart = modeStarts[WIZARD_MODE];
            const wizardResult = placement.verifyResults[WIZARD_MODE] ?? null;
            const wizardBusy = wizardResult?.status === "pending";
            const wizardHeld = placement.heldModes.has(WIZARD_MODE);
            const targetsStart = modeStarts[targetsMode];
            const targetsResult = placement.verifyResults[targetsMode] ?? null;
            // Targets' identity moves with its pins, but a probe already
            // fired under a PREVIOUS pin combination keeps running under
            // that combination's own mode key -- flipping a pin mid-run
            // does not cancel it. Without targetsFamilyBusy (computed above,
            // over all three pin combinations) the pin toggles would go live
            // again the instant the display remaps to a clean mode key,
            // letting a second probe fire while the first is still loading
            // the model under a different key.
            const targetsBusy = targetsResult?.status === "pending" || targetsFamilyBusy;
            const targetsHeld = placement.heldModes.has(targetsMode);
            // A tested card applies what the probe PROVED, not where it
            // started -- the ladder routinely lands somewhere else on both
            // axes, and the start values are the one thing already known not
            // to be the answer. The context snaps DOWN to a slider stop (a
            // `fine` probe verifies values between two stops, which the
            // slider cannot express); down, never up, so applying never
            // claims a context that wasn't loaded.
            const applyFrom = (
              result: PlacementVerifyResult | null,
              start: { ngl: number; ctx: number },
              target: ApplyTarget = "clean"
            ) => {
              // ctx is the user's own context target -- what a curve result is
              // read against (see appliedConfig).
              const applied = appliedConfig(result, start, trainedCtx, ctx, target);
              onApplyConfig(applied.ngl, applied.ctx);
            };
            return (
              <>
                <ModeCard
                  mode={WIZARD_MODE}
                  label="Wizard"
                  blurb="Nothing pinned: maps how many layers fit at each context, so you can see what context costs rather than one placement."
                  start={wizardStart}
                  selected={wizardSelected}
                  busy={wizardBusy}
                  held={wizardHeld}
                  result={wizardResult}
                  onActivate={() => {
                    if (wizardBusy || wizardHeld) return;
                    setWizardSelected((v) => !v);
                    applyFrom(wizardResult, wizardStart);
                  }}
                  onApplyTarget={(target) => applyFrom(wizardResult, wizardStart, target)}
                  onReset={() => placement.onReset(WIZARD_MODE)}
                />
                <ModeCard
                  mode={targetsMode}
                  label="Targets"
                  blurb={
                    targetsMode === "custom"
                      ? "Both pinned: one load at exactly the sliders above — no search."
                      : targetsMode === "fixed_offload"
                        ? "Offload pinned: searches context at that layer split."
                        : "Context pinned: searches the layer split at that context."
                  }
                  extra={
                    <div onClick={(e) => e.stopPropagation()}>
                      <TargetsPinGroup value={targetsPin} disabled={targetsFamilyBusy} onChange={setPin} />
                    </div>
                  }
                  start={targetsStart}
                  selected={targetsSelected}
                  busy={targetsBusy}
                  held={targetsHeld}
                  result={targetsResult}
                  onActivate={() => {
                    if (targetsBusy || targetsHeld) return;
                    setTargetsSelected((v) => !v);
                    applyFrom(targetsResult, targetsStart);
                  }}
                  onApplyTarget={(target) => applyFrom(targetsResult, targetsStart, target)}
                  onReset={() => placement.onReset(targetsMode)}
                />
              </>
            );
          })()}
        </div>

        <p className="mt-2 text-[11px] leading-relaxed text-muted">
          Testing really loads the model on this machine — up to {PROBE_MAX_LOADS} loads, often 30–60 minutes for the
          Wizard. Results land on the run’s own page, and every load is kept.
        </p>
      </div>
    </div>
  );
}
