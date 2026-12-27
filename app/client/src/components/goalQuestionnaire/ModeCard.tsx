// One card of the tested configurations: what it searches, and what its last test found.

import type { ReactNode } from "react";
import { Link } from "react-router-dom";
import { type CircleTone, StatusCircle } from "../StatusPill";
import type { ProbeMode } from "../../../../../shared/probeLadder";
import { describeCurve, formatMibShort, formatTestedAt, formatTokens } from "./format";
import type { ApplyTarget, PlacementVerifyResult } from "./types";

// One fixed size for every scenario card, sized for the fullest one
// (Targets, with its pin-group row) so Wizard and Targets always line up
// regardless of which content lines the current one actually has.
const MODE_CARD_HEIGHT = "h-[204px]";
const MODE_CARD_WIDTH = "w-[240px]";

// Maps a card's own status vocabulary onto StatusPill's CircleTone -- the
// same yellow-blink-while-running/yellow-static-while-queued dot used for a
// batched run's progress elsewhere (StatusCircle's "running"/"warn" tones)
// reads consistently here too, and N2 batching means "pending" genuinely
// covers two different situations now: queued behind an earlier batch
// member vs actually loading right now. "untested" (no result yet) has no
// real outcome, so it renders "grey" rather than nothing.
function modeCardCircleTone(result: PlacementVerifyResult | null): CircleTone {
  switch (result?.status) {
    case "pending":
      return result.runStatus === "running" ? "running" : "warn";
    case "verified":
      return "solid";
    case "failed_oom":
    case "failed_unsupported":
    case "failed":
    case "error":
      return "red";
    // Informational, not an error -- see PlacementVerifyResult.status's own
    // comment.
    case "failed_timeout":
      return "warn";
    case "cancelled":
      return "cancelled";
    default:
      return "grey";
  }
}

export function ModeCard({
  mode,
  label,
  blurb,
  extra,
  start,
  selected,
  busy,
  held,
  result,
  onActivate,
  onApplyTarget,
  onReset,
}: {
  /** Which underlying search this card's result/reset/start actually refer
   * to -- Wizard's is fixed at WIZARD_MODE; Targets' moves with its pins. */
  mode: ProbeMode;
  label: string;
  blurb: string;
  /** Targets' pin-choice group, rendered between the title row and the
   * blurb. Its own onClick already stops propagation so choosing a pin
   * doesn't also (de)select the card. */
  extra?: ReactNode;
  start: { ngl: number; ctx: number };
  selected: boolean;
  busy: boolean;
  /** Selected for this "Run test" click, but deliberately not fired yet --
   * runModes is waiting on the first requested mode's own result before
   * deciding whether this one is even worth queuing (see
   * GoalQuestionnaireProps.placement.heldModes' doc comment). */
  held: boolean;
  result: PlacementVerifyResult | null;
  onActivate: () => void;
  /** Applies one of a two-target result's answers without toggling selection. */
  onApplyTarget: (target: ApplyTarget) => void;
  onReset: () => void;
}) {
  const running = result?.status === "pending";
  const failedCapacity = result?.status === "failed" || result?.status === "failed_oom";
  const failedUnsupported = result?.status === "failed_unsupported";
  // Distinct from failedCapacity -- a timeout says nothing about whether
  // this placement actually fits, just that the worker's idle budget ran out
  // (see PlacementVerifyResult.status's own comment), so it gets its own
  // informational label instead of the "✗ didn't fit" one.
  const failedTimeout = result?.status === "failed_timeout";
  const inert = busy || held;
  const startLabel = `from ${start.ngl} layers · ${start.ctx.toLocaleString()} tokens`;
  return (
    <div
      role="button"
      tabIndex={0}
      aria-pressed={selected}
      aria-disabled={inert}
      aria-label={`${label} — runs as ${mode}`}
      title={startLabel}
      onClick={onActivate}
      onKeyDown={(e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          onActivate();
        }
      }}
      className={`flex ${MODE_CARD_HEIGHT} ${MODE_CARD_WIDTH} shrink-0 flex-col gap-1 rounded-lg border p-2.5 transition-colors ${
        inert ? "cursor-not-allowed" : "cursor-pointer"
      } ${selected ? "border-accent bg-accent/10" : "border-border bg-surface hover:border-accent/40"}`}
    >
      <div className="flex items-start justify-between gap-1">
        <span className="flex min-w-0 items-center gap-1.5 text-[11.5px] font-semibold text-fg">
          <StatusCircle tone={held ? "warn" : modeCardCircleTone(result)} />
          <span className="truncate">{label}</span>
        </span>
        {result && !running && (
          <button
            type="button"
            title="Clear this card's result"
            aria-label={`Reset ${label}`}
            onClick={(e) => {
              e.stopPropagation();
              onReset();
            }}
            className="shrink-0 rounded text-[13px] leading-none text-muted hover:text-fg"
          >
            ×
          </button>
        )}
      </div>
      {extra}
      <span className="text-[10.5px] leading-relaxed text-muted">{blurb}</span>
      <div className="flex-1">
        {held && (
          <span className="block font-mono text-[10.5px] text-muted">waiting on the first test's result…</span>
        )}
        {running && (
          <span className="block font-mono text-[10.5px] text-muted">
            {result?.liveDetail ?? (result?.runStatus === "scheduled" ? "queued, waiting its turn…" : "starting…")}
          </span>
        )}
        {(result?.status === "verified" || failedCapacity) && result && (result.fit !== undefined || result.fitCurve) && (
          <TwoTargetResult result={result} onApply={onApplyTarget} />
        )}
        {result?.unfinishedFrom != null && (
          <span
            className="block font-mono text-[10.5px] text-warning"
            title="The load budget ran out before the search reached this context. Raise the probe load budget in admin settings to map the rest."
          >
            budget ran out at {formatTokens(result.unfinishedFrom)}
          </span>
        )}
        {result?.status === "verified" && result.fit === undefined && !result.fitCurve && (
          <span className="block font-mono text-[11px] font-semibold text-success">
            {result.curve && result.curve.length > 0 ? (
              <span title="The layer split measured at each context. Clicking this card applies the point at your current context target.">
                ✓ {describeCurve(result.curve)}
              </span>
            ) : (
              <>
                ✓ {(result.verifiedCtxTokens ?? result.ctx).toLocaleString()} tokens
                {result.measuredNgl != null ? ` · ${result.measuredNgl} layers` : ""}
              </>
            )}
          </span>
        )}
        {failedCapacity && result?.fit === undefined && !result?.fitCurve && (
          <span className="block font-mono text-[11px] font-semibold text-danger">✗ didn’t fit</span>
        )}
        {/* The warning banner over the cards already carries the full
            message once -- repeating it per card is redundant. This just
            matches failedCapacity's own terse label; the "Test ↗" link
            below (same as any other terminal card) is where the detail is. */}
        {failedUnsupported && (
          <span className="block font-mono text-[11px] font-semibold text-danger">✗ can't be tested</span>
        )}
        {failedTimeout && (
          <span className="block font-mono text-[11px] font-semibold text-warning">⏱ timed out</span>
        )}
        {result?.status === "cancelled" && (
          <span className="block font-mono text-[11px] font-semibold text-muted">■ stopped before finishing</span>
        )}
        {result?.status === "error" && <span className="block text-[10.5px] text-danger">Error — {result.detail ?? "unknown"}</span>}
        {result?.status === "verified" && (result.measuredVramPeakMib != null || result.measuredRamPeakMib != null) && (
          <span className="mt-0.5 block font-mono text-[10.5px] text-muted">
            needed: {formatMibShort(result.measuredVramPeakMib)} VRAM · {formatMibShort(result.measuredRamPeakMib)} RAM
          </span>
        )}
        {result?.testId && (
          <span className="mt-0.5 block font-mono text-[10.5px] text-muted">
            <Link to={`/tests/${result.testId}`} onClick={(e) => e.stopPropagation()} className="text-accent hover:underline">
              Test ↗
            </Link>
            {result.testedAt != null ? ` · ${formatTestedAt(result.testedAt)}` : ""}
          </span>
        )}
      </div>
    </div>
  );
}

// A two-target result: both answers, each its own apply button. Clicking the
// card itself still applies the no-spill answer, as it always has.
function TwoTargetResult({
  result,
  onApply,
}: {
  result: PlacementVerifyResult;
  onApply: (target: ApplyTarget) => void;
}) {
  const short = (v: number) => (v >= 1024 && v % 1024 === 0 ? `${v / 1024}k` : v.toLocaleString());
  const single = (p: { ctx: number; ngl: number }) => `${p.ngl} layers @ ${short(p.ctx)}`;
  const clean =
    result.curve && result.curve.length > 0
      ? describeCurve(result.curve)
      : result.verifiedCtxTokens != null && result.measuredNgl != null
        ? single({ ctx: result.verifiedCtxTokens, ngl: result.measuredNgl })
        : null;
  const fit = result.fitCurve && result.fitCurve.length > 0 ? describeCurve(result.fitCurve) : result.fit ? single(result.fit) : null;
  const row = (target: ApplyTarget, label: string, text: string | null, title: string) => (
    <button
      type="button"
      disabled={text == null}
      title={text == null ? undefined : title}
      onClick={(e) => {
        e.stopPropagation();
        onApply(target);
      }}
      className="block w-full truncate rounded text-left font-mono text-[10.5px] font-semibold text-success hover:underline disabled:cursor-default disabled:text-muted disabled:no-underline"
    >
      {text == null ? `✗ ${label}: none` : `✓ ${label}: ${text}`}
    </button>
  );
  return (
    <>
      {row(
        "clean",
        "no spill",
        clean,
        "Apply the most offload whose GPU memory all stayed in VRAM" + (result.curve ? ", at your context target." : ".")
      )}
      {row(
        "fit",
        "fits VRAM",
        fit,
        "Apply the most offload whose llama.cpp GPU claim stayed below the free VRAM --list-devices reported" +
          (result.fitCurve ? ", at your context target." : ".")
      )}
    </>
  );
}
