// The context slider's scale and tick labels. Pure arithmetic with no chrome.*
// access, so its tests (ctxSlider.test.ts) run under plain vitest.

import { h, type MarkupElement } from "../../shared/markup";

/** Labelled anchor points (tokens); the slider itself is continuous between them. */
export const CTX_STOPS = [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576, 10485760];
export const CTX_MIN = CTX_STOPS[0];
export const CTX_MAX = CTX_STOPS[CTX_STOPS.length - 1];
/** 1k..1M takes 100 positions per doubling. The 1M..10M stretch is rare (Llama 4
 * Scout, Mistral Nemo's header) and gets one short segment at the end. */
const PER_DOUBLING = 100;
const MAIN_END = (CTX_STOPS.length - 2) * PER_DOUBLING; // 1M
const TAIL = 70;
export const CTX_SLIDER_MAX = MAIN_END + TAIL;
const MAIN_MAX = CTX_STOPS[CTX_STOPS.length - 2];
/** Within this many positions of an anchor the thumb snaps to it (the anchors are "magnetic"). */
const SNAP_RADIUS = 12;
const TAIL_SNAP = 6;

/** Where each labelled anchor sits on the slider. */
export function stopPositions(): number[] {
  return CTX_STOPS.map((_, i) => (i < CTX_STOPS.length - 1 ? i * PER_DOUBLING : CTX_SLIDER_MAX));
}

// Between two anchors' magnetic zones the stretch is spread over the positions left outside the
// zones, so stepping out of a zone moves on by one step instead of jumping past the values the zone
// covered (before, 120k showed for two positions and 136k never did).
const between = (pos: number, start: number, span: number, snap: number) => (pos - start - snap) / (span - 2 * snap);
const betweenPos = (t: number, start: number, span: number, snap: number) => start + snap + t * (span - 2 * snap);

export function ctxFromSlider(pos: number): number {
  if (pos > MAIN_END) {
    if (CTX_SLIDER_MAX - pos <= TAIL_SNAP) return CTX_MAX;
    if (pos - MAIN_END <= TAIL_SNAP) return MAIN_MAX;
    const raw = MAIN_MAX * (CTX_MAX / MAIN_MAX) ** between(pos, MAIN_END, TAIL, TAIL_SNAP);
    return Math.min(CTX_MAX, Math.round(raw / 131072) * 131072);
  }
  const nearest = Math.round(pos / PER_DOUBLING);
  if (Math.abs(pos - nearest * PER_DOUBLING) <= SNAP_RADIUS) return CTX_STOPS[nearest];
  const from = Math.floor(pos / PER_DOUBLING);
  const raw = CTX_MIN * 2 ** (from + between(pos, from * PER_DOUBLING, PER_DOUBLING, SNAP_RADIUS));
  const step = raw < 8192 ? 256 : raw < 65536 ? 1024 : 8192;
  return Math.min(MAIN_MAX, Math.max(CTX_MIN, Math.round(raw / step) * step));
}

/** The position that shows `ctx`: an anchor's own position, else the inverse of ctxFromSlider's stretch. */
export function sliderFromCtx(ctx: number): number {
  const c = Math.min(CTX_MAX, Math.max(CTX_MIN, ctx));
  if (c > MAIN_MAX) {
    if (c === CTX_MAX) return CTX_SLIDER_MAX;
    return Math.round(betweenPos(Math.log(c / MAIN_MAX) / Math.log(CTX_MAX / MAIN_MAX), MAIN_END, TAIL, TAIL_SNAP));
  }
  const x = Math.log2(c / CTX_MIN);
  const from = Math.floor(x + 1e-9);
  if (x - from < 1e-9) return from * PER_DOUBLING;
  return Math.round(betweenPos(x - from, from * PER_DOUBLING, PER_DOUBLING, SNAP_RADIUS));
}

export function ctxLabel(ctx: number): string {
  if (ctx >= 1048576) return `${+(ctx / 1048576).toFixed(2)}M`;
  return `${+(ctx / 1024).toFixed(2)}k`;
}

/** Tick labels placed where the slider thumb actually sits (22px thumb inside a
 * 1px track border: its centre travels from 12px to W-12). Up to maxPos only
 * (a slider capped at a model's maximum shows the ticks it can reach). */
export function ticksNodes(maxPos = CTX_SLIDER_MAX): MarkupElement[] {
  const pos = stopPositions();
  return (
    CTX_STOPS.map((c, i) => [c, pos[i]] as const)
      .filter(([, p]) => p <= maxPos)
      // The last two anchors sit close together: the 10M label hangs right of its tick.
      .map(([c, p]) =>
        h(
          "span",
          {
            class: c === CTX_MAX ? "tail" : "",
            "data-ctx": c,
            style: `left: calc(12px + (100% - 24px) * ${p / maxPos})`,
          },
          ctxLabel(c)
        )
      )
  );
}

/** On a narrow scale the labels run into each other ("64k128k256k"): hide (with `cls`) every label
 *  that would touch the one before it, keeping the first and last. Dots stay. Call on resize. */
export function thinTicks(ticks: HTMLElement, cls: string, gap = 4): void {
  const spans = [...ticks.querySelectorAll<HTMLElement>("span")];
  if (spans.length < 3) return;
  // offsetLeft ignores the translateX(-50%): it is the label's centre.
  const box = (s: HTMLElement) => [s.offsetLeft - s.offsetWidth / 2, s.offsetLeft + s.offsetWidth / 2];
  const last = spans[spans.length - 1]!;
  const lastLeft = box(last)[0]!;
  let right = -Infinity;
  for (const s of spans) {
    const [l, r] = box(s);
    const show = s === last || (l! - right >= gap && r! <= lastLeft - gap);
    s.classList.toggle(cls, !show);
    if (show) right = r!;
  }
}
