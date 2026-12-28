// The "What if" size lever, shared by the popup and the web page.
//
// Imagined RAM/VRAM: the whole range shows at once. The left half is the
// machine's own size, linear; the right half has the larger sizes on fixed
// log-ish stops (WHATIF_STOPS_GB). With no own size the stops fill the bar.

import { WHATIF_STOPS_GB, type WhatIfScale } from "./settings";
import { h } from "../../shared/markup";
import { render } from "./dom";

export interface WhatIfModel {
  /** This machine's own size, MiB; 0 when not known. */
  own: number;
  /** The right half's stops: the own size first, then every larger step. */
  stops: number[];
  /** The left half: every smaller step up to (and ending with) the own size; empty when there is none. */
  low: number[];
}

const STEP = 1024 / 10;
const PULL_PX = 4;
const MIN_MIB = 1024;

/** "8 GB", "7.5 GB": whole sizes without a trailing ".0". */
const size = (mib: number) => `${+(mib / 1024).toFixed(1)} GiB`;

export function whatIfModel(scale: WhatIfScale, own: number): WhatIfModel {
  const all = WHATIF_STOPS_GB[scale].map((g) => g * 1024);
  const larger = all.filter((s) => s > own + 256);
  const smaller = all.filter((s) => s < own - 256);
  // Nothing known for this card: the slider starts at 1 GB, with 1 and 2 GB before the usual steps.
  const stops = own > 0 ? [own, ...larger] : scale === "vram" ? [1024, 2048, ...larger] : larger;
  return { own, stops, low: own > 0 && smaller.length ? [...smaller, own] : [] };
}

/** A value's place between the stops as a continuous index (log-interpolated). */
function posOf(stops: number[], v: number): number {
  const n = stops.length;
  if (n < 2 || v <= stops[0]) return 0;
  if (v >= stops[n - 1]) return n - 1;
  let i = 0;
  while (stops[i + 1] <= v) i++;
  return i + Math.log(v / stops[i]) / Math.log(stops[i + 1] / stops[i]);
}

/** The value at a continuous index, in sensible round steps; the stops themselves stay exact. */
function valueAt(stops: number[], t: number): number {
  const i = Math.min(stops.length - 2, Math.max(0, Math.floor(t)));
  if (stops.length < 2) return stops[0] ?? 0;
  const v = stops[i] * Math.pow(stops[i + 1] / stops[i], t - i);
  const step = v < 16384 ? 512 : v < 131072 ? 1024 : 8192;
  return Math.min(stops[stops.length - 1], Math.max(stops[0], Math.round(v / step) * step));
}

/** Where stop i sits along the bar: the right half, 50%..100%; with no own size, the whole bar. */
const stopPct = (i: number, n: number, own: number) =>
  (own > 0 ? 50 : 0) + (n > 1 ? (i / (n - 1)) * (own > 0 ? 50 : 100) : 0);

/** Where a value sits along the whole bar, 0..100%: up to the own size the bar is
 * linear (the memory you have, 0..50%); above it the larger stops follow on a log scale. */
function placeOf(m: WhatIfModel, v: number): number {
  if (m.own > 0 && v < m.own) return Math.max(0, v / m.own) * 50;
  return stopPct(posOf(m.stops, v), m.stops.length, m.own);
}

/** Left half, as the keep-free lever moves: 0.1 GB steps, a slight pull onto every whole GB and the own size. */
function linearAt(own: number, px: number, width: number): number {
  const pull = Math.min(PULL_PX, (0.2 * width * 1024) / Math.max(own, 1)); // at most a fifth of the gap between whole GBs
  const toX = (v: number) => (v / own) * width;
  let best: number | null = null;
  let bd = pull;
  const stops = [own];
  for (let g = 1024; g < own; g += 1024) stops.push(g);
  for (const s of stops) {
    const d = Math.abs(toX(s) - px);
    if (d < bd) {
      bd = d;
      best = s;
    }
  }
  if (best != null) return best;
  const raw = (px / width) * own;
  return Math.max(Math.min(MIN_MIB, own), Math.min(own, Math.round(raw / STEP) * STEP));
}

const lowest = (m: WhatIfModel) => (m.own > 0 ? Math.min(MIN_MIB, m.own) : (m.stops[0] ?? 0));

/** Draws the notches, places the lever, sets the slider's aria and fills the value cell. */
export function drawWhatIf(
  parts: { notches: HTMLElement; track: HTMLElement; value: HTMLElement },
  m: WhatIfModel,
  value: number
) {
  const { own, stops, low } = m;
  const notch = (pct: number, cls?: string) => h("i", { class: cls, style: `left:${pct.toFixed(3)}%` });
  render(
    parts.notches,
    ...low
      .slice(0, -1)
      .map((s) => notch((s / own) * 50))
      .concat(stops.map((_, i) => notch(stopPct(i, stops.length, own), i === 0 && own > 0 ? "own" : undefined)))
  );
  const { track } = parts;
  track.querySelector<HTMLElement>(".lever")!.style.left = `${placeOf(m, value)}%`;
  track.setAttribute("aria-valuemin", String(+(lowest(m) / 1024).toFixed(1)));
  track.setAttribute("aria-valuemax", String(+((stops[stops.length - 1] ?? own) / 1024).toFixed(1)));
  track.setAttribute("aria-valuenow", String(+(value / 1024).toFixed(1)));
  track.setAttribute("aria-valuetext", size(value));
  track.setAttribute("aria-disabled", String(!stops.length));

  const span = (tag: string, cls: string, text: string) => {
    const el = document.createElement(tag);
    el.className = cls;
    el.textContent = text;
    return el;
  };
  const x = own > 0 ? value / own : 0;
  if (own > 0)
    parts.value.replaceChildren(
      span("b", "amt", size(value)),
      span("span", "hw", ` · ${x >= 10 ? x.toFixed(0) : x < 0.1 ? +x.toFixed(2) : +x.toFixed(1)}× yours`)
    );
  else if (stops.length && value > 0) parts.value.replaceChildren(span("b", "amt", size(value)));
  else parts.value.replaceChildren(span("span", "hw", "none"));
}

/** Pointer and keyboard on the lever's track. `pick` gets the new size; `final` is false while dragging. */
export function wireWhatIfTrack(
  track: HTMLElement,
  current: () => { model: WhatIfModel; value: number },
  pick: (mib: number, final: boolean) => void
) {
  const at = (clientX: number, final: boolean) => {
    const { own, stops } = current().model;
    if (!stops.length) return;
    const r = track.getBoundingClientRect();
    const f = Math.max(0, Math.min(1, (clientX - r.left) / Math.max(r.width, 1)));
    // Left of the middle: smaller sizes; right of it: larger ones. Smooth, with a pull
    // onto the nearest notch when the lever is within a few pixels of it.
    if (f < 0.5 && own > 0) return pick(linearAt(own, f * r.width, r.width / 2), final);
    // With a size of its own the stops fill the right half; without one they fill the whole bar.
    const t = own > 0 ? (f <= 0.5 ? 0 : (f - 0.5) * 2 * (stops.length - 1)) : f * (stops.length - 1);
    const pxPerStop = (own > 0 ? r.width / 2 : r.width) / Math.max(1, stops.length - 1);
    const near = Math.round(t);
    pick(Math.abs(t - near) * pxPerStop <= PULL_PX ? stops[near] : valueAt(stops, t), final);
  };
  let dragging = false;
  track.addEventListener("pointerdown", (e) => {
    dragging = true;
    track.classList.add("drag");
    track.setPointerCapture(e.pointerId);
    at(e.clientX, false);
  });
  track.addEventListener("pointermove", (e) => {
    if (dragging) at(e.clientX, false);
  });
  const end = (e: PointerEvent) => {
    if (!dragging) return;
    dragging = false;
    track.classList.remove("drag");
    at(e.clientX, true);
  };
  track.addEventListener("pointerup", end);
  track.addEventListener("pointercancel", end);
  track.addEventListener("keydown", (e) => {
    const { model, value: cur } = current();
    const { own, stops } = model;
    if (!stops.length) return;
    // Home / End: the smallest and the largest size, as on a native slider.
    if (e.key === "Home" || e.key === "End") {
      e.preventDefault();
      pick(e.key === "End" ? stops[stops.length - 1] : lowest(model), true);
      return;
    }
    const d =
      e.key === "ArrowRight" || e.key === "ArrowUp" ? 1 : e.key === "ArrowLeft" || e.key === "ArrowDown" ? -1 : 0;
    if (!d) return;
    e.preventDefault();
    // Up to the own size: 0.1 GB (Shift: 1 GB) like the keep-free lever. Above it, notch to notch.
    let next: number;
    if (own > 0 && (cur < own - 1 || (d < 0 && cur <= own + 1))) {
      const step = e.shiftKey ? 1024 : STEP;
      next = Math.max(lowest(model), Math.min(own, Math.round((cur + d * step) / STEP) * STEP));
      if (d > 0 && cur + step >= own) next = own;
    } else {
      next =
        d > 0
          ? (stops.find((s) => s > cur + 1) ?? stops[stops.length - 1])
          : (stops.findLast((s) => s < cur - 1) ?? stops[0]);
    }
    pick(next, true);
  });
}
