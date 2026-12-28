import { keepRow } from "./keepRow";
import type { MarginMode, Settings } from "./settings";

import type { SaveSettings } from "./popupState";
import { $, gb } from "./popupBars";

// The popup's "keep free" levers. A lever under each memory bar. Where it stands is where the model's share
// ends: any amount from 0 up to everything the fit could use, in 0.1 GB steps,
// with a slight pull onto the presets, "in use now" and every whole GB.
// "In use now" follows usage live here; a check freezes it when it starts.

export type KeepId = "ram" | "vram";
interface KeepModel {
  /** The bar's whole size. */
  total: number;
  /** What the fit may fill before anything is kept free: the total, or what is available. */
  base: number;
  /** In use right now: the "in use now" stop. */
  inUse: number;
  mode: MarginMode;
  /** The fixed amount (mode "preset"). */
  fixed: number;
  /** Live in-use is the user's estimate (no worker reading). */
  estimate: boolean;
}
export const keepModels: Record<KeepId, KeepModel | null> = { ram: null, vram: null };
const KEEP_PRESETS: Record<KeepId, number[]> = { ram: [0, 2048, 4096, 6144, 8192], vram: [0, 512, 1024, 1536, 2048] };
const KEEP_STEP = 1024 / 10;
const KEEP_PULL_PX = 4;
export let keepDragging: KeepId | null = null;
const keepRows: Partial<Record<KeepId, ReturnType<typeof keepRow>>> = {};

const keepAmount = (m: KeepModel) => (m.mode === "current" ? m.inUse : m.fixed);
/** Where a stop puts the lever, 0..1 along the bar: "in use now" sits where in-use starts, a fixed amount that far below the base. */
const stopX = (m: KeepModel, stop: number | "current") =>
  m.total > 0 ? Math.max(0, Math.min(1, (stop === "current" ? m.total - m.inUse : m.base - stop) / m.total)) : 0;

export function renderKeep(id: KeepId) {
  const m = keepModels[id];
  const track = $(`${id}Keep`);
  const bar = $(`${id}Bar`);
  track.style.display = m && bar.style.display !== "none" ? "" : "none";
  const [, , keepOff, edgeOff] = bar.children as unknown as HTMLElement[];
  // No model (size unknown): the bar is just empty, with no kept-free part or edge left over.
  keepOff.style.width = m ? keepOff.style.width : "0";
  edgeOff.style.display = m ? "" : "none";
  if (!m) return;
  const keep = keepAmount(m);
  const x = stopX(m, m.mode === "current" ? "current" : m.fixed);
  const [, , keepEl, edge] = bar.children as unknown as HTMLElement[];
  keepEl.style.width = `${(1 - x) * 100}%`;
  edge.style.left = `${x * 100}%`;
  const use = x * m.total; // the bar left of the lever
  const kept = m.mode === "current" && !m.estimate ? `in use · ${gb(keep)}` : gb(keep);
  (keepRows[id] ??= keepRow(track))(x, gb(use), kept);
  // The value is what the model may use, so it grows to the right with the lever and with the
  // Right / Up arrows, as a slider's value should; the text says what is kept free as well.
  track.setAttribute("aria-valuemin", "0");
  track.setAttribute("aria-valuemax", String(+(m.base / 1024).toFixed(1)));
  track.setAttribute("aria-valuenow", String(+(use / 1024).toFixed(1)));
  track.setAttribute("aria-valuetext", `${gb(use)} for the model, ${kept} kept free`);
  track.title =
    m.mode === "current"
      ? "Keeps free what other apps use when a check starts on a page, so the marks don't move as usage changes afterwards."
      : `The model may use ${gb(use)}${m.base < m.total ? " of what is available" : ""}.`;
}

function keepPatch(id: KeepId, choice: number | "current"): Partial<Settings> {
  if (id === "ram")
    return choice === "current" ? { ramMarginMode: "current" } : { ramMarginMode: "preset", ramMarginMib: choice };
  return choice === "current" ? { marginMode: "current" } : { marginMode: "preset", marginMib: choice };
}

/** The pointer's x on the track to a choice: a stop when within a slight pull of it, else a free amount. */
function keepChoiceAt(id: KeepId, m: KeepModel, px: number, width: number): number | "current" {
  const pull = Math.min(KEEP_PULL_PX, (0.2 * width * 1024) / Math.max(m.total, 1)); // at most a fifth of the gap between whole GBs
  const stops: (number | "current")[] = ["current", ...KEEP_PRESETS[id]];
  for (let g = 1024; g < m.base; g += 1024) stops.push(g);
  let best: number | "current" | null = null;
  let bd = pull;
  for (const s of stops) {
    if (s !== "current" && s > m.base) continue;
    const d = Math.abs(stopX(m, s) * width - px);
    if (d < bd) {
      bd = d;
      best = s;
    }
  }
  if (best != null) return best;
  const raw = m.base - (px / width) * m.total;
  return Math.max(0, Math.min(m.base, Math.round(Math.round(raw / KEEP_STEP) * KEEP_STEP)));
}

function setKeep(id: KeepId, choice: number | "current", now: boolean, save: SaveSettings) {
  const m = keepModels[id];
  if (!m) return;
  if (choice === "current") m.mode = "current";
  else {
    m.mode = "preset";
    m.fixed = choice;
  }
  renderKeep(id);
  void save(keepPatch(id, choice), now);
}

export function wireKeep(id: KeepId, save: SaveSettings) {
  const track = $(`${id}Keep`);
  const at = (ev: PointerEvent) => {
    const m = keepModels[id];
    if (!m) return;
    const r = track.getBoundingClientRect();
    setKeep(id, keepChoiceAt(id, m, Math.max(0, Math.min(r.width, ev.clientX - r.left)), r.width), false, save);
  };
  track.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    track.setPointerCapture(e.pointerId);
    track.classList.add("drag");
    keepDragging = id;
    at(e);
  });
  track.addEventListener("pointermove", (e) => {
    if (keepDragging === id) at(e);
  });
  const end = () => {
    if (keepDragging !== id) return;
    keepDragging = null;
    track.classList.remove("drag");
    void save({}, true);
  };
  track.addEventListener("pointerup", end);
  track.addEventListener("pointercancel", end);
  // Arrows: 0.1 GB (Shift: 1 GB). Right gives the model more, as dragging right does.
  track.addEventListener("keydown", (e) => {
    const m = keepModels[id];
    if (!m) return;
    const step = e.shiftKey ? 1024 : KEEP_STEP;
    const cur = keepAmount(m);
    let next: number | null = null;
    if (e.key === "ArrowLeft" || e.key === "ArrowDown") next = cur + step;
    else if (e.key === "ArrowRight" || e.key === "ArrowUp") next = cur - step;
    else if (e.key === "Home") next = m.base;
    else if (e.key === "End") next = 0;
    if (next == null) return;
    e.preventDefault();
    setKeep(id, Math.max(0, Math.min(m.base, Math.round(Math.round(next / KEEP_STEP) * KEEP_STEP))), true, save);
  });
}
