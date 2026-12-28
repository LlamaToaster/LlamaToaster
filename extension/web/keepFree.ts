import { keepRow } from "../src/keepRow";
import { machine } from "./machine";
import { $, gb, prefs, render, savePrefs } from "./page";

/* ---------- keep free: the popup's lever under each memory bar ---------- */

// A page can't see what other apps use, so the whole bar is the memory you
// typed; the lever marks where the model's share ends and the dimmed part to
// its right is kept free. Stops pull the lever as in the popup.
type KeepId = "ram" | "vram";
const KEEP_PRESETS: Record<KeepId, number[]> = { ram: [0, 2048, 4096, 6144, 8192], vram: [0, 512, 1024, 1536, 2048] };
const KEEP_STEP = 1024 / 10;
const KEEP_PULL_PX = 4;
const keepRows: Partial<Record<KeepId, ReturnType<typeof keepRow>>> = {};
const keepKey = (id: KeepId) => (id === "ram" ? "keepRamGb" : "keepVramGb") as "keepRamGb" | "keepVramGb";

function keepTotalMib(id: KeepId): number {
  if (id === "ram") return prefs.ramGb * 1024;
  const mem = machine();
  return mem.kind === "cpu" || mem.vramUnknown ? 0 : mem.deviceTotalMib;
}

export function renderKeep(id: KeepId) {
  const total = keepTotalMib(id);
  const bar = $(`${id}Bar`);
  const track = $(`${id}Keep`);
  const shown = total > 0;
  bar.style.display = track.style.display = shown ? "" : "none";
  if (!shown) return;
  const keep = Math.min(total, prefs[keepKey(id)] * 1024);
  const x = Math.max(0, Math.min(1, (total - keep) / total));
  const [keepEl, edge] = bar.children as unknown as HTMLElement[];
  keepEl.style.width = `${(1 - x) * 100}%`;
  edge.style.left = `${x * 100}%`;
  const use = total - keep;
  (keepRows[id] ??= keepRow(track))(x, gb(use), gb(keep));
  // As in the popup: the value is what the model may use, so it grows to the right.
  track.setAttribute("aria-valuemin", "0");
  track.setAttribute("aria-valuemax", String(+(total / 1024).toFixed(1)));
  track.setAttribute("aria-valuenow", String(+(use / 1024).toFixed(1)));
  track.setAttribute("aria-valuetext", `${gb(use)} for the model, ${gb(keep)} kept free`);
  track.title = `The model may use ${gb(use)}.`;
}

function setKeep(id: KeepId, mib: number) {
  prefs[keepKey(id)] = Math.round(mib / KEEP_STEP) / 10;
  savePrefs();
  render();
}

export function wireKeep(id: KeepId) {
  const track = $(`${id}Keep`);
  let dragging = false;
  const at = (ev: PointerEvent) => {
    const total = keepTotalMib(id);
    if (!total) return;
    const r = track.getBoundingClientRect();
    const px = Math.max(0, Math.min(r.width, ev.clientX - r.left));
    const pull = Math.min(KEEP_PULL_PX, (0.2 * r.width * 1024) / total);
    const stops = [...KEEP_PRESETS[id]];
    for (let g = 1024; g < total; g += 1024) stops.push(g);
    let best: number | null = null;
    let bd = pull;
    for (const s of stops) {
      if (s > total) continue;
      const d = Math.abs(((total - s) / total) * r.width - px);
      if (d < bd) {
        bd = d;
        best = s;
      }
    }
    setKeep(id, best ?? Math.max(0, Math.min(total, total - (px / r.width) * total)));
  };
  track.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    track.setPointerCapture(e.pointerId);
    track.classList.add("drag");
    dragging = true;
    at(e);
  });
  track.addEventListener("pointermove", (e) => {
    if (dragging) at(e);
  });
  const end = () => {
    dragging = false;
    track.classList.remove("drag");
  };
  track.addEventListener("pointerup", end);
  track.addEventListener("pointercancel", end);
  // Arrows: 0.1 GB (Shift: 1 GB). Right gives the model more, as dragging right does.
  track.addEventListener("keydown", (e) => {
    const total = keepTotalMib(id);
    if (!total) return;
    const step = e.shiftKey ? 1024 : KEEP_STEP;
    const cur = prefs[keepKey(id)] * 1024;
    let next: number | null = null;
    if (e.key === "ArrowLeft" || e.key === "ArrowDown") next = cur + step;
    else if (e.key === "ArrowRight" || e.key === "ArrowUp") next = cur - step;
    else if (e.key === "Home") next = total;
    else if (e.key === "End") next = 0;
    if (next == null) return;
    e.preventDefault();
    setKeep(id, Math.max(0, Math.min(total, next)));
  });
}
