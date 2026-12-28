// The line under a memory bar, shared by the popup and the web page: ticks at
// every eighth of the bar, "Use" and "Keep free" at its ends, and both amounts
// on their own side of the lever. An amount follows the lever until it comes up
// to the label at that end and stops beside it, so both stay readable.

/** Lever's centre to each amount, px. */
const LEVER_GAP = 8;
/** Least space between the two amounts, when an end of the bar pushes them together. */
const BETWEEN = 10;
/** Space an amount leaves to the label it stops at, px. */
const LABEL_GAP = 6;

export interface KeepRowSizes {
  width: number;
  use: number;
  keep: number;
  useLabel: number;
  keepLabel: number;
}

/** Left edges of the two amounts, px, for a lever at x (0..1). */
export function placeKeepRow(s: KeepRowSizes, x: number): { use: number; keep: number } {
  const lever = x * s.width;
  // Both stay between the labels; near an end the outer one stops there and holds the other off.
  const keepAt = Math.min(lever + LEVER_GAP, s.width - s.keepLabel - LABEL_GAP - s.keep);
  const use = Math.max(s.useLabel + LABEL_GAP, Math.min(lever - LEVER_GAP, keepAt - BETWEEN) - s.use);
  return { use, keep: Math.max(keepAt, use + s.use + BETWEEN) };
}

/** Sets up one track; the function it returns puts the lever at x (0..1) with the two amounts beside it. */
export function keepRow(track: HTMLElement): (x: number, use: string, keep: string) => void {
  const el = (cls: string) => track.querySelector<HTMLElement>(cls)!;
  const useLabel = el(".lbl.use");
  const keepLabel = el(".lbl.free");
  const useVal = el(".val.use");
  const keepVal = el(".val.free");
  const lever = el(".lever");

  for (let i = 1; i < 8; i++) {
    const tick = document.createElement("i");
    tick.className = i === 4 ? "tick half" : i % 2 === 0 ? "tick quarter" : "tick";
    tick.style.left = `${i * 12.5}%`;
    track.prepend(tick);
  }

  let at = 0;
  const place = () => {
    const width = track.clientWidth;
    if (!width) return; // hidden: the observer calls again once it shows
    const p = placeKeepRow(
      {
        width,
        use: useVal.offsetWidth,
        keep: keepVal.offsetWidth,
        useLabel: useLabel.offsetWidth,
        keepLabel: keepLabel.offsetWidth,
      },
      at
    );
    useVal.style.transform = `translateX(${p.use}px)`;
    keepVal.style.transform = `translateX(${p.keep}px)`;
  };
  // The side panel is resizable, and text widths change when the web font arrives.
  const sizes = new ResizeObserver(place);
  for (const e of [track, useLabel, keepLabel]) sizes.observe(e);

  return (x, use, keep) => {
    at = x;
    lever.style.left = `${x * 100}%`;
    useVal.textContent = use;
    keepVal.textContent = keep;
    place();
  };
}
