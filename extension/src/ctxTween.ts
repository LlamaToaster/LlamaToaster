// The context value over the slider rolls to a new number instead of jumping:
// it follows the target on a log scale (a doubling takes as long anywhere on
// the scale), so a click from 4k to 1M runs up through the sizes between, and
// a drag no longer flickers through every value under the handle.

/** How fast the shown value catches up: it closes 1 - 1/e of the gap every TAU ms. */
const TAU = 55;
/** Once the handle has stopped (no new target for SETTLE_MS), the number hurries to it. */
export const TAU_SETTLED = 18;
const SETTLE_MS = 60;

/** A size shown on the way: whole numbers only ("5k", "28k", "3M"), so the number
 *  never widens for a moment with a fraction ("5.25k") and narrows again. The exact
 *  size, fraction and all, is shown once the roll lands on it. From 1000k on it reads "1M". */
export function rollStep(ctx: number): number {
  const K = 1024,
    M = 1048576;
  if (ctx >= 1000 * K) return Math.max(1, Math.round(ctx / M)) * M;
  return Math.max(1, Math.round(ctx / K)) * K;
}

/** One step of the follower: from `cur` toward `target` (both log2 of the size) over `dt` ms. */
export function rollToward(cur: number, target: number, dt: number, tau = TAU): number {
  dt = Math.max(0, dt);
  const next = target + (cur - target) * Math.exp(-dt / tau);
  return Math.abs(next - target) < 0.004 ? target : next;
}

/** Shows a context size through `render`, rolling to each new one. `instant` skips the roll
 *  (the first value, a change made elsewhere); reduced motion always skips it. */
export function ctxRoller(render: (ctx: number) => void) {
  let cur: number | null = null; // log2 of the size shown
  let target = 0;
  let exact = 0;
  let frame = 0;
  let last = 0;
  let setAt = 0; // when the target last changed
  const reduced = () => globalThis.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false;
  const tick = (now: number) => {
    // A frame's timestamp can be a little before the click that scheduled it: never a negative step.
    const settled = performance.now() - setAt > SETTLE_MS;
    cur = rollToward(cur!, target, Math.max(0, Math.min(64, now - last)), settled ? TAU_SETTLED : TAU);
    last = now;
    if (cur === target) {
      frame = 0;
      render(exact);
      return;
    }
    render(rollStep(2 ** cur));
    frame = requestAnimationFrame(tick);
  };
  return (ctx: number, instant = false) => {
    if (ctx !== exact) setAt = performance.now();
    exact = ctx;
    target = Math.log2(Math.max(1, ctx));
    if (cur == null || instant || reduced()) {
      if (frame) cancelAnimationFrame(frame);
      frame = 0;
      cur = target;
      render(ctx);
      return;
    }
    if (!frame) {
      last = performance.now();
      frame = requestAnimationFrame(tick);
    }
  };
}
