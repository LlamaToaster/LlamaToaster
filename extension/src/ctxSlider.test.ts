import { describe, expect, it } from "vitest";
import { CTX_MAX, CTX_SLIDER_MAX, ctxFromSlider, sliderFromCtx, stopPositions } from "./ctxSlider";

// The extension's context slider (ctxSlider.ts): 1k..1M at 100
// positions per doubling, then one short 1M..10M segment at the end.
describe("extension context slider", () => {
  it("ends at 10M, with the 1M..10M stretch far shorter than a doubling", () => {
    expect(CTX_MAX).toBe(10485760);
    expect(ctxFromSlider(CTX_SLIDER_MAX)).toBe(CTX_MAX);
    const pos = stopPositions();
    expect(pos[pos.length - 1] - pos[pos.length - 2]).toBeLessThan(100);
  });

  it("round-trips every labelled stop", () => {
    for (const c of [1024, 4096, 131072, 1048576, 10485760]) expect(ctxFromSlider(sliderFromCtx(c))).toBe(c);
  });

  it("is monotonic across the whole range", () => {
    let prev = 0;
    for (let p = 0; p <= CTX_SLIDER_MAX; p++) {
      const c = ctxFromSlider(p);
      expect(c).toBeGreaterThanOrEqual(prev);
      prev = c;
    }
  });

  it("skips no value next to an anchor's magnetic zone", () => {
    const seen = new Set<number>();
    for (let p = 0; p <= CTX_SLIDER_MAX; p++) seen.add(ctxFromSlider(p));
    for (const c of [122880, 139264, 245760, 253952]) expect(seen.has(c)).toBe(true); // 120k, 136k, 240k, 248k
  });

  it("puts every value it shows back where it shows it", () => {
    for (let p = 0; p <= CTX_SLIDER_MAX; p++) {
      const c = ctxFromSlider(p);
      expect(ctxFromSlider(sliderFromCtx(c))).toBe(c);
    }
  });
});
