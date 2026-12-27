import { describe, expect, it } from "vitest";
import { placeKeepRow, type KeepRowSizes } from "./keepRow";

// The popup's track with its widest amounts, "124.0 GiB" and "in use · 24.0 GiB", beside "Use" and "Keep free".
const popup: KeepRowSizes = { width: 366, use: 52, keep: 92, useLabel: 20, keepLabel: 52 };
const narrow: KeepRowSizes = { ...popup, width: 270 };
const short: KeepRowSizes = { ...popup, use: 38, keep: 36 };

describe("placeKeepRow", () => {
  it("puts each amount on its own side of the lever", () => {
    expect(placeKeepRow(popup, 0.5)).toEqual({ use: 183 - 8 - 52, keep: 183 + 8 });
  });

  it("keeps the amounts apart and clear of both labels, wherever the lever stands", () => {
    for (const s of [popup, narrow, short])
      for (let x = 0; x <= 1; x += 0.005) {
        const p = placeKeepRow(s, x);
        expect(p.use - s.useLabel).toBeGreaterThanOrEqual(6 - 1e-9);
        expect(s.width - s.keepLabel - (p.keep + s.keep)).toBeGreaterThanOrEqual(6 - 1e-9);
        expect(p.keep - (p.use + s.use)).toBeGreaterThanOrEqual(10 - 1e-9);
      }
  });

  it("moves the amounts smoothly and only the way the lever goes", () => {
    let last = placeKeepRow(popup, 0);
    for (let x = 0; x <= 1; x += 0.002) {
      const p = placeKeepRow(popup, x);
      for (const d of [p.use - last.use, p.keep - last.keep]) {
        expect(d).toBeGreaterThanOrEqual(-1e-9);
        expect(d).toBeLessThan(1);
      }
      last = p;
    }
  });
});
