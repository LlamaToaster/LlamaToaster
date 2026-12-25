import { describe, expect, it } from "vitest";
import { PARAMS_LABELS, paramsInRange } from "./ParamsRangeSlider";

const SIZES = [0, 0.27, 0.6, 1, 1.7, 3, 8, 24, 27, 32, 32.8, 70, 405];
const at = (label: string) => PARAMS_LABELS.indexOf(label);
const found = (lo: string, hi: string) => SIZES.filter((b) => paramsInRange(b, at(lo), at(hi)));

describe("paramsInRange", () => {
  it("finds the models beyond an end stop when both handles are on it", () => {
    expect(found("<1B", "<1B")).toEqual([0, 0.27, 0.6]);
    expect(found(">32B", ">32B")).toEqual([32.8, 70, 405]);
  });

  it("includes both ends of a range", () => {
    expect(found("<1B", "1B")).toEqual([0, 0.27, 0.6, 1]);
    expect(found("1B", "3B")).toEqual([1, 1.7, 3]);
    expect(found("32B", "32B")).toEqual([32]);
    expect(found("32B", ">32B")).toEqual([32, 32.8, 70, 405]);
  });

  it("keeps models of unknown size only while nothing is filtered", () => {
    expect(found("<1B", ">32B")).toEqual(SIZES);
    expect(paramsInRange(null, at("<1B"), at(">32B"))).toBe(true);
    for (const end of ["<1B", ">32B"]) expect(paramsInRange(null, at(end), at(end))).toBe(false);
    expect(paramsInRange(null, at("1B"), at("3B"))).toBe(false);
  });
});
