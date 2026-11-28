import { describe, expect, it } from "vitest";
import { parseMetalLimitMib } from "./metalLimit.js";

describe("parseMetalLimitMib", () => {
  it("rounds osascript's fractional MiB (a Mac with 18 GiB printed 12288.015625)", () => {
    expect(parseMetalLimitMib("12288.015625\n")).toBe(12288);
  });
  it("is null for empty, zero or non-numeric output", () => {
    expect(parseMetalLimitMib("")).toBeNull();
    expect(parseMetalLimitMib("0\n")).toBeNull();
    expect(parseMetalLimitMib("execution error: ...")).toBeNull();
  });
});
