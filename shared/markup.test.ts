import { describe, expect, it } from "vitest";
import { h, toMarkup } from "./markup";

describe("markup", () => {
  it("escapes text and attributes when serialized", () => {
    expect(toMarkup(h("span", { title: '"><b>' }, "<img src=x onerror=1>"))).toBe(
      '<span title="&quot;&gt;&lt;b&gt;">&lt;img src=x onerror=1&gt;</span>'
    );
  });

  it("drops null, undefined and false attributes and children", () => {
    expect(toMarkup(h("i", { class: undefined, hidden: false, open: true }, null, false, "x"))).toBe(
      '<i open="">x</i>'
    );
  });
});
