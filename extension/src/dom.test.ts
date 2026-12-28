// @vitest-environment jsdom
import { describe, expect, it } from "vitest";
import { h } from "../../shared/markup";
import { gradeNode, gradeSvg } from "../../shared/breadMarks";
import { render } from "./dom";

describe("dom", () => {
  it("builds text as text nodes, never as markup", () => {
    const el = document.createElement("div");
    render(el, h("span", null, "<b>bold</b>"));
    expect(el.querySelector("b")).toBeNull();
    expect(el.textContent).toBe("<b>bold</b>");
  });

  it("puts everything under <svg> in the SVG namespace", () => {
    const el = document.createElement("div");
    render(el, gradeNode("gpu", 4, { px: 16 }));
    const svg = el.firstElementChild!;
    expect(svg.namespaceURI).toBe("http://www.w3.org/2000/svg");
    expect(svg.querySelector("path")!.namespaceURI).toBe("http://www.w3.org/2000/svg");
    expect(svg.getAttribute("height")).toBe("16");
  });

  it("serializes the same bread mark the DOM gets", () => {
    const el = document.createElement("div");
    render(el, gradeNode("unified", 4, { px: 14, dark: true }));
    const fromDom = document.createElement("div");
    fromDom.innerHTML = gradeSvg("unified", 4, { px: 14, dark: true });
    expect(el.isEqualNode(fromDom)).toBe(true);
  });
});
