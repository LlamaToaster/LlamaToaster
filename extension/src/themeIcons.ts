// The theme button's icons (popup and web page): its icon shows the theme it switches to.
import { h, type MarkupElement } from "../../shared/markup";
import type { Theme } from "./theme";

const icon = (...body: MarkupElement[]) =>
  h("svg", { viewBox: "0 0 16 16", width: "16", height: "16", "aria-hidden": "true" }, ...body);

export const THEME_ICONS: Record<Theme, MarkupElement> = {
  light: icon(
    h("circle", { cx: "8", cy: "8", r: "3", fill: "currentColor" }),
    h("path", {
      d: "M8 1v2M8 13v2M1 8h2M13 8h2M3.05 3.05l1.4 1.4M11.55 11.55l1.4 1.4M3.05 12.95l1.4-1.4M11.55 4.45l1.4-1.4",
      stroke: "currentColor",
      "stroke-width": "1.5",
      "stroke-linecap": "round",
    })
  ),
  dark: icon(h("path", { d: "M13.6 10.4A6 6 0 0 1 5.6 2.4a6 6 0 1 0 8 8z", fill: "currentColor" })),
};
