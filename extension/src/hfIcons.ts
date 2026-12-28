import { h, type MarkupElement } from "../../shared/markup";

// Hugging Face's own hardware-compatibility icons (IconHardwareCross chunk): chip body in currentColor, glyph in white.
const HF_CHIP = h("path", {
  "fill-rule": "evenodd",
  "clip-rule": "evenodd",
  d: "M26.16 19.7H28a.92.92 0 0 0 0-1.85h-1.84v-3.7H28a.92.92 0 0 0 0-1.84h-1.84V7.69a1.85 1.85 0 0 0-1.85-1.85H19.7V4a.92.92 0 0 0-1.84 0v1.84h-3.7V4a.92.92 0 1 0-1.84 0v1.84H7.69A1.85 1.85 0 0 0 5.84 7.7v4.62H4a.92.92 0 1 0 0 1.84h1.84v3.7H4a.92.92 0 0 0 0 1.84h1.84v4.62a1.85 1.85 0 0 0 1.85 1.85h4.62V28a.92.92 0 1 0 1.84 0v-1.84h3.7V28a.92.92 0 1 0 1.84 0v-1.84h4.62a1.85 1.85 0 0 0 1.85-1.85V19.7Z",
  fill: "currentColor",
});
const hfIcon = (glyph: MarkupElement) =>
  h(
    "svg",
    { "aria-hidden": "true", focusable: "false", role: "img", width: "1em", height: "1em", viewBox: "0 0 32 32" },
    HF_CHIP,
    glyph
  );
export const HF_ICON_CHECK = hfIcon(
  h("path", { d: "m10.39 14.95 4.15 4.15 6.97-6.98", stroke: "#fff", "stroke-width": "2.37", fill: "none" })
);
export const HF_ICON_CROSS = hfIcon(
  h("path", {
    "fill-rule": "evenodd",
    "clip-rule": "evenodd",
    d: "m16 17.68 3.66 3.65 1.67-1.67L17.68 16l3.66-3.66-1.68-1.68L16 14.33l-3.66-3.67-1.68 1.68L14.33 16l-3.66 3.66 1.67 1.67L16 17.68Z",
    fill: "#fff",
  })
);
// HF's yellow "recommended / unsure" chip (question mark).
export const HF_ICON_WARN = hfIcon(
  h("path", {
    d: "M14.59 18.28c-.08-.5-.05-.94.09-1.33.13-.4.31-.76.54-1.07.25-.33.5-.63.75-.9.26-.28.47-.55.64-.8.18-.27.28-.54.28-.8 0-.38-.12-.67-.35-.86-.22-.2-.51-.3-.88-.3-.34 0-.64.09-.9.24-.26.16-.51.36-.76.6l-1.48-1.34c.43-.5.94-.9 1.54-1.2.6-.31 1.24-.46 1.95-.46.66 0 1.24.1 1.75.32.52.22.94.56 1.24 1.03.3.46.46 1.05.46 1.77 0 .45-.1.85-.28 1.2-.18.34-.4.66-.67.95l-.79.87c-.25.28-.46.6-.62.94-.15.32-.2.7-.16 1.14h-2.35Zm1.16 4.44c-.46 0-.84-.16-1.15-.48a1.7 1.7 0 0 1-.45-1.2c0-.49.15-.89.45-1.2.3-.33.7-.5 1.15-.5.47 0 .85.17 1.15.5.32.31.48.71.48 1.2 0 .47-.16.88-.48 1.2-.3.32-.68.48-1.15.48Z",
    fill: "#fff",
  })
);
