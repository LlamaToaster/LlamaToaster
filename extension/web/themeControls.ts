import { setHtml } from "../src/trustedHtml";
import { applyTheme, readTheme, saveTheme, type Theme } from "../src/theme";
import { $, render } from "./page";

/* ---------- theme (as the popup's) ---------- */

const THEME_ICONS: Record<Theme, string> = {
  light:
    '<svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true"><circle cx="8" cy="8" r="3" fill="currentColor"/><path d="M8 1v2M8 13v2M1 8h2M13 8h2M3.05 3.05l1.4 1.4M11.55 11.55l1.4 1.4M3.05 12.95l1.4-1.4M11.55 4.45l1.4-1.4" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></svg>',
  dark: '<svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true"><path d="M13.6 10.4A6 6 0 0 1 5.6 2.4a6 6 0 1 0 8 8z" fill="currentColor"/></svg>',
};
function renderTheme() {
  const theme = readTheme();
  applyTheme(theme);
  const next: Theme = theme === "dark" ? "light" : "dark";
  const b = $("theme");
  setHtml(b, THEME_ICONS[next]);
  const label = next === "light" ? "Switch to day mode" : "Switch to night mode";
  b.title = label;
  b.setAttribute("aria-label", label);
}
export function wireTheme() {
  // The second layout: the same page as a terminal (terminal.css).
  const skin = $("skin");
  const renderSkin = () => {
    const on = document.documentElement.dataset.skin === "terminal";
    skin.title = on ? "Switch to the standard layout" : "Switch to the terminal layout";
    skin.setAttribute("aria-label", skin.title);
    skin.setAttribute("aria-pressed", String(on));
  };
  renderSkin();
  skin.addEventListener("click", () => {
    const on = document.documentElement.dataset.skin !== "terminal";
    if (on) document.documentElement.dataset.skin = "terminal";
    else delete document.documentElement.dataset.skin;
    try {
      localStorage.setItem("lt-web-skin", on ? "terminal" : "standard");
    } catch {
      // not remembered
    }
    renderSkin();
  });
  renderTheme();
  $("theme").addEventListener("click", () => {
    saveTheme(readTheme() === "dark" ? "light" : "dark");
    renderTheme();
    render();
  });
}
