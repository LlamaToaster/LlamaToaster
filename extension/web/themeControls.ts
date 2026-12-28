import { render as fill } from "../src/dom";
import { THEME_ICONS } from "../src/themeIcons";
import { applyTheme, readTheme, saveTheme, type Theme } from "../src/theme";
import { $, render } from "./page";

/* ---------- theme (as the popup's) ---------- */

function renderTheme() {
  const theme = readTheme();
  applyTheme(theme);
  const next: Theme = theme === "dark" ? "light" : "dark";
  const b = $("theme");
  fill(b, THEME_ICONS[next]);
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
