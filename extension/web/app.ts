// LlamaToaster fit check as a plain web page (a static Hugging Face Space).
//
// The same code the Chrome extension runs on huggingface.co model pages: the
// GGUF header is range-read straight from Hugging Face (src/hfHeader.ts), the
// placement is simulated with the app's shared/ code (src/fit.ts) and the
// result is drawn as the same bread marks. A page cannot read the machine the
// way the extension can (chrome.system.*), so RAM and VRAM are typed in; the
// GPU name is detected from WebGL and looked up in the same table.
//
// The page in parts: page.ts (settings kept, DOM helpers, the redraws),
// machine.ts, repoSearch.ts and repoView.ts (search, quants, marks), keepFree.ts,
// whatIf.ts, hfAccount.ts (Hugging Face sign-in and profile hardware) and
// themeControls.ts. This file draws the page and wires it up.

import { loadsTablesWhole, memoryScale } from "../src/fit";
import { detectGpu } from "../src/hardware";
import { ctxRoller } from "../src/ctxTween";
import { CTX_SLIDER_MAX, thinTicks, ctxFromSlider, ctxLabel, sliderFromCtx, ticksNodes } from "../src/settings";
import { gradeNode } from "../../shared/breadMarks";
import { fitGradeLegendLabel, fitGrades } from "../../shared/fitGrade";
import { h } from "../../shared/markup";
import { render as fill } from "../src/dom";
import { readTheme } from "../src/theme";
import { wireHfLogin } from "./hfAccount";
import { renderKeep, wireKeep } from "./keepFree";
import { machine, setDetectedGpu } from "./machine";
import { $, prefs, savePrefs, setRenderers, type MemType } from "./page";
import { wireSearch } from "./repoSearch";
import { renderRepos } from "./repoView";
import { wireTheme } from "./themeControls";
import { renderWhatIf, wireChecks } from "./whatIf";

/* ---------- drawing ---------- */

function render() {
  const mem = machine();
  const scale = memoryScale(mem);
  // Only what the bars can't show.
  $("machineNote").textContent = prefs.hideNotices
    ? ""
    : mem.kind === "cpu"
      ? "CPU only: the model runs from RAM."
      : mem.vramUnknown
        ? "Type the VRAM size to check models."
        : "";
  // What if goes first: it shows or hides the real-memory block, and Keep free
  // places its value by measuring that block (all zeros while it is hidden).
  renderWhatIf();
  renderKeep("ram");
  renderKeep("vram");
  showCtx(prefs.ctx);
  renderRepos();
  fill(
    $("legend"),
    ...fitGrades(scale, loadsTablesWhole(mem)).flatMap((g) => [
      h("span", { class: "mark" }, gradeNode(scale, g, { px: 14, dark: readTheme() === "dark" })),
      h("span", null, fitGradeLegendLabel(scale, g)),
    ])
  );
}

/** The marks legend folds as in the popup: open by default, remembered. */
function wireLegend() {
  const head = $("legendHead");
  const set = (open: boolean) => {
    head.setAttribute("aria-expanded", String(open));
    $("legend").hidden = !open;
  };
  set(prefs.legendOpen);
  head.addEventListener("click", () => {
    prefs.legendOpen = head.getAttribute("aria-expanded") !== "true";
    savePrefs();
    set(prefs.legendOpen);
  });
}

/* ---------- inputs ---------- */

function bindNumber(id: string, key: "ramGb" | "keepVramGb" | "keepRamGb" | "vramGb") {
  const input = $<HTMLInputElement>(id);
  const v = prefs[key];
  input.value = v == null ? "" : String(v);
  input.addEventListener("input", () => {
    const n = input.value.trim() === "" ? null : Number(input.value);
    if (n != null && (!Number.isFinite(n) || n < 0)) return;
    if (key === "vramGb") prefs.vramGb = n;
    else prefs[key] = n ?? 0;
    savePrefs();
    render();
  });
}

function init() {
  const gpu = $("gpu");
  gpu.textContent = "…";
  const type = $<HTMLSelectElement>("memType");
  type.value = prefs.memType;
  type.addEventListener("change", () => {
    prefs.memType = type.value as MemType;
    savePrefs();
    render();
  });
  bindNumber("vram", "vramGb");
  bindNumber("ram", "ramGb");
  wireKeep("ram");
  wireKeep("vram");

  void wireHfLogin();

  const slider = $<HTMLInputElement>("ctx");
  slider.max = String(CTX_SLIDER_MAX);
  slider.value = String(sliderFromCtx(prefs.ctx));
  fill($("ticks"), ...ticksNodes());
  // A narrow window: labels that would run together hide, their dots stay.
  new ResizeObserver(() => thinTicks($("ticks"), "quiet")).observe($("ticks"));
  const frac = () => slider.style.setProperty("--frac", String(Number(slider.value) / CTX_SLIDER_MAX));
  frac();
  slider.addEventListener("input", () => {
    prefs.ctx = ctxFromSlider(Number(slider.value));
    // The thumb snaps to the labelled stops.
    slider.value = String(sliderFromCtx(prefs.ctx));
    frac();
    savePrefs();
    render();
  });

  wireTheme();
  render();
  wireChecks();
  wireLegend();
  wireSearch();

  // The GPU name is the browser's, as in the extension.
  void detectGpu().then((g) => {
    setDetectedGpu(g);
    prefs.gpuName = g.name ?? "";
    gpu.textContent = g.name ?? "Not reported by your browser";
    $("detected").textContent = g.noGpu
      ? "Your browser renders in software: no real GPU is in use. Pick the memory type yourself."
      : "";
    render();
  });
}

setRenderers({ render, renderRepos });
init();

// The context value rolls to each new size and sits in a fixed box (popup.css .ctxval .num), as in the extension.
function showCtx(ctx: number) {
  (ctxRoll ??= ctxRoller((c) => {
    let num = $("ctxValue").querySelector<HTMLElement>(".num");
    if (!num) {
      num = Object.assign(document.createElement("span"), { className: "num" });
      const unit = Object.assign(document.createElement("span"), { className: "unit", textContent: "tokens" });
      $("ctxValue").replaceChildren(num, " ", unit);
    }
    num.textContent = ctxLabel(c);
  }))(ctx);
}
var ctxRoll: ((ctx: number, instant?: boolean) => void) | undefined; // var: no TDZ if showCtx runs first
