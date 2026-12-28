// The extension popup and side panel: the fit settings, mode, theme and dock,
// and main(), which reads everything in and wires it up. The memory panel and
// its levers live in popupMemory.ts, popupKeep.ts and popupWhatIf.ts.

import { ctxRoller } from "./ctxTween";
import { render } from "./dom";
import { THEME_ICONS } from "./themeIcons";
import { keepAppsFrom, primaryGpu, type HelperRam, type HelperResult } from "./helper";
import { detectGpu, readCpu } from "./hardware";
import { sidebarAction } from "./platform";
import {
  CTX_SLIDER_MAX,
  thinTicks,
  ctxFromSlider,
  ctxLabel,
  getGpu,
  getSettings,
  setSettings,
  sliderFromCtx,
  ticksNodes,
  type Settings,
} from "./settings";
import { THEME_KEY, applyTheme, readTheme, saveTheme, type Theme } from "./theme";
import { browserFor, flagsPageUrl } from "./flags";
import { setManualVram, setVramMode } from "./vramMemory";

import { state } from "./popupState";
import { $, parts } from "./popupBars";
import { wireKeep } from "./popupKeep";
import { cardName, firefox, lastLegendMem, renderLegend, renderMemory } from "./popupMemory";
import { wireWhatIf } from "./popupWhatIf";

const HELPER_CMD = {
  win: "irm https://llamatoaster.com/helper.ps1 | iex",
  unix: "curl -fsSL https://llamatoaster.com/helper.sh | sh",
} as const;
type HelperOs = keyof typeof HELPER_CMD;

/** This page is the side panel (panel.html), not the toolbar popup. */
const inPanel = document.body.classList.contains("panel");

/** The user clicked "edit" next to the GPU size. */
let windowId: number | undefined;
let sliderDragging = false;

const MODE_NOTES: Record<Settings["mode"], string> = {
  off: "Hugging Face pages are left untouched",
  manual: "Click the toaster on the model page to start",
  auto: "Starts by itself when a model page opens",
};
/** Clicking the knob turns it one stop: Off → Manual → Auto → Off. */
const NEXT_MODE: Record<Settings["mode"], Settings["mode"]> = { off: "manual", manual: "auto", auto: "off" };

function renderFit() {
  const lever = $("lever");
  lever.dataset.mode = state.settings.mode;
  for (const el of lever.querySelectorAll<HTMLElement>(".toggle-label"))
    el.setAttribute("aria-checked", String(el.dataset.mode === state.settings.mode));
  $("fit").classList.toggle("is-off", state.settings.mode === "off");
  $("modeNote").textContent = MODE_NOTES[state.settings.mode];

  const slider = $<HTMLInputElement>("ctx");
  slider.max = String(CTX_SLIDER_MAX);
  // Not activeElement: the slider keeps focus after a drag, which froze it against changes from the page.
  if (!sliderDragging) slider.value = String(sliderFromCtx(state.settings.ctx));
  setFill(slider);
  showCtx(state.settings.ctx);
  $<HTMLInputElement>("moreDetails").checked = state.settings.moreDetails;
  $<HTMLInputElement>("hideNotices").checked = state.settings.hideNotices;
}

/** The chosen context over the slider: the number reads first, "tokens" stays quiet.
 *  The number rolls to each new size (ctxTween.ts) instead of jumping. */
function showCtx(ctx: number) {
  // Made on first use: render() can run before this part of the module has.
  (ctxRoll ??= ctxRoller((c) => {
    let num = $("ctxVal").querySelector<HTMLElement>(".num");
    if (!num) {
      num = Object.assign(document.createElement("span"), { className: "num" });
      const unit = Object.assign(document.createElement("span"), { className: "unit", textContent: "tokens" });
      $("ctxVal").replaceChildren(num, " ", unit);
    }
    num.textContent = ctxLabel(c);
  }))(ctx);
}
var ctxRoll: ((ctx: number, instant?: boolean) => void) | undefined; // var: no TDZ if showCtx runs first

/** How far along the slot the heating element glows (to the handle's centre), and which
 *  scale dots under it are lit: every anchor up to the chosen context. */
function setFill(slider: HTMLInputElement) {
  slider.style.setProperty("--frac", String(Number(slider.value) / Number(slider.max || CTX_SLIDER_MAX)));
  const ctx = ctxFromSlider(Number(slider.value));
  // The dot the handle stands over hides (the handle is 22px wide; its centre runs 12px … W - 12px).
  const ticks = $("ticks");
  const knob = 12 + (ticks.clientWidth - 24) * (Number(slider.value) / Number(slider.max || CTX_SLIDER_MAX));
  for (const s of ticks.querySelectorAll<HTMLElement>("span")) {
    s.classList.toggle("on", Number(s.dataset.ctx) <= ctx);
    s.classList.toggle("under", Math.abs(s.offsetLeft - knob) < 11);
  }
}

function renderDock() {
  const b = $("dock");
  b.textContent = inPanel ? "Hide sidebar" : firefox ? "Sidebar" : "Side panel";
  b.title = inPanel
    ? "Close the side panel; the toolbar button opens LlamaToaster as a popup again"
    : `Open in ${firefox ? "Firefox's sidebar" : "Chrome's side panel"}: it stays open next to the page instead of covering it`;
}

// The theme button flips night <-> day; its icon shows the theme it switches to (themeIcons.ts).
function renderTheme() {
  const theme = readTheme();
  applyTheme(theme);
  const next: Theme = theme === "dark" ? "light" : "dark";
  const b = $("theme");
  render(b, THEME_ICONS[next]);
  const label = next === "light" ? "Switch to day mode" : "Switch to night mode";
  b.title = label;
  b.setAttribute("aria-label", label);
  if (lastLegendMem) renderLegend(lastLegendMem);
}
/**
 * The CSS tips (data-tip): screen readers get the same text as a description of
 * the control, and Escape hides a showing tip until the pointer or focus moves.
 */
function wireTips() {
  for (const host of document.querySelectorAll<HTMLElement>("[data-tip]")) {
    const control = host.matches("button, input, [tabindex]") ? host : host.querySelector<HTMLElement>("input, button");
    const tip = host.dataset.tip;
    if (control && tip && tip.trim() !== (control.getAttribute("aria-label") ?? host.textContent ?? "").trim())
      control.setAttribute("aria-description", tip);
  }
  const body = document.body;
  document.addEventListener("keydown", (e) => {
    // Only when a tip is up: otherwise Escape keeps its usual job (closing the popup).
    const showing = document.querySelector(
      "[data-tip]:hover, [data-tip]:focus-visible, [data-tip]:has(:focus-visible), .vram-hint:hover, .vram-hint:focus-within"
    );
    if (e.key === "Escape" && showing && !body.classList.contains("tips-off")) {
      body.classList.add("tips-off");
      e.preventDefault();
    }
  });
  const back = () => body.classList.remove("tips-off");
  document.addEventListener("pointermove", back, { passive: true });
  document.addEventListener("focusin", back);
}

function wireTheme() {
  renderTheme();
  $("theme").addEventListener("click", () => {
    saveTheme(readTheme() === "dark" ? "light" : "dark");
    renderTheme();
  });
  // The other view (popup vs panel) changed it.
  addEventListener("storage", (e) => {
    if (e.key === THEME_KEY || e.key === null) renderTheme();
  });
}

// Local state updates at once; storage gets the latest value, coalesced so a
// slider drag is a handful of writes rather than one per tick.
let pending: Partial<Settings> = {};
let flushTimer: ReturnType<typeof setTimeout> | null = null;
function flush() {
  flushTimer = null;
  const patch = pending;
  pending = {};
  return setSettings(patch).catch((err) => console.warn("LlamaToaster: could not save settings", err));
}
async function save(patch: Partial<Settings>, now = false) {
  state.settings = { ...state.settings, ...patch };
  pending = { ...pending, ...patch };
  if (flushTimer) clearTimeout(flushTimer);
  if (now) await flush();
  else flushTimer = setTimeout(flush, 120);
  renderFit();
  await renderMemory();
}

/** Opens the browser's flags page on the WebGPU developer flag, which lets the browser report the card's memory. */
async function openFlagsPage() {
  const browser = browserFor(!!(navigator as Navigator & { brave?: unknown }).brave, navigator.userAgent);
  try {
    await chrome.tabs.create({ url: flagsPageUrl(browser), active: true });
  } catch (err) {
    console.warn("LlamaToaster: could not open the flags page", err);
  }
}

async function main() {
  wireTheme();
  wireTips();
  renderDock();
  void chrome.windows?.getCurrent().then((w) => (windowId = w.id));
  state.settings = await getSettings();
  state.gpu = await getGpu();
  state.ramInfo = ((await chrome.storage.local.get("ramInfo")).ramInfo as HelperRam | undefined) ?? null;
  // Detect again each time the popup opens: cheap, and catches a GPU switch.
  const fresh = await detectGpu();
  state.gpu = fresh;
  await chrome.storage.local.set({ gpu: fresh });

  const cpu = await readCpu();
  if (cpu) parts("cpu", `${cpu.model ? `${cpu.model} · ` : ""}${cpu.threads} threads`);
  else parts("cpu", "unknown");

  render($("ticks"), ...ticksNodes());
  // The dot under the handle is found from the scale's width, which changes with the side panel.
  new ResizeObserver(() => {
    thinTicks($("ticks"), "quiet");
    setFill($<HTMLInputElement>("ctx"));
  }).observe($("ticks"));
  wireWhatIf(save);

  // Off / Manual / Auto: a rotary knob. The knob turns one stop; each word picks its position.
  $("leverSlot").addEventListener("click", () => void save({ mode: NEXT_MODE[state.settings.mode] }, true));
  for (const el of document.querySelectorAll<HTMLButtonElement>(".toggle-label")) {
    el.addEventListener("click", () => {
      if (el.dataset.mode !== state.settings.mode) void save({ mode: el.dataset.mode as Settings["mode"] }, true);
    });
  }

  $<HTMLInputElement>("ctx").addEventListener("input", (e) => {
    const c = ctxFromSlider(Number((e.target as HTMLInputElement).value));
    setFill(e.target as HTMLInputElement);
    showCtx(c);
    void save({ ctx: c });
  });
  // A tick label under the slider jumps the handle straight to that size.
  $("ticks").addEventListener("click", (e) => {
    const c = Number((e.target as HTMLElement).closest<HTMLElement>("[data-ctx]")?.dataset.ctx);
    if (c) void save({ ctx: c }, true);
  });
  $<HTMLInputElement>("ctx").addEventListener("pointerdown", () => (sliderDragging = true));
  for (const ev of ["pointerup", "pointercancel"])
    window.addEventListener(ev, () => {
      sliderDragging = false;
    });
  // Releasing the slider (or the popup closing) saves straight away.
  $<HTMLInputElement>("ctx").addEventListener("change", () => void save({}, true));
  $<HTMLInputElement>("moreDetails").addEventListener(
    "change",
    (e) => void save({ moreDetails: (e.target as HTMLInputElement).checked }, true)
  );
  $<HTMLInputElement>("hideNotices").addEventListener(
    "change",
    (e) => void save({ hideNotices: (e.target as HTMLInputElement).checked }, true)
  );
  window.addEventListener("pagehide", () => {
    if (flushTimer) void flush();
  });
  wireKeep("ram", save);
  wireKeep("vram", save);
  $<HTMLSelectElement>("kind").addEventListener("change", (e) => {
    const v = (e.target as HTMLSelectElement).value;
    void save({ cpuOnly: v === "cpu", unifiedOverride: v === "auto" || v === "cpu" ? null : v === "unified" });
  });
  // That flag is Chrome's. The other two ways work in Firefox too.
  $("flagsTip").closest("li")!.hidden = firefox;
  $<HTMLInputElement>("ramTotal").addEventListener("change", (e) => {
    const v = Math.min(9999, parseFloat((e.target as HTMLInputElement).value));
    void save({ ramMib: Number.isFinite(v) && v > 0 ? Math.round(v * 1024) : null }, true);
  });
  // chrome:// links can't be followed from an extension page: open them through tabs.create.
  $("flagsTip").addEventListener("click", (e) => {
    e.preventDefault();
    void openFlagsPage();
  });
  // Clicking into the field selects the whole value, so typing replaces it.
  const sizeField = $<HTMLInputElement>("vramTotal");
  let selectOnMouseUp = false;
  sizeField.addEventListener("focus", () => {
    selectOnMouseUp = true;
    sizeField.select();
  });
  // The mouse-up that ends the focusing click would otherwise drop the selection.
  sizeField.addEventListener("mouseup", (e) => {
    if (selectOnMouseUp) e.preventDefault();
    selectOnMouseUp = false;
  });
  // At most three digits before the point: the number is clamped as it is typed.
  $<HTMLInputElement>("vramTotal").addEventListener("input", (e) => {
    const el = e.target as HTMLInputElement;
    if (parseFloat(el.value) > 999) el.value = "999";
  });
  $<HTMLSelectElement>("vramMode").addEventListener("change", (e) => {
    const mode = (e.target as HTMLSelectElement).value === "manual" ? "manual" : "auto";
    void setVramMode(cardName(), mode).then(() => renderMemory());
  });
  $<HTMLInputElement>("vramTotal").addEventListener("change", (e) => {
    const v = Math.min(999, parseFloat((e.target as HTMLInputElement).value));
    void setManualVram(cardName(), Number.isFinite(v) && v > 0 ? Math.round(v * 1024) : null).then(() =>
      renderMemory()
    );
  });

  // Side panel: open it from the popup's click (it needs the user gesture,
  // so no await before it); the background makes the toolbar button follow.
  $("dock").addEventListener("click", () => {
    const sidebar = sidebarAction();
    if (sidebar) {
      // Firefox closes this page (popup or sidebar) as soon as the sidebar opens or closes, before a
      // setting could be saved from here: the background saves it.
      void chrome.runtime.sendMessage({ type: "dock", on: !inPanel });
      (inPanel ? sidebar.close() : sidebar.open())
        .then(() => window.close())
        .catch((err) => console.warn("LlamaToaster: could not move the sidebar", err));
      return;
    }
    if (inPanel) {
      void save({ sidePanel: false }, true).then(() => window.close());
      return;
    }
    const opening = windowId != null ? chrome.sidePanel.open({ windowId }) : Promise.reject(new Error("no window"));
    void save({ sidePanel: true }, true);
    opening.then(() => window.close()).catch((err) => console.warn("LlamaToaster: could not open the side panel", err));
  });

  // The marks legend starts open; its state is remembered.
  const ui = ((await chrome.storage.local.get("ui")).ui ?? {}) as { legendOpen?: boolean };
  const saveUi = (patch: typeof ui) => {
    Object.assign(ui, patch);
    void chrome.storage.local.set({ ui: { ...ui } });
  };
  const setLegendOpen = (open: boolean) => {
    $("legendHead").setAttribute("aria-expanded", String(open));
    $("fitLegend").hidden = !open;
  };
  setLegendOpen(ui.legendOpen !== false);
  $("legendHead").addEventListener("click", () => {
    const open = $("legendHead").getAttribute("aria-expanded") !== "true";
    setLegendOpen(open);
    saveUi({ legendOpen: open });
  });

  $("workerHead").addEventListener("click", () => {
    const open = $("workerHead").getAttribute("aria-expanded") !== "true";
    $("workerHead").setAttribute("aria-expanded", String(open));
    $("workerBody").hidden = !open;
  });

  let helperOs: HelperOs = /Win/i.test(navigator.userAgent) ? "win" : "unix";
  const setHelperOs = (os: HelperOs) => {
    helperOs = os;
    $("helperCmd").textContent = HELPER_CMD[os];
    for (const b of document.querySelectorAll<HTMLButtonElement>(".os-tab")) {
      b.setAttribute("aria-selected", String(b.dataset.os === os));
    }
  };
  setHelperOs(helperOs);
  for (const b of document.querySelectorAll<HTMLButtonElement>(".os-tab")) {
    b.addEventListener("click", () => {
      const os = b.dataset.os === "win" ? "win" : "unix";
      setHelperOs(os);
    });
  }
  let copyTimer: ReturnType<typeof setTimeout> | null = null;
  $("helperCopy").addEventListener("click", () => {
    void navigator.clipboard.writeText(HELPER_CMD[helperOs]).then(
      () => {
        $("helperCopy").textContent = "Copied";
        if (copyTimer) clearTimeout(copyTimer);
        copyTimer = setTimeout(() => {
          copyTimer = null;
          $("helperCopy").textContent = "Copy";
        }, 1600);
      },
      () => {}
    );
  });

  chrome.storage.onChanged.addListener((changes) => {
    // Another view (popup vs panel) or a page changed a setting.
    if (changes.vramMemory) void renderMemory();
    if (changes.settings?.newValue && !flushTimer) {
      state.settings = { ...state.settings, ...(changes.settings.newValue as Settings) };
      renderFit();
      void renderMemory();
    }
  });

  renderFit();
  await renderMemory();
  // Left by older versions: the memory speed test, and when Hugging Face was last asked who is signed in.
  void chrome.storage.local.remove(["bandwidth", "hfSignedOutAt"]);
  setInterval(() => void renderMemory(), 2000);
  let askRam = true;
  // The apps lists are the costly part of a reading (the top-RAM query, about 0.8 s on Windows),
  // so they are asked for on every third poll and the last lists are kept in between.
  const APPS_EVERY = 3;
  let polls = 0;
  const pollHelper = async () => {
    const asked = polls++ % APPS_EVERY === 0;
    const prev = state.helperRes?.ok ? state.helperRes.reading : null;
    // Through the service worker: it holds the extension's one helper port (background.ts).
    const r: HelperResult = await chrome.runtime
      .sendMessage({ type: "helperRead", ram: askRam, apps: asked })
      .then(
        (x: HelperResult | undefined): HelperResult =>
          x ?? { ok: false, missing: false, error: "no reply from the service worker" }
      )
      .catch((e: unknown): HelperResult => ({
        ok: false,
        missing: false,
        error: e instanceof Error ? e.message : String(e),
      }));
    state.helperRes = r.ok ? { ok: true, reading: keepAppsFrom(r.reading, prev, asked) } : r;
    state.helper = state.helperRes.ok ? primaryGpu(state.helperRes.reading) : null;
    state.helperMemory = state.helperRes.ok ? state.helperRes.reading.memory : null;
    if (state.helperRes.ok) {
      // Asked once per open: it doesn't change, and on Linux it's a dmidecode run.
      askRam = false;
      if (state.helperRes.reading.ram) {
        state.ramInfo = state.helperRes.reading.ram;
        await chrome.storage.local.set({ ramInfo: state.ramInfo });
      }
    }
    await renderMemory();
  };
  void pollHelper();
  setInterval(() => void pollHelper(), 5000);
}

void main();
