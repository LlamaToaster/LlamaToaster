// Hugging Face model pages: every GGUF quant chip gets the web UI's own fit
// bread mark (shared/breadMarks.ts: a stack of toast, pale to golden, burnt for not enough memory) in place of
// Hugging Face's icons. The "Hardware compatibility" heading above the chips
// becomes a toaster: in manual mode clicking it starts the check, in auto mode
// the check starts by itself; its dial turns while headers are read. All
// headers are read first (background worker, 2 MiB range reads, cached), then
// every chip is marked at once. Settings live in the extension popup.

import toasterSvg from "virtual:toaster-svg";
import { ctxRoller } from "./ctxTween";
import { deviceBudget, deviceInUseMib, evaluateFit, ramInUseMib, ramMarginSetting, type FitAnswer } from "./fit";
import { detectGpu, memoryPicture, type MemoryPicture, type RamReading, type SavedVram } from "./hardware";
import { getVramStore, rememberVram, savedVram, VRAM_STORE_KEY, type VramStore } from "./vramMemory";
import { hfRamMib, hfVramMib, pageHardware } from "./hfProfile";
import { isFirefox } from "./platform";
import type { HeaderError, ModelFacts } from "./hfHeader";
import type { NotModelKind } from "./headerKind";
import { transformerLayers } from "./layers";
import { tipTable, tipText } from "./tooltip";
import { CTX_SLIDER_MAX, thinTicks, ctxFromSlider, ctxLabel, getGpu, getSettings, setSettings, sliderFromCtx, ticksHtml, type GpuInfo, type Settings } from "./settings";
import { mapChipFiles, mapChipsBySize, modelParts, NOT_MODEL_TAGS, tableCandidates, type ChipTag } from "./fileMap";
import { HF_AUX_LABELS, hfAuxRole } from "../../shared/hfAuxFiles";
import { gradeSvg } from "../../shared/breadMarks";
import { escapeHtml, setHtml } from "./trustedHtml";
import { isRateLimitMessage } from "./rateLimit";

// The rolling context value under each page's toaster (paintSlider).
const valueRollers = new WeakMap<HTMLElement, (ctx: number, instant?: boolean) => void>();

/** Hugging Face's dark theme puts a "dark" class on <html>. */
function pageIsDark(): boolean {
  return document.documentElement.classList.contains("dark");
}

// ---------------------------------------------------------------- messaging

let port: chrome.runtime.Port | null = null;
let nextId = 1;
const waiting = new Map<number, { resolve: (v: any) => void; reject: (e: Error) => void; progress?: (p: any) => void }>();

function getPort(): chrome.runtime.Port {
  if (port) return port;
  port = chrome.runtime.connect({ name: "lt" });
  port.onMessage.addListener((msg: { id: number; ok?: boolean; result?: unknown; error?: string; reason?: HeaderError["reason"]; progress?: unknown }) => {
    const w = waiting.get(msg.id);
    if (!w) return;
    if (msg.progress) return w.progress?.(msg.progress);
    waiting.delete(msg.id);
    if (msg.ok) w.resolve(msg.result);
    else w.reject(Object.assign(new Error(msg.error ?? "failed"), { reason: msg.reason }));
  });
  port.onDisconnect.addListener(() => {
    port = null;
    for (const w of waiting.values()) w.reject(new Error("The extension restarted; try again"));
    waiting.clear();
  });
  return port;
}

// Leaving the page can freeze it in the back/forward cache, which closes the port from under it and makes Chrome
// log "The page keeping the extension port is moved into back/forward cache". Close it ourselves first; the next
// request (after the page is shown again) opens a new one. disconnect() doesn't fire onDisconnect here, so reset by hand.
window.addEventListener("pagehide", () => {
  if (!port) return;
  const p = port;
  port = null;
  p.disconnect();
  for (const w of waiting.values()) w.reject(new Error("The page was left; try again"));
  waiting.clear();
});

// A reply that never comes (a stalled Hugging Face connection, a service worker that went away without closing the
// port) must not leave the check running for ever: it would spin the toaster for good and make clicks do nothing.
// The clock restarts on every progress message, so a slow but moving download is left alone.
const REPLY_IDLE_MS: Record<string, number> = { facts: 120_000 };
const REPLY_IDLE_DEFAULT_MS = 30_000;

function ask<T>(msg: Record<string, unknown>, progress?: (p: any) => void): Promise<T> {
  const id = nextId++;
  const idleMs = REPLY_IDLE_MS[String(msg.type)] ?? REPLY_IDLE_DEFAULT_MS;
  return new Promise<T>((resolve, reject) => {
    let timer: ReturnType<typeof setTimeout> | undefined;
    const arm = () => {
      clearTimeout(timer);
      timer = setTimeout(() => {
        waiting.delete(id);
        reject(new Error("Hugging Face did not answer in time; click the toaster to try again"));
      }, idleMs);
    };
    waiting.set(id, {
      resolve: (v) => (clearTimeout(timer), resolve(v)),
      reject: (e) => (clearTimeout(timer), reject(e)),
      progress: (p) => (arm(), progress?.(p)),
    });
    arm();
    try {
      getPort().postMessage({ ...msg, id });
    } catch (err) {
      waiting.delete(id);
      clearTimeout(timer);
      reject(err instanceof Error ? err : new Error(String(err)));
    }
  });
}

// ---------------------------------------------------------------- page model

interface Chip {
  label: string;
  /** The size Hugging Face prints on the chip (GB, 1e9), to tell same-named files apart. */
  gb: number | null;
  button: HTMLElement;
  mark: HTMLSpanElement;
  file: string | null;
  /** The files that make up the model (fileMap.ts modelParts). */
  parts?: string[];
  /** The repo's files that may be a separate n-gram table (fileMap.ts tableCandidates). */
  tables?: { path: string; bytes: number }[];
  /** "skipped": an MTP head, a DFlash/DSpark/EAGLE3 draft or an n-gram table, not a model: no mark, no check of its own. */
  state: "idle" | "pending" | "done" | "error" | "skipped";
  facts: ModelFacts | null;
  answer: FitAnswer | null;
  error: string | null;
  /** The header is far longer than usual: a click on the chip reads it. */
  longHeader?: boolean;
  progress: string | null;
}

interface PageState {
  repo: string;
  sha: string | null;
  /** The repo's file list, asked for once per page. */
  listing: Promise<Listing> | null;
  chips: Chip[];
  running: boolean;
  /** Marks are shown only once every chip has an answer. */
  ready: boolean;
  /** A check was started here (toaster clicked, or auto mode): chips that
   * appear later ("show more") are checked too. */
  armed: boolean;
  /** The restore from cached headers was tried for this page. */
  restoreTried?: boolean;
  /** VRAM in use when the check started, for "keep free: in use now". */
  inUseAtStartMib: number | null;
  /** RAM in use when the check started, for the RAM "keep free: in use now". */
  ramInUseAtStartMib: number | null;
  bar: ToasterBar | null;
}

interface ToasterBar {
  root: HTMLDivElement;
  button: HTMLButtonElement;
  text: HTMLSpanElement;
  /** Hugging Face's heading row we draw over. */
  head: HTMLElement | null;
  spinGen: number;
  /** Under the toaster: what the model is, and the context slider. */
  info: ModelInfo;
}

interface ModelInfo {
  root: HTMLDivElement;
  facts: HTMLDivElement;
  /** Shown while no safety margin is kept free in VRAM or RAM. */
  warn: HTMLDivElement;
  slider: HTMLInputElement;
  value: HTMLSpanElement;
  ticks: HTMLDivElement;
  /** The "More details" checkbox on the info row: the same setting as the popup's. */
  more: HTMLInputElement;
  /** The model's maximum context the slider is capped at (null until a header is read). */
  maxCtx: number | null;
}

let page: PageState | null = null;
let settings: Settings;
let gpu: GpuInfo | null = null;
let ram: RamReading | null = null;

function repoFromPath(): string | null {
  const m = /^\/([^/]+)\/([^/]+)\/?$/.exec(location.pathname);
  if (!m) return null;
  const reserved = new Set(["models", "datasets", "spaces", "docs", "blog", "settings", "organizations", "papers", "collections", "join", "login", "pricing", "enterprise", "learn", "tasks", "api"]);
  return reserved.has(m[1]) ? null : `${m[1]}/${m[2]}`;
}

function findChipButtons(): HTMLElement[] {
  return [...document.querySelectorAll<HTMLElement>('div[class*="group/gguf"] button')].filter((b) => !b.closest("[inert]") && b.querySelector("span")).filter((b, _, all) => !hfBadge(b) || mayBeModel(b, all));
}

/** Hugging Face tags chips of files that are not a model by themselves with a
 * badge span before the quant name (<span>MTP</span> BF16 855 MB, also DFLASH
 * and DSPARK): an MTP head or a draft model, not the BF16 model. They are left
 * alone, so only Hugging Face's own tooltip shows on them. It goes by the file's
 * name, so whole models named "…-MTP-Q4_K_M" have the badge too (mayBeModel). */
const AUX_BADGES = new Set([...HF_AUX_LABELS, "mmproj", "imatrix"].map((l) => l.toLowerCase()));
function hfBadge(btn: HTMLElement): HTMLSpanElement | null {
  return [...btn.querySelectorAll<HTMLSpanElement>("span:not(.lt-badge)")].find((s) => AUX_BADGES.has((s.textContent ?? "").trim().toLowerCase())) ?? null;
}

/** A badged chip as big as the models beside it: its header is read to tell.
 * Hugging Face's own size test (hfAuxFiles.ts hfAuxRole): against the largest
 * model of the same bit level, else the smallest one. */
function mayBeModel(btn: HTMLElement, all: HTMLElement[]): boolean {
  const plain = all.filter((b) => !hfBadge(b));
  const sizes = (l: HTMLElement[]) => l.map(chipGb).filter((n): n is number => n != null);
  const level = sizes(plain.filter((b) => b.parentElement === btn.parentElement));
  const others = sizes(plain);
  const gb = chipGb(btn);
  if (gb == null || !others.length) return false;
  return hfAuxRole(gb, level.length ? Math.max(...level) : Math.min(...others)) !== "standalone";
}

function chipGb(btn: HTMLElement): number | null {
  // One span at a time: the chip's text as a whole reads "F16165 GB".
  const size = /^\s*(\d+(?:\.\d+)?)\s*(KB|MB|GB|TB)\s*$/i;
  const m = [...btn.querySelectorAll("span")].map((el) => size.exec(el.textContent ?? "")).find((x) => x != null);
  if (!m) return null;
  return Number(m[1]) * ({ kb: 1e-6, mb: 1e-3, gb: 1, tb: 1e3 } as Record<string, number>)[m[2].toLowerCase()];
}

function chipLabel(btn: HTMLElement): string {
  const badge = hfBadge(btn);
  return ([...btn.querySelectorAll("span:not(.lt-mark):not(.lt-badge)")].find((s) => s !== badge)?.textContent ?? "").trim();
}

/** Hugging Face puts no badge on an EAGLE3 draft, nor on any chip of a repo of
 * drafts only: ours goes there, in Hugging Face's own badge style and words. */
const HF_BADGE_CLASSES = "lt-badge flex h-[13px] items-center rounded-[3px] border border-gray-200 px-[3px] text-[10px] font-semibold leading-none text-gray-500 dark:border-gray-700 dark:text-gray-400";
function badgeChip(c: Chip, tag: ChipTag) {
  let badge = c.button.querySelector<HTMLSpanElement>(".lt-badge");
  if (!badge) {
    badge = Object.assign(document.createElement("span"), { className: HF_BADGE_CLASSES });
    c.button.insertBefore(badge, c.button.firstChild);
  }
  badge.textContent = tag.label;
  badge.dataset.tip = tag.tooltip;
  const shown = badge;
  c.button.onmouseenter = () => showTip(shown);
  c.button.onmouseleave = hideTip;
  c.button.onfocus = () => { if (c.button.matches(":focus-visible")) showTip(shown); };
  c.button.onblur = hideTip;
}

// ---------------------------------------------------------------- marks

function memNow(): MemoryPicture {
  return memoryPicture(gpu, ram, settings, ram?.helper ?? null, saved);
}

/** The size remembered for this card, from the store the popup keeps. */
let saved: SavedVram = null;
function resolveSaved(store: VramStore) {
  saved = savedVram(store, gpu?.name);
}

// Hugging Face-style tooltip: a dark rounded bubble with an arrow, above the mark.
let tip: HTMLDivElement | null = null;
// The answer behind each mark, for the detailed tooltip's table.
const tipAnswers = new WeakMap<HTMLElement, FitAnswer>();
function showTip(m: HTMLElement) {
  if (!m.dataset.tip) return;
  tip ??= Object.assign(document.createElement("div"), { className: "lt-tip" });
  const answer = tipAnswers.get(m);
  if (settings.moreDetails && answer?.table) tip.replaceChildren(tipTable(document, answer.verdict, answer.table));
  else tip.textContent = m.dataset.tip;
  document.body.append(tip);
  const r = m.getBoundingClientRect();
  const t = tip.getBoundingClientRect();
  tip.style.left = `${Math.max(4, Math.min(window.innerWidth - t.width - 4, r.left + r.width / 2 - t.width / 2)) + window.scrollX}px`;
  tip.style.top = `${r.top - t.height - 8 + window.scrollY}px`;
  tip.style.setProperty("--arrow-x", `${r.left + r.width / 2 - (parseFloat(tip.style.left) - window.scrollX)}px`);
}
function hideTip() {
  tip?.remove();
}
// Escape hides the tip without moving the pointer (WCAG 1.4.13); the page keeps the key.
document.addEventListener("keydown", (e) => { if (e.key === "Escape") hideTip(); });

function renderChip(c: Chip) {
  const m = c.mark;
  const readingLong = c.state === "pending" && !!c.longHeader;
  if (!page?.ready || c.state === "idle" || (c.state === "pending" && !readingLong) || c.state === "skipped") {
    m.remove();
    if (!c.button.querySelector(".lt-badge")) c.button.onfocus = c.button.onblur = null;
    return;
  }
  m.className = "lt-mark";
  if (readingLong) {
    m.textContent = "⏳";
    m.dataset.tip = "Reading the header…";
    tipAnswers.delete(m);
  } else if (c.state === "error") {
    m.textContent = "⚠️";
    m.dataset.tip = c.error ?? "Could not read this file";
    tipAnswers.delete(m);
  } else if (c.answer) {
    tipAnswers.set(m, c.answer);
    // Built from constants in shared/breadMarks.ts, never from page content.
    if (c.answer.grade != null) setHtml(m, gradeSvg(c.answer.scale, c.answer.grade, { px: 14, dark: pageIsDark() }));
    else m.textContent = c.answer.mark;
    m.dataset.tip = tipText(c.answer, settings.moreDetails);
  }
  m.onmouseenter = () => showTip(m);
  m.onmouseleave = hideTip;
  // The bread mark is a picture: say its verdict to screen readers (it joins the chip's name),
  // and show the same tip when the chip gets keyboard focus, not only on hover.
  m.setAttribute("role", "img");
  m.setAttribute("aria-label", c.state === "error" || readingLong ? `LlamaToaster: ${m.dataset.tip}` : `LlamaToaster: ${c.answer ? tipText(c.answer, false) : ""}`);
  c.button.onfocus = () => { if (c.button.matches(":focus-visible")) showTip(m); };
  c.button.onblur = hideTip;
  if (!m.isConnected) c.button.insertBefore(m, c.button.firstChild);
}

/** What the user has to type before anything can be judged; null when every size is known. Only Firefox can lack the RAM's. */
function missingSize(mem: MemoryPicture): string | null {
  const parts = [...(mem.ramTotalMib == null ? ["your computer's RAM size"] : []), ...(mem.kind === "vram" && mem.vramUnknown ? ["your GPU's VRAM size"] : [])];
  return parts.length ? `Enter ${parts.join(" and ")} in the LlamaToaster popup` : null;
}

function reevaluate() {
  if (!page) return;
  const mem = memNow();
  const budget = deviceBudget(mem, settings, page.inUseAtStartMib, page.ramInUseAtStartMib);
  const missing = missingSize(mem);
  for (const c of page.chips) {
    if (c.facts) {
      c.answer = missing ? null : evaluateFit(c.facts, mem, settings, budget);
      c.state = c.answer ? "done" : "error";
      c.error = missing;
    }
    renderChip(c);
  }
  updateBar();
}

// ---------------------------------------------------------------- toaster

/** The GGUF box's heading row ("Hardware compatibility" + log in / your hardware). */
function hardwareHead(chipButton: HTMLElement): { box: HTMLElement; head: HTMLElement | null } | null {
  const grid = chipButton.closest('div[class*="group/gguf"]')?.parentElement;
  const box = grid?.parentElement;
  if (!grid || !box) return null;
  const head = [...box.children].find((el): el is HTMLElement => el !== grid && el instanceof HTMLElement && !el.contains(grid)) ?? null;
  return { box, head };
}

function installBar(p: PageState) {
  const first = p.chips[0]?.button;
  if (!first) return;
  const where = hardwareHead(first);
  if (!where) return;
  if (!p.bar) {
    // Hugging Face's own heading classes: same size, font and colour as "Hardware compatibility".
    const root = Object.assign(document.createElement("div"), { className: "lt-bar text-smd -ml-0.5 flex items-center gap-1" });
    const button = Object.assign(document.createElement("button"), { type: "button", className: "lt-toaster" });
    setHtml(button, toasterSvg);
    button.setAttribute("aria-label", "LlamaToaster: check which quants fit this machine");
    const text = Object.assign(document.createElement("span"), { className: "lt-bar-text text-gray-500" });
    root.append(button, text); // toaster before (left of) the words
    // The whole line is the control: toaster and words both start the check.
    // A mouse click leaves the button focused; the next key press anywhere would then draw the keyboard focus ring on it. Enter/Space (detail 0) keep their focus.
    root.addEventListener("click", (e) => {
      if (e.detail > 0) button.blur();
      void calculate();
    });
    p.bar = { root, button, text, head: null, spinGen: 0, info: buildInfo() };
  }
  const bar = p.bar;
  if (bar.head && bar.head !== where.head) bar.head.classList.remove("lt-hw-head");
  bar.head = where.head;
  if (where.head) {
    where.head.classList.add("lt-hw-head");
    // Last, not first: Hugging Face's Svelte heading claims its nodes by position, so a bar
    // put first was taken for its own heading row and our button got its icon's class
    // ("text-gray-500" in place of "lt-toaster"), which stopped the dial's animation.
    // Its own nodes are hidden (content.css), so the bar still shows alone.
    if (bar.root.parentElement !== where.head || bar.root !== where.head.lastElementChild) where.head.append(bar.root);
  } else if (bar.root.parentElement !== where.box) where.box.prepend(bar.root);
  // The model line and slider go right under the heading row.
  const anchor = where.head ?? bar.root;
  if (bar.info.root.previousElementSibling !== anchor) anchor.after(bar.info.root);
  // The memory notice goes under the list of quants, at the end of the box.
  if (bar.info.warn.parentElement !== where.box) where.box.append(bar.info.warn);
  updateBar();
}

function updateBar() {
  const p = page;
  const bar = p?.bar;
  if (!p || !bar) return;
  const total = p.chips.filter((c) => c.state !== "skipped").length;
  let text: string;
  let title: string;
  if (p.running) {
    const done = p.chips.filter((c) => c.state !== "skipped" && (c.facts || c.state === "error")).length;
    text = done < total ? `Toasting… read ${done} of ${total} quants` : "Toasting…";
    title = "Reading each quant's header from Hugging Face (only the header, a few MB)";
  } else if (p.chips.length > 0 && total === 0) {
    text = "No standalone model in these files: nothing to check.";
    title = "Every file here goes with a model and does not run on its own: a draft model, an MTP head, a LoRA, an n-gram table.";
  } else if (p.ready && p.armed) {
    const failed = p.chips.every((c) => c.state === "error" || c.state === "skipped");
    const limited = p.chips.find((c) => c.state === "error" && isRateLimitMessage(c.error))?.error;
    if (limited) {
      text = failed ? limited : `${limited} Some quants weren't checked.`;
      title = `${text}\n\nHugging Face allows only so many requests in a few minutes. Click the toaster to check again once the wait is over.`;
    } else {
      text = failed ? "Couldn't check these files. Click the toaster to try again." : "Checked for this machine. Click to check again.";
      title = "Hover a mark for the figures. Context and memory settings are under the LlamaToaster button in the toolbar.";
    }
  } else {
    text = "Will it fit? Click the toaster to check.";
    title = "LlamaToaster reads each quant's header and marks what fits this machine";
  }
  bar.text.textContent = text;
  bar.root.title = title;
  bar.root.classList.toggle("lt-done", p.ready && p.armed && !p.running);
  renderInfo(p);
}

// ---------------------------------------------------------------- model line + context slider

function buildInfo(): ModelInfo {
  const root = Object.assign(document.createElement("div"), { className: "lt-info" });
  const facts = Object.assign(document.createElement("div"), { className: "lt-info-facts" });
  const warn = Object.assign(document.createElement("div"), { className: "lt-info-warn", hidden: true });
  // "Hide" on the notice is the popup's "Hide memory notices" switch.
  warn.addEventListener("click", (e) => {
    if (!(e.target as Element).closest(".lt-warn-hide")) return;
    warn.hidden = true;
    settings = { ...settings, hideNotices: true };
    void setSettings({ hideNotices: true }).catch((err) => console.warn("LlamaToaster: could not save the setting", err));
  });
  const row = Object.assign(document.createElement("div"), { className: "lt-info-ctx" });
  const label = Object.assign(document.createElement("span"), { className: "lt-info-k", textContent: "Context:" });
  const value = Object.assign(document.createElement("span"), { className: "lt-info-v" });
  // "More details": the popup's checkbox, on the same setting (see the listener below).
  const more = Object.assign(document.createElement("input"), { type: "checkbox" });
  const moreLabel = Object.assign(document.createElement("label"), { className: "lt-info-more" });
  moreLabel.append(more, "More details");
  moreLabel.dataset.tip = "Show more details about each file when you hover its mark on this page";
  moreLabel.addEventListener("mouseenter", () => showTip(moreLabel));
  moreLabel.addEventListener("mouseleave", hideTip);
  row.append(moreLabel, label, value);
  const slider = Object.assign(document.createElement("input"), { type: "range", min: "0", step: "1", className: "lt-range" });
  slider.setAttribute("aria-label", "Context size for the fit check");
  const ticks = Object.assign(document.createElement("div"), { className: "lt-ticks" });
  root.append(facts, slider, ticks, row); // "Context  N tokens" reads under the scale
  const info: ModelInfo = { root, facts, warn, slider, value, ticks, more, maxCtx: null };
  // The popup's checkbox: the same setting, and the marks' hover text follows it at once.
  more.addEventListener("change", () => {
    settings = { ...settings, moreDetails: more.checked };
    reevaluate();
    void setSettings({ moreDetails: more.checked }).catch((err) => console.warn("LlamaToaster: could not save the setting", err));
  });
  // Same setting as the popup's slider: moving either moves the other.
  slider.addEventListener("input", () => {
    const c = Math.min(ctxFromSlider(Number(slider.value)), info.maxCtx ?? Infinity);
    settings = { ...settings, ctx: c };
    paintSlider(info);
    queueCtxSave(c);
    // Every chip is re-simulated: once per frame is plenty while dragging.
    if (!reevalFrame) reevalFrame = requestAnimationFrame(() => ((reevalFrame = 0), reevaluate()));
  });
  slider.addEventListener("change", () => flushCtxSave());
  // The dot under the handle is found from the scale's width: 0 until the block is on the page,
  // and it changes with the page. Repaint when it does.
  new ResizeObserver(() => { thinTicks(ticks, "lt-quiet"); paintSlider(info); }).observe(ticks);
  // Not activeElement: the slider keeps focus after a drag, which froze it against changes from the popup.
  slider.addEventListener("pointerdown", () => (sliderDragging = true));
  for (const ev of ["pointerup", "pointercancel"]) window.addEventListener(ev, () => { sliderDragging = false; });
  // Clicks on the slider must not reach Hugging Face's handlers.
  root.addEventListener("click", (e) => e.stopPropagation());
  return info;
}

let sliderDragging = false;
let reevalFrame = 0;
let ctxSaveTimer: ReturnType<typeof setTimeout> | null = null;
let ctxPending: number | null = null;
function queueCtxSave(ctx: number) {
  ctxPending = ctx;
  if (ctxSaveTimer) clearTimeout(ctxSaveTimer);
  ctxSaveTimer = setTimeout(flushCtxSave, 150);
}
function flushCtxSave() {
  if (ctxSaveTimer) clearTimeout(ctxSaveTimer);
  ctxSaveTimer = null;
  if (ctxPending == null) return;
  const ctx = ctxPending;
  ctxPending = null;
  void setSettings({ ctx }).catch((err) => console.warn("LlamaToaster: could not save the context", err));
}

/** One quant's header describes the model: experts and context are the same in every quant, and so are the transformer layers (layers.ts). */
function modelFacts(p: PageState): ModelFacts | null {
  return p.chips.find((c) => c.facts)?.facts ?? null;
}

/** Red: nothing kept free, the whole memory is used. Yellow: what the fit calculation uses is only partly free right now, or the free VRAM cannot be read. Green: all of it is free. */
function renderMarginNotice(p: PageState, info: ModelInfo) {
  // Before the first check the memory has not been read: with nothing known every
  // test below passes, and the notice would say "all free" without knowing.
  if (settings.hideNotices || !ram || !gpu) {
    info.warn.hidden = true;
    return;
  }
  const mem = memNow();
  const b = deviceBudget(mem, settings, p.inUseAtStartMib, p.ramInUseAtStartMib);
  const slack = 64; // MiB: readings jitter
  const noMargin: string[] = [];
  let over = false;
  if (mem.kind !== "cpu" && !settings.cpuOnly) {
    if (settings.marginMode === "preset" && settings.marginMib <= 0) noMargin.push("VRAM");
    else if (b.freeMib - b.marginMib > mem.deviceFreeMib + slack) over = true;
  }
  if (b.ramFreeMib != null) {
    const ramMargin = ramMarginSetting(mem, settings);
    if (ramMargin.mode === "preset" && ramMargin.mib <= 0) noMargin.push("RAM");
    else if (mem.ramAvailableMib != null && b.ramFreeMib - b.ramMarginMib > mem.ramAvailableMib + slack) over = true;
  }
  // A card with no worker reading its free VRAM: the whole card is counted as free.
  const vramBlind = mem.kind === "vram" && !mem.measured && !settings.cpuOnly;
  // Firefox without the helper: the RAM size is typed or from the Hugging Face profile, how much of it is free is not known.
  const ramBlind = ram.totalMib == null;
  // Unified memory is one pool: just "memory". Otherwise name what has no margin ("RAM/VRAM").
  const what = mem.kind === "unified" ? "memory" : ["RAM", "VRAM"].filter((x) => noMargin.includes(x)).join("/");
  const w = info.warn;
  w.hidden = false;
  w.classList.remove("lt-red", "lt-yellow", "lt-green");
  let level: "lt-red" | "lt-yellow" | "lt-green";
  let icon: string;
  let text: string;
  let hint = "";
  if (noMargin.length) {
    level = "lt-red";
    icon = HF_ICON_CROSS;
    text = `The fit calculation uses all of your ${what}: no safety margin is kept. A model marked as fitting may still fail to load.`;
    hint = "Set a margin in the LlamaToaster extension.";
  } else if (over) {
    level = "lt-yellow";
    icon = HF_ICON_WARN;
    text = "Only part of the memory used for the fit calculation is free right now. A model marked as fitting may still fail to load.";
    hint = "Close other apps, or raise the margin in the LlamaToaster extension.";
  } else if (vramBlind || ramBlind) {
    level = "lt-yellow";
    icon = HF_ICON_WARN;
    text = ramBlind
      ? "LlamaToaster can't read the free memory, so it counts all of it as free. A model marked as fitting may still fail to load."
      : "LlamaToaster can't read the free VRAM, so it counts the whole card as free. A model marked as fitting may still fail to load.";
    hint = `Install the optional local helper (see the popup) to read free ${ramBlind ? "memory" : "VRAM"}.`;
  } else {
    level = "lt-green";
    icon = HF_ICON_CHECK;
    text = "The memory used for the fit calculation is free right now.";
  }
  w.classList.add(level);
  const hintHtml = hint ? `<span class="lt-warn-hint">${escapeHtml(hint)}</span>` : "";
  const hideHtml = '<button type="button" class="lt-warn-hide" title="Hide this notice (switch it back on in the LlamaToaster popup)">Hide</button>';
  setHtml(w, `<span class="lt-warn-ico">${icon}</span><span class="lt-warn-text"><span>${escapeHtml(text)}</span>${hintHtml}</span>${hideHtml}`); // icons are constants
}

// Hugging Face's own hardware-compatibility icons (IconHardwareCross chunk): chip body in currentColor, glyph in white.
const HF_CHIP = '<path fill-rule="evenodd" clip-rule="evenodd" d="M26.16 19.7H28a.92.92 0 0 0 0-1.85h-1.84v-3.7H28a.92.92 0 0 0 0-1.84h-1.84V7.69a1.85 1.85 0 0 0-1.85-1.85H19.7V4a.92.92 0 0 0-1.84 0v1.84h-3.7V4a.92.92 0 1 0-1.84 0v1.84H7.69A1.85 1.85 0 0 0 5.84 7.7v4.62H4a.92.92 0 1 0 0 1.84h1.84v3.7H4a.92.92 0 0 0 0 1.84h1.84v4.62a1.85 1.85 0 0 0 1.85 1.85h4.62V28a.92.92 0 1 0 1.84 0v-1.84h3.7V28a.92.92 0 1 0 1.84 0v-1.84h4.62a1.85 1.85 0 0 0 1.85-1.85V19.7Z" fill="currentColor"></path>';
const hfIcon = (glyph: string) => `<svg aria-hidden="true" focusable="false" role="img" width="1em" height="1em" viewBox="0 0 32 32">${HF_CHIP}${glyph}</svg>`;
const HF_ICON_CHECK = hfIcon('<path d="m10.39 14.95 4.15 4.15 6.97-6.98" stroke="#fff" stroke-width="2.37" fill="none"></path>');
const HF_ICON_CROSS = hfIcon('<path fill-rule="evenodd" clip-rule="evenodd" d="m16 17.68 3.66 3.65 1.67-1.67L17.68 16l3.66-3.66-1.68-1.68L16 14.33l-3.66-3.67-1.68 1.68L14.33 16l-3.66 3.66 1.67 1.67L16 17.68Z" fill="#fff"></path>');
// HF's yellow "recommended / unsure" chip (question mark).
const HF_ICON_WARN = hfIcon('<path d="M14.59 18.28c-.08-.5-.05-.94.09-1.33.13-.4.31-.76.54-1.07.25-.33.5-.63.75-.9.26-.28.47-.55.64-.8.18-.27.28-.54.28-.8 0-.38-.12-.67-.35-.86-.22-.2-.51-.3-.88-.3-.34 0-.64.09-.9.24-.26.16-.51.36-.76.6l-1.48-1.34c.43-.5.94-.9 1.54-1.2.6-.31 1.24-.46 1.95-.46.66 0 1.24.1 1.75.32.52.22.94.56 1.24 1.03.3.46.46 1.05.46 1.77 0 .45-.1.85-.28 1.2-.18.34-.4.66-.67.95l-.79.87c-.25.28-.46.6-.62.94-.15.32-.2.7-.16 1.14h-2.35Zm1.16 4.44c-.46 0-.84-.16-1.15-.48a1.7 1.7 0 0 1-.45-1.2c0-.49.15-.89.45-1.2.3-.33.7-.5 1.15-.5.47 0 .85.17 1.15.5.32.31.48.71.48 1.2 0 .47-.16.88-.48 1.2-.3.32-.68.48-1.15.48Z" fill="#fff"></path>');

function renderInfo(p: PageState) {
  const info = p.bar?.info;
  if (!info) return;
  info.root.classList.toggle("lt-dark", pageIsDark());
  info.warn.classList.toggle("lt-dark", pageIsDark());
  info.more.checked = settings.moreDetails;
  renderMarginNotice(p, info);
  const f = modelFacts(p);
  if (f) {
    // Headers cached by an older version have no expert count: the tensor list still tells MoE apart.
    const isMoe = !!f.expertCount || (f.breakdown.moe?.some((b) => b > 0) ?? false);
    const parts = [isMoe ? "MoE" : "Dense", `${transformerLayers(f)} layers`];
    if (isMoe && f.expertCount) parts.push(`${f.expertCount} experts${f.expertUsedCount ? ` (${f.expertUsedCount} active)` : ""}`);
    if (f.trainedCtx) parts.push(`max context ${ctxLabel(f.trainedCtx)}`);
    info.facts.textContent = parts.join(" · ");
    info.facts.title = f.trainedCtx ? "Max context is the header's context_length: the longest context the model accepts, not necessarily what it was trained on." : "";
    info.facts.classList.remove("lt-empty");
  } else {
    // Keep the row (CSS min-height) so the block does not jump when the header arrives.
    info.facts.textContent = p.running ? "Reading the model…" : " ";
    info.facts.title = "";
    info.facts.classList.add("lt-empty");
  }
  const maxCtx = f?.trainedCtx ?? null;
  // Grey and locked until the model's maximum context is known; CSS fades it to orange.
  info.slider.disabled = maxCtx == null;
  if (maxCtx !== info.maxCtx || !info.ticks.hasChildNodes()) {
    info.maxCtx = maxCtx;
    const maxPos = maxCtx ? Math.max(1, sliderFromCtx(maxCtx)) : CTX_SLIDER_MAX;
    info.slider.max = String(maxPos);
    setHtml(info.ticks, ticksHtml(maxPos)); // built from constants only
    thinTicks(info.ticks, "lt-quiet");
  }
  paintSlider(info);
}

function paintSlider(info: ModelInfo) {
  const ctx = info.maxCtx ? Math.min(settings.ctx, info.maxCtx) : settings.ctx;
  if (!sliderDragging) info.slider.value = String(sliderFromCtx(ctx));
  info.slider.style.setProperty("--frac", String(Number(info.slider.value) / Number(info.slider.max)));
  // The scale dots under the slot: lit up to the chosen context; the one the handle stands over hides (the handle is 22px wide; its centre runs 12px … W - 12px).
  const shown = ctxFromSlider(Number(info.slider.value));
  const knob = 12 + (info.ticks.clientWidth - 24) * (Number(info.slider.value) / Number(info.slider.max));
  for (const s of info.ticks.querySelectorAll<HTMLElement>("span")) {
    s.classList.toggle("lt-on", Number(s.dataset.ctx) <= shown);
    s.classList.toggle("lt-under", Math.abs(s.offsetLeft - knob) < 11);
  }
  // The number rolls to each new size (ctxTween.ts) instead of jumping.
  let roll = valueRollers.get(info.value);
  if (!roll) {
    const el = info.value;
    // The number sits in a box of fixed width (content.css), so the words after it never shift.
    roll = ctxRoller((c) => {
      const num = Object.assign(document.createElement("span"), { className: "lt-num", textContent: ctxLabel(c) });
      el.replaceChildren(num, ` tokens${info.maxCtx && settings.ctx > info.maxCtx ? " (model maximum)" : ""}`);
    });
    valueRollers.set(el, roll);
  }
  roll(ctx);
}

/** Turn the dial while reading; when done it finishes its turn and stops where it started.
 *  `fire`: the check found something, so the dial makes one more turn while the flames
 *  rise out of the slot (content.css); they stay until the next check starts. */
function setSpinning(on: boolean, fire = false) {
  const bar = page?.bar;
  if (!bar) return;
  const gen = ++bar.spinGen;
  const btn = bar.button;
  // The animation hangs on this class: put it back if a page re-render took it away.
  btn.classList.add("lt-toaster");
  if (on) {
    btn.classList.remove("lt-fire", "lt-fire-turn");
    btn.classList.add("lt-spin");
    btn.setAttribute("aria-busy", "true");
    return;
  }
  btn.removeAttribute("aria-busy");
  const knob = btn.querySelector(".lt-knob");
  const ignite = () => {
    if (bar.spinGen !== gen || !fire || btn.classList.contains("lt-fire")) return;
    btn.classList.add("lt-fire", "lt-fire-turn");
    knob?.addEventListener("animationend", () => btn.classList.remove("lt-fire-turn"), { once: true });
  };
  if (!btn.classList.contains("lt-spin")) return ignite();
  let done = false;
  const stop = () => {
    if (done || bar.spinGen !== gen) return;
    done = true;
    btn.classList.remove("lt-spin");
    ignite();
  };
  knob?.addEventListener("animationiteration", stop, { once: true });
  setTimeout(stop, 1600); // reduced motion or a hidden tab: no iteration event
}

// ---------------------------------------------------------------- calculation

async function refreshRam() {
  try {
    ram = await ask<RamReading>({ type: "ram" });
  } catch {
    // keep the last reading
  }
}

async function ensureGpu() {
  gpu = await getGpu();
  // No browser total yet (the flag may have been turned on since, or GpuInfo is from before vramMib existed): detect again.
  if (!gpu || gpu.vramMib == null) {
    gpu = await detectGpu();
    await chrome.storage.local.set({ gpu });
  }
}

interface Listing {
  sha: string | null;
  files: { path: string; size: number | null }[];
}

function repoListing(p: PageState): Promise<Listing> {
  p.listing ??= ask<Listing>({ type: "list", repo: p.repo }).catch((err) => {
    p.listing = null;
    throw err;
  });
  return p.listing;
}

async function mapChips(p: PageState): Promise<boolean> {
  const listing = await repoListing(p);
  p.sha = listing.sha;
  const { models, drafts } = mapChipFiles(p.chips.map((c) => c.label), listing.files);
  const bySize = mapChipsBySize(p.chips.map((c) => ({ label: c.label, gb: c.gb, badged: !!hfBadge(c.button) })), listing.files);
  const tables = tableCandidates(listing.files);
  p.chips.forEach((c, i) => {
    const badged = !!hfBadge(c.button);
    c.file = bySize[i] ?? (badged ? null : models.get(c.label)) ?? null;
    // Hugging Face's badge says what it is, and no file is clearly the one.
    if (badged && !c.file) {
      c.state = "skipped";
      return;
    }
    if (c.file) c.parts = modelParts(c.file, listing.files);
    c.tables = tables;
    const tag = c.file ? undefined : drafts.get(c.label);
    if (!tag) return;
    c.state = "skipped";
    badgeChip(c, tag);
    renderChip(c);
  });
  return true;
}

/** A chip with a very long header: the click reads it, and only then the chip
 * opens Hugging Face's own panel again. */
async function readLongHeader(e: MouseEvent, p: PageState, c: Chip) {
  if (page !== p || !c.longHeader) return;
  e.preventDefault();
  e.stopImmediatePropagation();
  if (p.running || c.state === "pending") return;
  c.state = "pending";
  hideTip();
  renderChip(c);
  await runChip(p, c, false, false, true);
  if (page === p) reevaluate();
}

async function runChip(p: PageState, c: Chip, force: boolean, cacheOnly = false, long = false) {
  if (c.state === "skipped") return;
  if (!c.file) {
    c.state = "error";
    c.error = "No matching .gguf file found in this repo";
    return;
  }
  try {
    const res = await ask<{ facts: ModelFacts | null; kind?: NotModelKind }>({ type: "facts", repo: p.repo, file: c.file, parts: c.parts, tables: c.tables, sha: p.sha, force, cacheOnly, long }, (prog: { shard: number; shards: number; fetchedBytes: number }) => {
      c.progress = `${(prog.fetchedBytes / 1048576).toFixed(0)} MB${prog.shards > 1 ? ` · part ${prog.shard}/${prog.shards}` : ""}`;
    });
    c.longHeader = false;
    if (res.kind) {
      // The header says so, whatever the file is called (headerKind.ts).
      c.state = "skipped";
      if (!hfBadge(c.button)) badgeChip(c, NOT_MODEL_TAGS[res.kind]);
      renderChip(c);
      return;
    }
    if (!res.facts) return; // cache miss in cache-only mode
    c.facts = res.facts;
    c.error = null;
  } catch (err) {
    c.state = "error";
    c.error = err instanceof Error ? err.message : String(err);
    c.longHeader = (err as { reason?: string }).reason === "too_large";
  }
}

/** `cacheOnly`: show what earlier checks already read (cached headers), download nothing more. */
async function calculate(cacheOnly = false) {
  const p = page;
  if (!p || p.running) return;
  if (!cacheOnly) p.armed = true;
  p.running = true;
  const queue = p.chips.filter((c) => !c.facts && c.state !== "skipped");
  // Checking again with every header known keeps the marks up meanwhile.
  if (queue.length) p.ready = false;
  for (const c of queue) c.state = "pending";
  if (!cacheOnly) setSpinning(true);
  updateBar();
  try {
    await Promise.all([ensureGpu(), refreshRam()]);
    const atStart = memNow();
    p.inUseAtStartMib = deviceInUseMib(atStart);
    p.ramInUseAtStartMib = ramInUseMib(atStart);
    if (queue.length) await mapChips(p);
    // Four headers at a time: a header read is limited by the download speed of
    // one stream, so more streams finish a big repo sooner (6 and 8 were barely
    // faster). A file's header never changes for a revision, so it is read once.
    const workers = Array.from({ length: 4 }, async () => {
      for (let c = queue.shift(); c; c = queue.shift()) {
        if (page !== p) return;
        await runChip(p, c, false, cacheOnly);
        // Not in the cache: left alone until the toaster is clicked.
        if (cacheOnly && !c.facts && c.state === "pending") c.state = "idle";
        updateBar();
      }
    });
    await Promise.all(workers);
  } catch (err) {
    for (const c of p.chips) {
      if (c.facts) continue;
      if (cacheOnly) {
        c.state = "idle";
        continue;
      }
      c.state = "error";
      const msg = err instanceof Error ? err.message : String(err);
      c.error = isRateLimitMessage(msg) ? msg : `Could not list this repo's files: ${msg}`;
    }
  } finally {
    p.running = false;
    if (page === p) {
      const found = p.chips.some((c) => c.facts);
      // A restore that found earlier results counts as a check done: the toaster lights up too.
      if (!cacheOnly || found) setSpinning(false, found);
      if (cacheOnly && found) p.armed = true;
      p.ready = true;
      reevaluate();
      // Chips that appeared while we were reading ("show more", re-renders).
      if (!cacheOnly && p.chips.some((c) => c.state === "idle")) void calculate();
    }
  }
}

/** After a reload in manual mode: if this repo was checked before, show those results again from the cache. */
async function restoreFromCache(p: PageState) {
  try {
    if (!(await ask<boolean>({ type: "hasCached", repo: p.repo }))) return;
  } catch {
    return;
  }
  if (page !== p || p.armed || p.running) return;
  void calculate(true);
}

// ---------------------------------------------------------------- lifecycle

function teardown() {
  if (!page) return;
  hideTip();
  for (const c of page.chips) {
    c.mark.remove();
    c.button.querySelector(".lt-badge")?.remove();
    c.button.onmouseenter = c.button.onmouseleave = c.button.onfocus = c.button.onblur = null;
  }
  page.bar?.root.remove();
  page.bar?.info.root.remove();
  page.bar?.info.warn.remove();
  page.bar?.head?.classList.remove("lt-hw-head");
  page = null;
  document.documentElement.classList.remove("lt-on");
}

/** A check that was running when the page was frozen continues after restore. */
let resumeArmed = false;

// Back/forward can restore this page from the browser's back-forward cache with
// its script state exactly as it was frozen -- "Toasting… read 6 of 24" -- but
// the connection to the service worker is gone, so the requests in flight are
// never answered and the check would hang there forever. Start over instead:
// the headers already read are cached in the service worker, so only the
// missing ones are downloaded.
window.addEventListener("pageshow", (e) => {
  if (!e.persisted || !settings) return;
  try {
    port?.disconnect();
  } catch {
    // already closed
  }
  port = null;
  const stale = [...waiting.values()];
  waiting.clear();
  for (const w of stale) w.reject(new Error("The page was restored; checking again"));
  if (page) {
    resumeArmed = page.armed;
    teardown();
  }
  scan();
});

function scan() {
  // Off: no toaster, no marks, nothing read; whatever was on the page goes.
  if (settings.mode === "off") {
    teardown();
    document.documentElement.classList.remove("lt-on");
    return;
  }
  const repo = repoFromPath();
  if (page && page.repo !== repo) teardown();
  const buttons = repo ? findChipButtons() : [];
  // While the extension runs on a GGUF page, Hugging Face's own compatibility
  // icons on the chips are hidden (content.css): only the bread marks show.
  document.documentElement.classList.toggle("lt-on", buttons.length > 0);
  if (!repo) return;
  if (buttons.length === 0) return;

  if (!page) {
    page = { repo, sha: null, listing: null, chips: [], running: false, ready: false, armed: resumeArmed, inUseAtStartMib: null, ramInUseAtStartMib: null, bar: null };
    resumeArmed = false;
  }
  let added = false;
  // New chips (HF re-renders, "show more"): mark them too.
  for (const b of buttons) {
    if (page.chips.some((c) => c.button === b)) continue;
    const chip: Chip = { label: chipLabel(b), gb: chipGb(b), button: b, mark: document.createElement("span"), file: null, state: "idle", facts: null, answer: null, error: null, progress: null };
    const p = page;
    // Capture: before Hugging Face's own handler, which opens the file's panel.
    b.addEventListener("click", (e) => void readLongHeader(e, p, chip), true);
    page.chips.push(chip);
    added = true;
  }
  page.chips = page.chips.filter((c) => c.button.isConnected);
  for (const c of page.chips) if (c.state === "done" || c.state === "error") renderChip(c);
  // Hugging Face re-renders can drop the toaster: put it back.
  if (!page.bar?.root.isConnected || !page.bar.info.root.isConnected || !page.bar.info.warn.isConnected || (page.bar.head && !page.bar.head.classList.contains("lt-hw-head"))) installBar(page);
  // Drafts get their badge straight away: one file list, no header read.
  if (added) {
    const p = page;
    void mapChips(p).then(() => updateBar(), () => undefined);
  }
  if (added && !page.running && (page.armed || settings.mode === "auto")) void calculate();
  else if (added) {
    updateBar();
    if (!page.restoreTried && settings.mode === "manual") {
      page.restoreTried = true;
      void restoreFromCache(page);
    }
  }
}

/** Remembers the sizes on the signed-in user's Hugging Face hardware list, read from this page. They are
 * used only where nothing reads the machine itself (savedVram, givenRamMib). */
async function lookUpHfHardware() {
  const items = pageHardware(document);
  if (!items.length) return;
  let here = gpu;
  if (!here) {
    here = await detectGpu();
    gpu = here;
    await chrome.storage.local.set({ gpu: here });
  }
  const vramMib = here.name ? hfVramMib(items, here.name, !!here.modelHidden) : null;
  if (vramMib != null) await rememberVram(here.name, "hf", vramMib);
  // Only Firefox can lack the RAM's size.
  const ramMib = isFirefox() ? hfRamMib(items, /apple/i.test(here.name ?? "")) : null;
  if (ramMib != null && ramMib !== settings.hfRamMib) await setSettings({ hfRamMib: ramMib });
}

async function init() {
  settings = await getSettings();
  gpu = await getGpu();
  resolveSaved(await getVramStore());
  chrome.storage.onChanged.addListener((changes) => {
    const wasOff = settings.mode === "off";
    if (changes.settings) settings = { ...settings, ...(changes.settings.newValue as Settings) };
    // Turned off or back on with this page open.
    if (wasOff !== (settings.mode === "off")) {
      scan();
      if (wasOff) void lookUpHfHardware().catch(() => undefined);
    }
    if (changes.gpu) {
      gpu = changes.gpu.newValue as GpuInfo;
      void getVramStore().then(resolveSaved);
    }
    if (changes[VRAM_STORE_KEY]) resolveSaved((changes[VRAM_STORE_KEY].newValue as VramStore | undefined) ?? {});
    if (changes.settings || changes.gpu || changes[VRAM_STORE_KEY]) reevaluate();
    if (changes.settings && page) renderInfo(page);
    // Switched to auto with this page open: check it now.
    if (changes.settings && settings.mode === "auto" && page && !page.armed && !page.running) void calculate();
  });
  let scheduled = false;
  new MutationObserver(() => {
    if (scheduled) return;
    scheduled = true;
    requestAnimationFrame(() => {
      scheduled = false;
      scan();
    });
  }).observe(document.body, { childList: true, subtree: true });
  scan();
  if (settings.mode !== "off") void lookUpHfHardware().catch((err) => console.warn("LlamaToaster: could not read the Hugging Face hardware list", err));
  // Available RAM moves; keep the marks honest while the tab is in view.
  setInterval(() => {
    if (page && document.visibilityState === "visible" && page.chips.some((c) => c.facts)) void refreshRam().then(reevaluate);
  }, 3_000);
}

void init();
