// LlamaToaster fit check as a plain web page (a static Hugging Face Space).
//
// The same code the Chrome extension runs on huggingface.co model pages: the
// GGUF header is range-read straight from Hugging Face (src/hfHeader.ts), the
// placement is simulated with the app's shared/ code (src/fit.ts) and the
// result is drawn as the same bread marks. A page cannot read the machine the
// way the extension can (chrome.system.*), so RAM and VRAM are typed in; the
// GPU name is detected from WebGL and looked up in the same table.

import { modelParts, NOT_MODEL_TAGS, tableCandidates } from "../src/fileMap";
import type { NotModelKind } from "../src/headerKind";
import { HeaderError, readModelFacts, shownError, type ModelFacts } from "../src/hfHeader";
import { transformerLayers } from "../src/layers";
import { evaluateFit, loadsTablesWhole, memoryScale, deviceBudget } from "../src/fit";
import { detectGpu, looksUnified, memoryPicture, type MemoryPicture } from "../src/hardware";
import { ctxRoller } from "../src/ctxTween";
import { keepRow } from "../src/keepRow";
import { CTX_SLIDER_MAX, thinTicks, DEFAULT_SETTINGS, ctxFromSlider, ctxLabel, sliderFromCtx, ticksHtml, type GpuInfo, type Settings } from "../src/settings";
import { formatBytes, formatRelativeTime, groupHfFilesByTier, HF_PAGE_SIZE, HF_SORT_OPTIONS, listHfGgufFiles, PARAMS_LABELS, PARAMS_STOPS, paramsBFromText, paramsInRange, searchHfGgufModels, type HfFileEntry, type HfQuantChip, type HfSearchPage, type HfSearchResult, type HfSortField } from "./hfSearch";
import { gradeSvg, uncheckedSvg } from "../../shared/breadMarks";
import { fitGradeLegendLabel, fitGrades } from "../../shared/fitGrade";
import { setHtml } from "../src/trustedHtml";
import { drawWhatIf, whatIfModel, wireWhatIfTrack, type WhatIfModel } from "../src/whatIfSlider";
import type { HfHardwareItem } from "../src/hfProfile";

import { oauthHandleRedirectIfPresent, oauthLoginUrl } from "@huggingface/hub";
import { applyTheme, readTheme, saveTheme, type Theme } from "../src/theme";
import { rateLimitError } from "../src/rateLimit";
import { hfFetch } from "./hfFetch";
import toasterSvg from "virtual:toaster-svg";

type MemType = "auto" | "vram" | "unified" | "cpu";

interface Prefs {
  repo: string;
  ctx: number;
  gpuName: string;
  /** Total VRAM typed in, GB; null = from the GPU table. */
  vramGb: number | null;
  memType: MemType;
  ramGb: number;
  keepVramGb: number;
  keepRamGb: number;
  query: string;
  sort: HfSortField;
  dir: "asc" | "desc";
  moreDetails: boolean;
  hideNotices: boolean;
  whatIf: boolean;
  whatIfRamGb: number | null;
  whatIfVramGb: number | null;
  /** The Parameters filter's two stops (indexes into PARAMS_STOPS). */
  paramsLo: number;
  paramsHi: number;
  legendOpen: boolean;
  /** Hugging Face username whose profile hardware is used. */
  hfUser: string;
  /** Keys (hwKey) of the profile items left unticked; everything else counts. */
  hfOff: string[];
}

const DEFAULT_PREFS: Prefs = { repo: "", ctx: 4096, gpuName: "", vramGb: null, memType: "auto", ramGb: 16, keepVramGb: 1, keepRamGb: 4, hfUser: "", hfOff: [], query: "", sort: "downloads", dir: "desc", moreDetails: false, hideNotices: false, whatIf: false, whatIfRamGb: null, whatIfVramGb: null, paramsLo: 0, paramsHi: PARAMS_STOPS.length - 1, legendOpen: true };
const STORE_KEY = "lt-web-prefs";

function loadPrefs(): Prefs {
  try {
    const raw = localStorage.getItem(STORE_KEY);
    if (raw) return { ...DEFAULT_PREFS, ...(JSON.parse(raw) as Partial<Prefs>) };
  } catch {
    // storage blocked: defaults
  }
  return { ...DEFAULT_PREFS };
}
function savePrefs() {
  try {
    localStorage.setItem(STORE_KEY, JSON.stringify(prefs));
  } catch {
    // storage blocked: nothing is remembered
  }
}

const prefs = loadPrefs();
let detectedGpu: GpuInfo | null = null;

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const gb = (mib: number) => `${(mib / 1024).toFixed(1)} GB`;

/* ---------- the machine ---------- */

function settings(): Settings {
  return {
    ...DEFAULT_SETTINGS,
    ctx: prefs.ctx,
    marginMode: "preset",
    marginMib: Math.round(prefs.keepVramGb * 1024),
    ramMarginMode: "preset",
    ramMarginMib: Math.round(prefs.keepRamGb * 1024),
    unifiedOverride: prefs.memType === "unified" ? true : prefs.memType === "vram" ? false : null,
    cpuOnly: prefs.memType === "cpu",
    whatIf: prefs.whatIf,
    whatIfRamMib: prefs.whatIf && prefs.whatIfRamGb != null ? Math.round(prefs.whatIfRamGb * 1024) : null,
    whatIfVramMib: prefs.whatIf && prefs.whatIfVramGb != null && prefs.memType !== "unified" ? Math.round(prefs.whatIfVramGb * 1024) : null,
  };
}

function gpuInfo(): GpuInfo {
  const name = prefs.gpuName.trim() || null;
  const forced = prefs.memType === "vram" || prefs.memType === "unified";
  return {
    name,
    vendor: name && /apple/i.test(name) ? "Apple" : null,
    architecture: null,
    unified: looksUnified(name, null),
    noGpu: !forced && (name == null || (name === detectedGpu?.name && detectedGpu.noGpu)),
    // WebGPU's buffer limit, as in the extension: larger tensors stay in RAM on AMD and Intel cards.
    maxBufferMib: name === detectedGpu?.name ? detectedGpu?.maxBufferMib : null,
    detectedAt: Date.now(),
  };
}

function machine(s: Settings = settings()): MemoryPicture {
  const ramMib = prefs.ramGb * 1024;
  // The size typed on the page is the remembered (manual) one for this card; it has no browser reading here.
  const typed = prefs.vramGb != null ? { mib: Math.round(prefs.vramGb * 1024), source: "manual" as const } : null;
  return memoryPicture(gpuInfo(), { totalMib: ramMib, availableMib: ramMib }, s, null, typed);
}

/* ---------- search and the quant table (as the LlamaToaster app's Models page) ---------- */

interface ChipFit {
  facts?: ModelFacts;
  error?: string;
  /** Not a model by itself, says the header (headerKind.ts). */
  kind?: NotModelKind;
  /** The header is far longer than usual: a click on the mark reads it. */
  long?: boolean;
}

let pages: HfSearchPage[] = [];
let pageIndex = 0;
let searching = false;
let searchEpoch = 0;
let expandedRepo: string | null = null;
/** A repo typed as owner/name or a link: always listed, whatever the filter. */
let directRepo: string | null = null;
const filesByRepo = new Map<string, HfFileEntry[] | { error: string }>();
const chipFits = new Map<string, ChipFit>();
/** The chip whose details are open, per repo. */
const openChip = new Map<string, string>();
/** Repos whose "Will it fit?" shows every quant's verdict. */
const fitAll = new Set<string>();
// One toaster per repo, kept across renders so its animations run on instead of restarting.
const toasters = new Map<string, HTMLElement>();

/** The repo's toaster, as on Hugging Face pages: busy while its headers are read, on fire once they all are. */
function repoToaster(repo: string, reading: boolean): HTMLElement {
  let t = toasters.get(repo);
  if (!t) {
    t = el("span", `lt-toaster${reading ? "" : " lt-fire"}`);
    t.setAttribute("aria-hidden", "true");
    setHtml(t, toasterSvg);
    toasters.set(repo, t);
  }
  if (reading && !t.classList.contains("lt-spin")) {
    t.classList.remove("lt-fire", "lt-fire-turn");
    t.classList.add("lt-spin");
  } else if (!reading && t.classList.contains("lt-spin")) {
    t.classList.remove("lt-spin");
    void t.offsetWidth; // the last turn is its own animation: let it start afresh
    t.classList.add("lt-fire", "lt-fire-turn");
  }
  return t;
}
const fitKey = (repo: string, file: string) => `${repo}|${file}`;
/** How many more HF pages one Next (or a narrower filter) may pull looking for matches. */
const MAX_AUTO_FETCH_PAGES = 8;

function parseRepo(input: string): string | null {
  const m = /^(?:https?:\/\/)?(?:www\.)?(?:huggingface\.co|hf\.co)\/([\w.-]+\/[\w.-]+)/i.exec(input.trim()) ?? /^([\w.-]+\/[\w.-]+)\s*$/.exec(input.trim());
  return m ? m[1] : null;
}

function setSearchMsg(msg: string) {
  $("searchMsg").textContent = msg;
}

const paramsFiltered = () => prefs.paramsLo !== 0 || prefs.paramsHi !== PARAMS_STOPS.length - 1;
const matches = (r: HfSearchResult) => r.id === directRepo || paramsInRange(paramsBFromText(r.id), prefs.paramsLo, prefs.paramsHi);
const filteredResults = () => pages.flatMap((p) => p.results).filter(matches);
const visibleResults = () => filteredResults().slice(pageIndex * HF_PAGE_SIZE, (pageIndex + 1) * HF_PAGE_SIZE);
const lastCursor = () => pages[pages.length - 1]?.nextCursor ?? null;
const searchQuery = () => parseRepo(prefs.query) ?? prefs.query;

/** Fetches HF pages until the filtered list reaches page `target` (as the app's ensurePageFilled). */
async function fillTo(target: number, epoch: number): Promise<{ capped: boolean }> {
  const needed = (target + 1) * HF_PAGE_SIZE;
  let attempts = 0;
  while (filteredResults().length < needed && lastCursor() && attempts < MAX_AUTO_FETCH_PAGES) {
    const page = await searchHfGgufModels(searchQuery(), prefs.sort, prefs.dir, lastCursor());
    if (epoch !== searchEpoch) return { capped: false };
    pages.push(page);
    attempts++;
  }
  return { capped: attempts >= MAX_AUTO_FETCH_PAGES && filteredResults().length < needed && !!lastCursor() };
}

async function runFreshSearch() {
  const epoch = ++searchEpoch;
  searching = true;
  setSearchMsg("Searching…");
  expandedRepo = null;
  renderRepos();
  // A repo id or link opens that repo straight away, at the top of the results.
  const direct = parseRepo(prefs.query);
  try {
    const page = await searchHfGgufModels(searchQuery(), prefs.sort, prefs.dir, null);
    if (epoch !== searchEpoch) return;
    directRepo = null;
    if (direct) {
      directRepo = page.results.find((r) => r.id.toLowerCase() === direct.toLowerCase())?.id ?? null;
      if (!directRepo) {
        page.results.unshift({ id: direct, downloads: 0, likes: 0, created_at: null, last_modified: null });
        directRepo = direct;
      }
    }
    pages = [page];
    pageIndex = 0;
    await fillTo(0, epoch);
    if (epoch !== searchEpoch) return;
    setSearchMsg(filteredResults().length ? "" : page.results.length ? "No results match your parameter filter. Widen it above." : "No repos found.");
    if (directRepo) void toggleRepo(directRepo);
  } catch (err) {
    if (epoch !== searchEpoch) return;
    setSearchMsg(`Search error: ${err instanceof Error ? err.message : String(err)}`);
  } finally {
    if (epoch === searchEpoch) searching = false;
    renderRepos();
  }
}

/** The filter changed: back to page 1, topped up from HF if the narrower filter left it short. */
async function refilter() {
  const epoch = ++searchEpoch;
  pageIndex = 0;
  setSearchMsg("");
  renderRepos();
  if (!pages.length) return;
  searching = true;
  try {
    await fillTo(0, epoch);
    if (epoch !== searchEpoch) return;
    if (!filteredResults().length) setSearchMsg(lastCursor() ? "No matches yet. Click Next to keep looking, or widen the filter." : "No results match your parameter filter. Widen it above.");
  } catch (err) {
    if (epoch === searchEpoch) setSearchMsg(`Search error: ${err instanceof Error ? err.message : String(err)}`);
  } finally {
    if (epoch === searchEpoch) searching = false;
    renderRepos();
  }
}

async function goNext() {
  setSearchMsg("");
  const epoch = searchEpoch;
  searching = true;
  renderRepos();
  try {
    const { capped } = await fillTo(pageIndex + 1, epoch);
    if (epoch !== searchEpoch) return;
    if (filteredResults().length > (pageIndex + 1) * HF_PAGE_SIZE) pageIndex++;
    else setSearchMsg(capped ? "Haven't pulled enough matching results yet. Click Next to keep looking, or widen the filter." : "No further results match your parameter filter.");
  } catch (err) {
    if (epoch === searchEpoch) setSearchMsg(`Search error: ${err instanceof Error ? err.message : String(err)}`);
  } finally {
    if (epoch === searchEpoch) searching = false;
    renderRepos();
  }
}

async function toggleRepo(repo: string) {
  if (expandedRepo === repo) {
    expandedRepo = null;
    renderRepos();
    return;
  }
  expandedRepo = repo;
  try {
    history.replaceState(null, "", `?repo=${encodeURIComponent(repo)}`);
  } catch {
    // the address just stays as it is
  }
  renderRepos();
  if (filesByRepo.has(repo)) return;
  try {
    filesByRepo.set(repo, await listHfGgufFiles(repo));
  } catch (err) {
    filesByRepo.set(repo, { error: err instanceof Error ? err.message : String(err) });
  }
  renderRepos();
  void readRepoHeaders(repo);
}

/** The header facts of one quant, or why there are none. */
async function readChip(repo: string, chip: HfQuantChip, listing: { path: string; size: number | null }[], long = false): Promise<ChipFit> {
  try {
    return { facts: await readModelFacts(repo, chip.file, { parts: modelParts(chip.file, listing), tables: tableCandidates(listing), long }) };
  } catch (err) {
    if (err instanceof HeaderError && err.kind) return { kind: err.kind };
    return { error: shownError(err), long: err instanceof HeaderError && err.reason === "too_large" };
  }
}

/** Reads the very long header the user clicked on. */
async function readLongHeader(repo: string, chip: HfQuantChip) {
  const files = filesByRepo.get(repo);
  if (!Array.isArray(files)) return;
  const key = fitKey(repo, chip.file);
  chipFits.delete(key);
  renderRepos();
  chipFits.set(key, await readChip(repo, chip, files.map((f) => ({ path: f.path, size: f.size_bytes })), true));
  if (expandedRepo === repo) renderRepos();
}

/** Reads each quant's header (about 6 MB, never the weights), four at a time. */
async function readRepoHeaders(repo: string) {
  const files = filesByRepo.get(repo);
  if (!Array.isArray(files)) return;
  const listing = files.map((f) => ({ path: f.path, size: f.size_bytes }));
  const queue = groupHfFilesByTier(files).flatMap((t) => t.chips).filter((c) => c.kind === "quant" && !chipFits.has(fitKey(repo, c.file)));
  const worker = async () => {
    for (;;) {
      const chip = queue.shift();
      if (!chip) return;
      chipFits.set(fitKey(repo, chip.file), await readChip(repo, chip, listing));
      if (expandedRepo === repo) renderRepos();
    }
  };
  await Promise.all([worker(), worker(), worker(), worker()]);
}

function el<K extends keyof HTMLElementTagNameMap>(tag: K, cls?: string, text?: string): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
}

const hfRepoUrl = (repo: string) => `https://huggingface.co/${repo}`;
const hfFileUrl = (repo: string, file: string) => `https://huggingface.co/${repo}/blob/main/${file.split("/").map(encodeURIComponent).join("/")}`;

interface FitView {
  mark: string;
  headline: string;
  lines: string[];
  facts?: ModelFacts;
  noFit?: boolean;
}

/** The "not checked yet" mark in this theme's colours: a faint outline, a stronger question mark. */
function uncheckedMark(): string {
  return readTheme() === "dark" ? uncheckedSvg(14, "#ab9f8d", "#d2c8b9") : uncheckedSvg(14, "#8a7d6a", "#6b5f50");
}

function chipFit(repo: string, chip: HfQuantChip): FitView {
  const f = chipFits.get(fitKey(repo, chip.file));
  if (!f) return { mark: uncheckedMark(), headline: "Reading the header…", lines: [] };
  if (f.error || !f.facts) return { mark: f.long ? "⚠️" : uncheckedMark(), headline: f.error ?? "Unreadable header", lines: [] };
  const mem = machine();
  if (mem.vramUnknown) return { mark: uncheckedMark(), headline: "Type the VRAM size to check this", lines: [], facts: f.facts };
  const s = settings();
  const a = evaluateFit(f.facts, mem, s, deviceBudget(mem, s));
  return {
    mark: a.grade != null ? gradeSvg(a.scale, a.grade, { px: 14, dark: readTheme() === "dark" }) : uncheckedMark(),
    headline: a.headline,
    lines: a.details,
    facts: f.facts,
    noFit: a.grade == null,
  };
}

function renderChip(repo: string, chip: HfQuantChip): HTMLElement {
  const box = el("span", `chip${openChip.get(repo) === chip.file ? " open" : ""}`);
  if (chip.aux) box.title = chip.aux.tooltip;
  if (chip.kind === "quant") {
    const fit = chipFit(repo, chip);
    const mark = el("button", "mark");
    mark.type = "button";
    mark.title = fit.headline;
    mark.setAttribute("aria-label", `${chip.label}: ${fit.headline}`);
    setHtml(mark, fit.mark);
    mark.addEventListener("click", () => {
      if (chipFits.get(fitKey(repo, chip.file))?.long) {
        openChip.set(repo, chip.file);
        void readLongHeader(repo, chip);
        return;
      }
      openChip.set(repo, openChip.get(repo) === chip.file ? "" : chip.file);
      renderRepos();
    });
    box.append(mark);
  }
  if (chip.kind === "mmproj" || chip.kind === "imatrix" || chip.aux) box.append(el("span", "tag", chip.aux?.label ?? chip.kind));
  const a = el("a", "q", chip.label);
  a.href = hfFileUrl(repo, chip.file);
  a.target = "_blank";
  a.rel = "noopener";
  box.append(a, el("span", "size", `${formatBytes(chip.sizeBytes)}${chip.files.length > 1 ? ` · ${chip.files.length} parts` : ""}`));
  return box;
}

function renderRepoBody(repo: string): HTMLElement {
  const body = el("div", "repo-body");
  const files = filesByRepo.get(repo);
  if (!files) {
    body.append(el("p", "note", "Loading files…"));
    return body;
  }
  if (!Array.isArray(files)) {
    body.append(el("p", "note warn", files.error));
    return body;
  }
  if (files.length === 0) {
    body.append(el("p", "note", "No .gguf files found in this repo."));
    return body;
  }
  const tiers = groupHfFilesByTier(files);
  for (const chip of tiers.flatMap((t) => t.chips)) {
    const kind = chipFits.get(fitKey(repo, chip.file))?.kind;
    if (kind) Object.assign(chip, { kind: "aux", aux: NOT_MODEL_TAGS[kind] });
  }
  const quants = tiers.flatMap((t) => t.chips).filter((c) => c.kind === "quant");
  const read = quants.filter((c) => chipFits.has(fitKey(repo, c.file))).length;
  const first = quants.map((c) => chipFits.get(fitKey(repo, c.file))?.facts).find(Boolean);
  // The model's shape and the header progress on the left, the app's "Will it fit?" on the right.
  const top = el("div", "repo-top");
  if (quants.length) top.append(repoToaster(repo, read < quants.length));
  top.append(el("div", "repo-facts", [
    first ? `${first.expertCount ? "MoE" : "Dense"} · ${transformerLayers(first)} layers${first.trainedCtx ? ` · max context ${ctxLabel(first.trainedCtx)}` : ""}` : "",
    read < quants.length ? `Reading headers: ${read} of ${quants.length}` : "",
  ].filter(Boolean).join(" · ")));
  if (quants.length && !prefs.moreDetails) {
    const all = el("button", `fit-all${fitAll.has(repo) ? " on" : ""}`, "Will it fit? ");
    all.type = "button";
    all.title = "Check every quant against this machine";
    all.setAttribute("aria-pressed", String(fitAll.has(repo)));
    all.append(el("span", undefined, "❓"));
    all.addEventListener("click", () => {
      if (!fitAll.delete(repo)) fitAll.add(repo);
      renderRepos();
    });
    top.append(all);
  }
  body.append(top);
  for (const tier of tiers) {
    const row = el("div", "tier");
    const chips = el("div", "chips");
    for (const c of tier.chips) chips.append(renderChip(repo, c));
    row.append(el("div", "tier-label", tier.label), chips);
    body.append(row);
  }
  // The clicked quant's verdict, or every quant's with More details on.
  const open = openChip.get(repo);
  for (const c of prefs.moreDetails || fitAll.has(repo) ? quants : quants.filter((q) => q.file === open)) {
    const fit = chipFit(repo, c);
    const d = el("div", "verdict");
    const h = el("div", "verdict-head");
    const m = el("span", "mark");
    setHtml(m, fit.mark);
    h.append(m, el("span", "q", c.label), el("span", undefined, fit.headline));
    d.append(h);
    if (fit.lines.length) {
      const ul = el("ul");
      for (const l of fit.lines) ul.append(el("li", undefined, l));
      d.append(ul);
    }
    body.append(d);
  }
  // The memory notice under the quants, as on Hugging Face pages.
  if (!prefs.hideNotices && quants.length && read === quants.length) {
    const fits = quants.map((c) => chipFit(repo, c)).filter((f) => f.facts);
    if (!machine().vramUnknown && fits.length && fits.every((f) => f.noFit)) {
      body.append(el("p", "note warn notice", "None of these quants fits this machine's memory. Try a smaller model, a shorter context, or less memory kept free."));
    }
  }
  return body;
}

function renderRepos() {
  const list = $("repos");
  list.replaceChildren();
  for (const r of visibleResults()) {
    const item = el("div", `repo${expandedRepo === r.id ? " open" : ""}`);
    const head = el("button", "repo-head");
    head.type = "button";
    head.addEventListener("click", () => void toggleRepo(r.id));
    const name = el("span", "repo-name");
    const slash = r.id.indexOf("/");
    if (slash > 0) name.append(el("span", "muted", `${r.id.slice(0, slash)} / `));
    const a = el("a", undefined, r.id.slice(slash + 1));
    a.href = hfRepoUrl(r.id);
    a.target = "_blank";
    a.rel = "noopener";
    a.title = "Open the model card on Hugging Face";
    a.addEventListener("click", (e) => e.stopPropagation());
    name.append(a);
    // Each fact its own piece, so a narrow page wraps between them, not inside one.
    const meta = el("span", "repo-meta");
    for (const part of [
      formatRelativeTime(r.last_modified) && `updated ${formatRelativeTime(r.last_modified)}`,
      r.downloads ? `${r.downloads.toLocaleString()} downloads` : "",
      r.likes ? `${r.likes.toLocaleString()} likes` : "",
      formatRelativeTime(r.created_at) && `added ${formatRelativeTime(r.created_at)}`,
    ]) if (part) meta.append(el("span", "fact", part));
    meta.append(el("span", "chev"));
    head.append(name, meta);
    item.append(head);
    if (expandedRepo === r.id) item.append(renderRepoBody(r.id));
    list.append(item);
  }
  $<HTMLButtonElement>("prev").disabled = pageIndex === 0 || searching;
  $<HTMLButtonElement>("next").disabled = searching || !(filteredResults().length > (pageIndex + 1) * HF_PAGE_SIZE || lastCursor());
  $("pager").hidden = !pages.length;
  $("pageNo").textContent = `Page ${pageIndex + 1}`;
}

/** The app's two-handle Parameters range: two native sliders over one drawn track. */
function wireParams() {
  const lo = $<HTMLInputElement>("paramsLo");
  const hi = $<HTMLInputElement>("paramsHi");
  const max = PARAMS_STOPS.length - 1;
  const labels = $("paramsLabels");
  for (const t of PARAMS_LABELS) labels.append(el("span", undefined, t));
  for (const r of [lo, hi]) r.max = String(max);
  const clear = $<HTMLButtonElement>("clearFilters");
  const paint = () => {
    lo.value = String(prefs.paramsLo);
    hi.value = String(prefs.paramsHi);
    const sel = $("paramsSel");
    sel.style.left = `${(prefs.paramsLo / max) * 100}%`;
    sel.style.right = `${100 - (prefs.paramsHi / max) * 100}%`;
    [...labels.children].forEach((s, i) => s.classList.toggle("on", i === prefs.paramsLo || i === prefs.paramsHi));
    clear.hidden = !paramsFiltered();
  };
  let timer = 0;
  const changed = () => {
    paint();
    savePrefs();
    clearTimeout(timer);
    timer = window.setTimeout(() => void refilter(), 150);
  };
  lo.addEventListener("input", () => {
    prefs.paramsLo = Math.min(Number(lo.value), prefs.paramsHi);
    changed();
  });
  hi.addEventListener("input", () => {
    prefs.paramsHi = Math.max(Number(hi.value), prefs.paramsLo);
    changed();
  });
  clear.addEventListener("click", () => {
    prefs.paramsLo = 0;
    prefs.paramsHi = max;
    changed();
  });
  paint();
}

function wireSearch() {
  const q = $<HTMLInputElement>("query");
  const fromUrl = parseRepo(new URLSearchParams(location.search).get("repo") ?? "");
  if (fromUrl) prefs.query = fromUrl;
  q.value = prefs.query;
  $("searchForm").addEventListener("submit", (e) => {
    e.preventDefault();
    prefs.query = q.value;
    savePrefs();
    void runFreshSearch();
  });
  const sort = $<HTMLSelectElement>("sort");
  for (const o of HF_SORT_OPTIONS) sort.append(new Option(o.label, o.value));
  sort.value = prefs.sort;
  const dirBtn = $<HTMLButtonElement>("sortDir");
  const renderDir = () => {
    dirBtn.hidden = prefs.sort === "relevance";
    dirBtn.textContent = prefs.dir === "asc" ? "↑" : "↓";
    dirBtn.title = prefs.dir === "asc" ? "Ascending" : "Descending";
    dirBtn.setAttribute("aria-label", dirBtn.title);
  };
  renderDir();
  sort.addEventListener("change", () => {
    prefs.sort = sort.value as HfSortField;
    savePrefs();
    renderDir();
    void runFreshSearch();
  });
  dirBtn.addEventListener("click", () => {
    prefs.dir = prefs.dir === "asc" ? "desc" : "asc";
    savePrefs();
    renderDir();
    void runFreshSearch();
  });
  wireParams();
  $("prev").addEventListener("click", () => {
    setSearchMsg("");
    pageIndex = Math.max(0, pageIndex - 1);
    renderRepos();
  });
  $("next").addEventListener("click", () => void goNext());
  void runFreshSearch();
}

/* ---------- drawing ---------- */

function render() {
  const mem = machine();
  const scale = memoryScale(mem);
  // Only what the bars can't show.
  $("machineNote").textContent = prefs.hideNotices ? "" : mem.kind === "cpu" ? "CPU only: the model runs from RAM." : mem.vramUnknown ? "Type the VRAM size to check models." : "";
  // What if goes first: it shows or hides the real-memory block, and Keep free
  // places its value by measuring that block (all zeros while it is hidden).
  renderWhatIf();
  renderKeep("ram");
  renderKeep("vram");
  showCtx(prefs.ctx);
  renderRepos();
  setHtml($("legend"), fitGrades(scale, loadsTablesWhole(mem))
    .map((g) => `<span class="mark">${gradeSvg(scale, g, { px: 14, dark: readTheme() === "dark" })}</span><span>${fitGradeLegendLabel(scale, g)}</span>`)
    .join(""));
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

/* ---------- the popup's checkboxes ---------- */

function wireChecks() {
  const check = (id: string, key: "moreDetails" | "hideNotices" | "whatIf") => {
    const box = $<HTMLInputElement>(id);
    box.checked = prefs[key];
    box.addEventListener("change", () => {
      prefs[key] = box.checked;
      savePrefs();
      render();
    });
  };
  check("moreDetails", "moreDetails");
  check("hideNotices", "hideNotices");
  check("whatIfOn", "whatIf");
  for (const id of ["ram", "vram"] as const) {
    const key = id === "ram" ? "whatIfRamGb" : "whatIfVramGb";
    wireWhatIfTrack($(`whatIf_${id}`), () => ({ model: whatIfModels[id], value: whatIfValue(id) }), (mib) => {
      prefs[key] = mib / 1024;
      savePrefs();
      render();
    });
  }
  renderWhatIf();
}

/** What if: imagined RAM and VRAM replace yours in the checks, on the popup's lever; yours stay as they are. */
const whatIfModels: Record<"ram" | "vram", WhatIfModel> = { ram: whatIfModel("ram", 0), vram: whatIfModel("vram", 0) };

/** The imagined size, MiB; until the lever is moved, your own. */
function whatIfValue(id: "ram" | "vram"): number {
  const v = id === "ram" ? prefs.whatIfRamGb : prefs.whatIfVramGb;
  return v == null ? whatIfModels[id].own : v * 1024;
}

function renderWhatIf() {
  $("memory").classList.toggle("whatif", prefs.whatIf);
  $("memTitle").textContent = prefs.whatIf ? "What if" : "This machine";
  const real = machine({ ...settings(), whatIf: false });
  const unified = real.kind === "unified";
  whatIfModels.ram = whatIfModel(unified ? "unified" : "ram", real.ramTotalMib ?? 0);
  whatIfModels.vram = whatIfModel("vram", real.kind === "vram" && !real.vramUnknown ? real.deviceTotalMib : 0);
  $("whatIfVramRow").hidden = unified;
  $("whatIfRamLabel").textContent = unified ? "Unified memory" : "RAM";
  for (const id of ["ram", "vram"] as const) {
    // A page can't see what is in use: your own size is all free.
    $(`whatIfReal_${id}`).classList.toggle("empty", whatIfModels[id].own <= 0);
    const track = $(`whatIf_${id}`);
    drawWhatIf({ notches: $(`whatIfNotches_${id}`), track, value: $(`whatIfVal_${id}`) }, whatIfModels[id], whatIfValue(id));
    track.title = `Imagined ${id === "ram" ? "RAM" : "VRAM"} size`;
  }
}

/* ---------- hardware from the Hugging Face profile ---------- */

let hfItems: HfHardwareItem[] = [];

const hwKey = (i: HfHardwareItem) => `${i.sku.join("|")}|${i.mem ?? ""}|${i.num ?? 1}`;
const hwLabel = (i: HfHardwareItem) => {
  const [kind, vendor, model] = i.sku;
  const name = [vendor && vendor !== "-" ? vendor : "", model].filter(Boolean).join(" ");
  const n = (i.num ?? 1) > 1 ? `${i.num}× ` : "";
  const mem = i.mem ? `, ${i.mem} GB${kind === "CPU" ? " RAM" : kind === "Apple Silicon" ? " unified" : ""}` : "";
  return `${n}${name}${mem}${kind === "CPU" ? " (CPU)" : ""}`;
};

/** Puts the ticked profile items into the machine fields: GPUs add up to the VRAM, CPUs to the RAM, Apple silicon to unified memory. */
function applyHfSelection() {
  const on = hfItems.filter((i) => !prefs.hfOff.includes(hwKey(i)));
  if (on.length === 0) return;
  let vram = 0, ram = 0, apple = 0;
  for (const i of on) {
    const mem = (i.mem ?? 0) * (i.num ?? 1);
    const [kind] = i.sku;
    if (kind === "GPU") {
      vram += mem;
    } else if (kind === "Apple Silicon") {
      apple += mem;
    } else if (kind === "CPU") ram += i.mem ?? 0;
  }
  if (vram > 0) {
    prefs.memType = "vram";
    prefs.vramGb = vram;
    if (ram > 0) prefs.ramGb = ram;
    else if (apple > 0) prefs.ramGb = apple;
  } else if (apple > 0) {
    prefs.memType = "unified";
    prefs.vramGb = apple;
    prefs.ramGb = apple;
  } else if (ram > 0) {
    prefs.memType = "cpu";
    prefs.ramGb = ram;
  }
  savePrefs();
  syncMachineInputs();
}

function syncMachineInputs() {
  $<HTMLSelectElement>("memType").value = prefs.memType;
  $<HTMLInputElement>("vram").value = prefs.vramGb == null ? "" : String(prefs.vramGb);
  $<HTMLInputElement>("ram").value = String(prefs.ramGb);
}

function renderHfList() {
  const list = $("hfList");
  list.replaceChildren();
  if (hfItems.length < 2) return;
  for (const i of hfItems) {
    const key = hwKey(i);
    const lab = el("label");
    const box = el("input");
    box.type = "checkbox";
    box.checked = !prefs.hfOff.includes(key);
    box.addEventListener("change", () => {
      prefs.hfOff = box.checked ? prefs.hfOff.filter((k) => k !== key) : [...prefs.hfOff, key];
      if (!hfItems.some((x) => !prefs.hfOff.includes(hwKey(x)))) {
        // At least one stays ticked.
        prefs.hfOff = prefs.hfOff.filter((k) => k !== key);
        box.checked = true;
        return;
      }
      applyHfSelection();
      render();
    });
    lab.append(box, el("span", undefined, hwLabel(i)));
    list.append(lab);
  }
}

async function loadHf(user: string, apply: boolean) {
  const note = $("hfNote");
  const name = user.trim().replace(/^@/, "").replace(/^https?:\/\/(www\.)?huggingface\.co\//i, "").split("/")[0];
  if (!name) return;
  note.textContent = "Loading…";
  try {
    const res = await hfFetch(`https://huggingface.co/api/users/${encodeURIComponent(name)}/overview`, { credentials: "omit" });
    if (res.status === 404) throw new Error("No such Hugging Face user.");
    if (res.status === 429) throw new Error(rateLimitError(res.headers));
    if (!res.ok) throw new Error(`Hugging Face API: HTTP ${res.status}`);
    const body = (await res.json()) as { hardwareItems?: unknown };
    hfItems = (Array.isArray(body.hardwareItems) ? (body.hardwareItems as HfHardwareItem[]) : []).filter((i) => Array.isArray(i?.sku));
    if (prefs.hfUser !== name) prefs.hfOff = [];
    prefs.hfUser = name;
    savePrefs();
    if (hfItems.length === 0) {
      note.textContent = `${name} has no hardware in their profile. Add it at huggingface.co/settings/local-apps, or type it below.`;
    } else {
      note.textContent = hfItems.length > 1 ? `From ${name}'s profile. Untick what this machine doesn't have:` : `From ${name}'s profile: ${hwLabel(hfItems[0])}`;
      if (apply) applyHfSelection();
    }
  } catch (err) {
    hfItems = [];
    note.textContent = err instanceof Error ? err.message : String(err);
  }
  renderHfList();
  render();
}

/* ---------- Sign in with Hugging Face ---------- */

// The Space's README has hf_oauth: true, so Hugging Face gives the page an
// OAuth client id (window.huggingface.variables). Sign-in only reads who the
// user is (scopes openid profile); the hardware list comes from their public
// profile. The token is not kept: only the username is remembered.

function renderHfLogin() {
  const btn = $<HTMLButtonElement>("hfLogin");
  const who = $("hfWho");
  if (prefs.hfUser) {
    who.textContent = prefs.hfUser;
    btn.textContent = "Sign out";
  } else {
    who.textContent = "";
    btn.textContent = "Sign in";
  }
}

async function wireHfLogin() {
  const btn = $<HTMLButtonElement>("hfLogin");
  const hasOAuth = Boolean((window as { huggingface?: { variables?: { OAUTH_CLIENT_ID?: string } } }).huggingface?.variables?.OAUTH_CLIENT_ID);
  btn.addEventListener("click", async () => {
    if (prefs.hfUser) {
      prefs.hfUser = "";
      prefs.hfOff = [];
      hfItems = [];
      savePrefs();
      $("hfNote").textContent = "Signed out. Your machine's fields stay as they are.";
      renderHfList();
      renderHfLogin();
      return;
    }
    if (!hasOAuth) {
      $("hfNote").textContent = "Sign-in works on the Hugging Face Space only.";
      return;
    }
    location.href = await oauthLoginUrl({ scopes: "openid profile" });
  });
  renderHfLogin();
  try {
    const result = hasOAuth ? await oauthHandleRedirectIfPresent() : false;
    if (result) {
      // Fresh sign-in: drop the ?code= from the address and fill the fields from the profile.
      history.replaceState(null, "", location.pathname + (prefs.repo ? `?repo=${encodeURIComponent(prefs.repo)}` : ""));
      await loadHf(result.userInfo.preferred_username, true);
      renderHfLogin();
      return;
    }
  } catch (err) {
    $("hfNote").textContent = `Sign-in failed: ${err instanceof Error ? err.message : String(err)}`;
  }
  // Signed in before: show the list again, but keep the remembered (maybe hand-edited) fields.
  if (prefs.hfUser) await loadHf(prefs.hfUser, false);
}

/* ---------- theme (as the popup's) ---------- */

const THEME_ICONS: Record<Theme, string> = {
  light: '<svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true"><circle cx="8" cy="8" r="3" fill="currentColor"/><path d="M8 1v2M8 13v2M1 8h2M13 8h2M3.05 3.05l1.4 1.4M11.55 11.55l1.4 1.4M3.05 12.95l1.4-1.4M11.55 4.45l1.4-1.4" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></svg>',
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
function wireTheme() {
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

/* ---------- inputs ---------- */

/* ---------- keep free: the popup's lever under each memory bar ---------- */

// A page can't see what other apps use, so the whole bar is the memory you
// typed; the lever marks where the model's share ends and the dimmed part to
// its right is kept free. Stops pull the lever as in the popup.
type KeepId = "ram" | "vram";
const KEEP_PRESETS: Record<KeepId, number[]> = { ram: [0, 2048, 4096, 6144, 8192], vram: [0, 512, 1024, 1536, 2048] };
const KEEP_STEP = 1024 / 10;
const KEEP_PULL_PX = 4;
const keepRows: Partial<Record<KeepId, ReturnType<typeof keepRow>>> = {};
const keepKey = (id: KeepId) => (id === "ram" ? "keepRamGb" : "keepVramGb") as "keepRamGb" | "keepVramGb";

function keepTotalMib(id: KeepId): number {
  if (id === "ram") return prefs.ramGb * 1024;
  const mem = machine();
  return mem.kind === "cpu" || mem.vramUnknown ? 0 : mem.deviceTotalMib;
}

function renderKeep(id: KeepId) {
  const total = keepTotalMib(id);
  const bar = $(`${id}Bar`);
  const track = $(`${id}Keep`);
  const shown = total > 0;
  bar.style.display = track.style.display = shown ? "" : "none";
  if (!shown) return;
  const keep = Math.min(total, prefs[keepKey(id)] * 1024);
  const x = Math.max(0, Math.min(1, (total - keep) / total));
  const [keepEl, edge] = bar.children as unknown as HTMLElement[];
  keepEl.style.width = `${(1 - x) * 100}%`;
  edge.style.left = `${x * 100}%`;
  const use = total - keep;
  (keepRows[id] ??= keepRow(track))(x, gb(use), gb(keep));
  // As in the popup: the value is what the model may use, so it grows to the right.
  track.setAttribute("aria-valuemin", "0");
  track.setAttribute("aria-valuemax", String(+(total / 1024).toFixed(1)));
  track.setAttribute("aria-valuenow", String(+(use / 1024).toFixed(1)));
  track.setAttribute("aria-valuetext", `${gb(use)} for the model, ${gb(keep)} kept free`);
  track.title = `The model may use ${gb(use)}.`;
}

function setKeep(id: KeepId, mib: number) {
  prefs[keepKey(id)] = Math.round(mib / KEEP_STEP) / 10;
  savePrefs();
  render();
}

function wireKeep(id: KeepId) {
  const track = $(`${id}Keep`);
  let dragging = false;
  const at = (ev: PointerEvent) => {
    const total = keepTotalMib(id);
    if (!total) return;
    const r = track.getBoundingClientRect();
    const px = Math.max(0, Math.min(r.width, ev.clientX - r.left));
    const pull = Math.min(KEEP_PULL_PX, (0.2 * r.width * 1024) / total);
    const stops = [...KEEP_PRESETS[id]];
    for (let g = 1024; g < total; g += 1024) stops.push(g);
    let best: number | null = null;
    let bd = pull;
    for (const s of stops) {
      if (s > total) continue;
      const d = Math.abs(((total - s) / total) * r.width - px);
      if (d < bd) {
        bd = d;
        best = s;
      }
    }
    setKeep(id, best ?? Math.max(0, Math.min(total, total - (px / r.width) * total)));
  };
  track.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    track.setPointerCapture(e.pointerId);
    track.classList.add("drag");
    dragging = true;
    at(e);
  });
  track.addEventListener("pointermove", (e) => {
    if (dragging) at(e);
  });
  const end = () => {
    dragging = false;
    track.classList.remove("drag");
  };
  track.addEventListener("pointerup", end);
  track.addEventListener("pointercancel", end);
  // Arrows: 0.1 GB (Shift: 1 GB). Right gives the model more, as dragging right does.
  track.addEventListener("keydown", (e) => {
    const total = keepTotalMib(id);
    if (!total) return;
    const step = e.shiftKey ? 1024 : KEEP_STEP;
    const cur = prefs[keepKey(id)] * 1024;
    let next: number | null = null;
    if (e.key === "ArrowLeft" || e.key === "ArrowDown") next = cur + step;
    else if (e.key === "ArrowRight" || e.key === "ArrowUp") next = cur - step;
    else if (e.key === "Home") next = total;
    else if (e.key === "End") next = 0;
    if (next == null) return;
    e.preventDefault();
    setKeep(id, Math.max(0, Math.min(total, next)));
  });
}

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
  setHtml($("ticks"), ticksHtml());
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
    detectedGpu = g;
    prefs.gpuName = g.name ?? "";
    gpu.textContent = g.name ?? "Not reported by your browser";
    $("detected").textContent = g.noGpu ? "Your browser renders in software: no real GPU is in use. Pick the memory type yourself." : "";
    render();
  });
}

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
