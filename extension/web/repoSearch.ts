// The search and each repo's quants: Hugging Face pages fetched as the filter
// and the pager need them, and every quant's header read four at a time.

import { modelParts, tableCandidates } from "../src/fileMap";
import type { NotModelKind } from "../src/headerKind";
import { HeaderError, readModelFacts, shownError, type ModelFacts } from "../src/hfHeader";
import {
  groupHfFilesByTier,
  HF_PAGE_SIZE,
  HF_SORT_OPTIONS,
  listHfGgufFiles,
  PARAMS_LABELS,
  PARAMS_STOPS,
  paramsBFromText,
  paramsInRange,
  searchHfGgufModels,
  type HfFileEntry,
  type HfQuantChip,
  type HfSearchPage,
  type HfSearchResult,
  type HfSortField,
} from "./hfSearch";
import { $, el, prefs, renderRepos, savePrefs } from "./page";

/* ---------- search and the quant table (as the LlamaToaster app's Models page) ---------- */

interface ChipFit {
  facts?: ModelFacts;
  error?: string;
  /** Not a model by itself, says the header (headerKind.ts). */
  kind?: NotModelKind;
  /** The header is far longer than usual: a click on the mark reads it. */
  long?: boolean;
}

export let pages: HfSearchPage[] = [];
export let pageIndex = 0;
export let searching = false;
let searchEpoch = 0;
export let expandedRepo: string | null = null;
/** A repo typed as owner/name or a link: always listed, whatever the filter. */
let directRepo: string | null = null;
export const filesByRepo = new Map<string, HfFileEntry[] | { error: string }>();
export const chipFits = new Map<string, ChipFit>();
/** The chip whose details are open, per repo. */
export const openChip = new Map<string, string>();
/** Repos whose "Will it fit?" shows every quant's verdict. */
export const fitAll = new Set<string>();

export const fitKey = (repo: string, file: string) => `${repo}|${file}`;
/** How many more HF pages one Next (or a narrower filter) may pull looking for matches. */
const MAX_AUTO_FETCH_PAGES = 8;

function parseRepo(input: string): string | null {
  const m =
    /^(?:https?:\/\/)?(?:www\.)?(?:huggingface\.co|hf\.co)\/([\w.-]+\/[\w.-]+)/i.exec(input.trim()) ??
    /^([\w.-]+\/[\w.-]+)\s*$/.exec(input.trim());
  return m ? m[1] : null;
}

function setSearchMsg(msg: string) {
  $("searchMsg").textContent = msg;
}

const paramsFiltered = () => prefs.paramsLo !== 0 || prefs.paramsHi !== PARAMS_STOPS.length - 1;
const matches = (r: HfSearchResult) =>
  r.id === directRepo || paramsInRange(paramsBFromText(r.id), prefs.paramsLo, prefs.paramsHi);
export const filteredResults = () => pages.flatMap((p) => p.results).filter(matches);
export const visibleResults = () => filteredResults().slice(pageIndex * HF_PAGE_SIZE, (pageIndex + 1) * HF_PAGE_SIZE);
export const lastCursor = () => pages[pages.length - 1]?.nextCursor ?? null;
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
    setSearchMsg(
      filteredResults().length
        ? ""
        : page.results.length
          ? "No results match your parameter filter. Widen it above."
          : "No repos found."
    );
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
    if (!filteredResults().length)
      setSearchMsg(
        lastCursor()
          ? "No matches yet. Click Next to keep looking, or widen the filter."
          : "No results match your parameter filter. Widen it above."
      );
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
    else
      setSearchMsg(
        capped
          ? "Haven't pulled enough matching results yet. Click Next to keep looking, or widen the filter."
          : "No further results match your parameter filter."
      );
  } catch (err) {
    if (epoch === searchEpoch) setSearchMsg(`Search error: ${err instanceof Error ? err.message : String(err)}`);
  } finally {
    if (epoch === searchEpoch) searching = false;
    renderRepos();
  }
}

export async function toggleRepo(repo: string) {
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
async function readChip(
  repo: string,
  chip: HfQuantChip,
  listing: { path: string; size: number | null }[],
  long = false
): Promise<ChipFit> {
  try {
    return {
      facts: await readModelFacts(repo, chip.file, {
        parts: modelParts(chip.file, listing),
        tables: tableCandidates(listing),
        long,
      }),
    };
  } catch (err) {
    if (err instanceof HeaderError && err.kind) return { kind: err.kind };
    return { error: shownError(err), long: err instanceof HeaderError && err.reason === "too_large" };
  }
}

/** Reads the very long header the user clicked on. */
export async function readLongHeader(repo: string, chip: HfQuantChip) {
  const files = filesByRepo.get(repo);
  if (!Array.isArray(files)) return;
  const key = fitKey(repo, chip.file);
  chipFits.delete(key);
  renderRepos();
  chipFits.set(
    key,
    await readChip(
      repo,
      chip,
      files.map((f) => ({ path: f.path, size: f.size_bytes })),
      true
    )
  );
  if (expandedRepo === repo) renderRepos();
}

/** Reads each quant's header (about 6 MB, never the weights), four at a time. */
async function readRepoHeaders(repo: string) {
  const files = filesByRepo.get(repo);
  if (!Array.isArray(files)) return;
  const listing = files.map((f) => ({ path: f.path, size: f.size_bytes }));
  const queue = groupHfFilesByTier(files)
    .flatMap((t) => t.chips)
    .filter((c) => c.kind === "quant" && !chipFits.has(fitKey(repo, c.file)));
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

export function wireSearch() {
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
