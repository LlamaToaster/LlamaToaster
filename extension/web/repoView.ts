// The repo list as drawn: each repo's head, its quants with their marks, and the verdicts.

import { NOT_MODEL_TAGS } from "../src/fileMap";
import type { ModelFacts } from "../src/hfHeader";
import { transformerLayers } from "../src/layers";
import { deviceBudget, evaluateFit } from "../src/fit";
import { ctxLabel } from "../src/settings";
import { render as fill } from "../src/dom";
import { readTheme } from "../src/theme";
import { gradeNode, uncheckedNode } from "../../shared/breadMarks";
import type { MarkupNode } from "../../shared/markup";
import toasterSvg from "virtual:toaster-svg";
import { formatBytes, formatRelativeTime, groupHfFilesByTier, HF_PAGE_SIZE, type HfQuantChip } from "./hfSearch";
import { machine, settings } from "./machine";
import { $, el, prefs } from "./page";
import {
  chipFits,
  expandedRepo,
  filesByRepo,
  filteredResults,
  fitAll,
  fitKey,
  lastCursor,
  openChip,
  pageIndex,
  pages,
  readLongHeader,
  searching,
  toggleRepo,
  visibleResults,
} from "./repoSearch";

// One toaster per repo, kept across renders so its animations run on instead of restarting.
const toasters = new Map<string, HTMLElement>();

/** The repo's toaster, as on Hugging Face pages: busy while its headers are read, on fire once they all are. */
function repoToaster(repo: string, reading: boolean): HTMLElement {
  let t = toasters.get(repo);
  if (!t) {
    t = el("span", `lt-toaster${reading ? "" : " lt-fire"}`);
    t.setAttribute("aria-hidden", "true");
    fill(t, toasterSvg);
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

const hfRepoUrl = (repo: string) => `https://huggingface.co/${repo}`;
const hfFileUrl = (repo: string, file: string) =>
  `https://huggingface.co/${repo}/blob/main/${file.split("/").map(encodeURIComponent).join("/")}`;

interface FitView {
  mark: MarkupNode;
  headline: string;
  lines: string[];
  facts?: ModelFacts;
  noFit?: boolean;
}

/** The "not checked yet" mark in this theme's colours: a faint outline, a stronger question mark. */
function uncheckedMark(): MarkupNode {
  return readTheme() === "dark" ? uncheckedNode(14, "#ab9f8d", "#d2c8b9") : uncheckedNode(14, "#8a7d6a", "#6b5f50");
}

function chipFit(repo: string, chip: HfQuantChip): FitView {
  const f = chipFits.get(fitKey(repo, chip.file));
  if (!f) return { mark: uncheckedMark(), headline: "Reading the header…", lines: [] };
  if (f.error || !f.facts)
    return { mark: f.long ? "⚠️" : uncheckedMark(), headline: f.error ?? "Unreadable header", lines: [] };
  const mem = machine();
  if (mem.vramUnknown)
    return { mark: uncheckedMark(), headline: "Type the VRAM size to check this", lines: [], facts: f.facts };
  const s = settings();
  const a = evaluateFit(f.facts, mem, s, deviceBudget(mem, s));
  return {
    mark: a.grade != null ? gradeNode(a.scale, a.grade, { px: 14, dark: readTheme() === "dark" }) : uncheckedMark(),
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
    fill(mark, fit.mark);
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
  if (chip.kind === "mmproj" || chip.kind === "imatrix" || chip.aux)
    box.append(el("span", "tag", chip.aux?.label ?? chip.kind));
  const a = el("a", "q", chip.label);
  a.href = hfFileUrl(repo, chip.file);
  a.target = "_blank";
  a.rel = "noopener";
  box.append(
    a,
    el("span", "size", `${formatBytes(chip.sizeBytes)}${chip.files.length > 1 ? ` · ${chip.files.length} parts` : ""}`)
  );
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
  top.append(
    el(
      "div",
      "repo-facts",
      [
        first
          ? `${first.expertCount ? "MoE" : "Dense"} · ${transformerLayers(first)} layers${first.trainedCtx ? ` · max context ${ctxLabel(first.trainedCtx)}` : ""}`
          : "",
        read < quants.length ? `Reading headers: ${read} of ${quants.length}` : "",
      ]
        .filter(Boolean)
        .join(" · ")
    )
  );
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
    fill(m, fit.mark);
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
      body.append(
        el(
          "p",
          "note warn notice",
          "None of these quants fits this machine's memory. Try a smaller model, a shorter context, or less memory kept free."
        )
      );
    }
  }
  return body;
}

export function renderRepos() {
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
    ])
      if (part) meta.append(el("span", "fact", part));
    meta.append(el("span", "chev"));
    head.append(name, meta);
    item.append(head);
    if (expandedRepo === r.id) item.append(renderRepoBody(r.id));
    list.append(item);
  }
  $<HTMLButtonElement>("prev").disabled = pageIndex === 0 || searching;
  $<HTMLButtonElement>("next").disabled =
    searching || !(filteredResults().length > (pageIndex + 1) * HF_PAGE_SIZE || lastCursor());
  $("pager").hidden = !pages.length;
  $("pageNo").textContent = `Page ${pageIndex + 1}`;
}
