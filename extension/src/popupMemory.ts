// The popup's "This machine" panel: what the browser, the helper and the
// remembered sizes say about RAM and VRAM, drawn as bars.

import { deviceBudget, deviceInUseMib } from "./fit";
import { h } from "../../shared/markup";
import { render } from "./dom";
import { ramLabel, type HelperResult } from "./helper";
import { givenRamMib, memoryPicture, readRam, type MemoryPicture, type RamSize } from "./hardware";
import { isFirefox } from "./platform";
import { gradeNode } from "../../shared/breadMarks";
import { fitGradeLegendLabel, fitGrades } from "../../shared/fitGrade";
import { loadsTablesWhole, memoryScale } from "./fit";
import { readTheme } from "./theme";
import {
  getVramStore,
  rememberVram,
  savedVram,
  vramKey,
  vramMode,
  type VramSource,
  type VramStore,
} from "./vramMemory";

import { state } from "./popupState";
import { $, APP_MIN_MIB, barApps, gb, parts, setBar, size } from "./popupBars";
import { keepDragging, keepModels, renderKeep } from "./popupKeep";
import { renderWhatIf } from "./popupWhatIf";

/** Unified memory: from this share of RAM up, the GPU counts as reaching all of it (no stripes). */
const REACH_ALL = 0.95;

/** The VRAM size shown next to the GPU name: measured by the worker, or typed by the user. */
function vramSize(mem: MemoryPicture): number | null {
  if (mem.kind !== "vram" || mem.vramUnknown) return null;
  return mem.deviceTotalMib;
}

/** The GPU's name for the store of remembered sizes: the browser's, else the worker's. */
export function cardName(): string | null {
  return state.gpu?.name ?? state.helper?.name ?? null;
}

/** What Auto would use, named for its entry while Manual is on. */
function autoSourceLabel(store: VramStore): string {
  if (state.helper && !state.helper.integrated && state.helper.vendor !== "Apple") return "measured";
  if (state.gpu?.vramMib != null) return "read by the browser";
  const key = vramKey(cardName());
  const records = key ? store[key] : undefined;
  const found = records && (["worker", "browser", "hf"] as const).find((x) => (records[x]?.mib ?? 0) > 0);
  return found ? SAVED_PILL[found] : "not found";
}

/** How a remembered size is named in the pill. */
const SAVED_PILL: Record<VramSource, string> = {
  worker: "remembered · helper",
  browser: "remembered · browser",
  hf: "from Hugging Face",
  manual: "set manually",
};

/** Remembers the sizes a live reading gave, so they stay when that source is gone. */
async function rememberLive(mem: MemoryPicture) {
  if (mem.kind !== "vram") return;
  if (state.helper && mem.measured) await rememberVram(cardName(), "worker", mem.deviceTotalMib);
  if (state.gpu?.vramMib != null) await rememberVram(cardName(), "browser", state.gpu.vramMib);
}

/** The bread marks this machine can show, best first, drawn for the theme on screen. */
export let lastLegendMem: MemoryPicture | null = null;
export function renderLegend(mem: MemoryPicture) {
  lastLegendMem = mem;
  const scale = memoryScale(mem);
  const dark = readTheme() === "dark";
  render(
    $("fitLegend"),
    ...fitGrades(scale, loadsTablesWhole(mem)).flatMap((g) => [
      h("span", { class: "mark" }, gradeNode(scale, g, { px: 14, dark })),
      h("span", null, fitGradeLegendLabel(scale, g)),
    ])
  );
}
/** Why the local helper's reading is missing, in plain text above the install command ("" when it worked). */
function helperReason(r: HelperResult | null): string {
  if (r?.ok) return "";
  // Chrome refuses a host that doesn't list this extension's ID: the helper was registered before that ID was added.
  if (r && /forbidden|not allowed/i.test(r.error))
    return "The local helper on this machine needs an update for this extension. Re-run in a terminal:";
  if (firefox && (!r || r.missing))
    return "Firefox can't see your RAM, your GPU's model or its memory. This optional helper reads them, and which apps use them. Run in a terminal:";
  if (!r || r.missing)
    return "Your browser can't see GPU memory. This optional helper reads free VRAM and which apps use it. Run in a terminal:";
  return `Local helper error (${r.error}). Re-run to update:`;
}
/** Firefox tells an extension neither the RAM's size nor the card's model. */
export const firefox = isFirefox();
export async function renderMemory() {
  const read = (await readRam()) ?? state.helperMemory;
  // No reading: the size the user typed or set on Hugging Face, all of it counted as free.
  const given = givenRamMib(state.settings);
  const ram: RamSize | null = read ?? (given != null ? { totalMib: given, availableMib: given } : null);
  // "This machine" always shows the real one; the what-if box shows the imagined one.
  const store = await getVramStore();
  const saved = savedVram(store, cardName());
  const mode = vramMode(store, cardName());
  const mem = memoryPicture(state.gpu, ram, { ...state.settings, whatIf: false }, state.helper, saved);
  void rememberLive(mem);
  const llamaRam = ram
    ? Math.min(state.helperRes?.ok ? state.helperRes.reading.llamaRamMib : 0, ram.totalMib - ram.availableMib)
    : 0;
  renderWhatIf(mem, ram, llamaRam);

  const type = ramLabel(state.ramInfo);
  // The field waits for the helper's first answer, so it doesn't flash up on a machine that has one.
  const typingRam = !read && state.helperRes != null;
  $("ramInput").hidden = !typingRam;
  $("ram").hidden = typingRam;
  const ramField = $<HTMLInputElement>("ramTotal");
  if (typingRam && document.activeElement !== ramField)
    ramField.value = given != null ? String(+(given / 1024).toFixed(1)) : "";
  $("ramSrc").textContent = state.settings.ramMib == null && given != null ? SAVED_PILL.hf : "";
  if (read) parts("ram", [gb(read.availableMib)], " free of ", [size(read.totalMib)], ...(type ? [` · ${type}`] : []));
  else parts("ram", "…");
  $("ramBar").classList.toggle("unknown", !ram);
  if (!ram) setBar("ramBar", 0, 0, 1);
  $("ram").title = state.ramInfo ? "" : "RAM type and speed come from the optional local helper";
  if (ram)
    setBar(
      "ramBar",
      llamaRam,
      ram.totalMib - ram.availableMib - llamaRam,
      ram.totalMib,
      barApps(state.helperRes?.ok ? state.helperRes.reading.topRam : null, APP_MIN_MIB.ram)
    );

  // GPU: name · VRAM size (or the memory kind when there is no own VRAM).
  // Without the helper, a software renderer means Chrome lost its GPU: say how to get it back.
  const chromeNoGpu = !state.helper && !!state.gpu?.softwareRenderer;
  const name =
    state.helper?.name ??
    (chromeNoGpu
      ? `none found · restart ${firefox ? "Firefox" : "Chrome"}`
      : state.gpu?.noGpu
        ? "none found"
        : (state.gpu?.name ?? "unknown"));
  $("gpu").title =
    !state.helper && state.gpu?.modelHidden
      ? "Firefox doesn't tell extensions the exact model. The local helper reads it."
      : chromeNoGpu
        ? `${firefox ? "Firefox" : "Chrome"} is drawing without its GPU. Restart it; if it stays this way, update the GPU driver. Installing the local helper reads the card directly.`
        : "";
  const vram = vramSize(mem);
  if (mem.kind === "vram" && vram != null) parts("gpu", `${name} · ${size(vram)}`);
  else parts("gpu", name);

  // The size input shows only when it's needed: Manual, an unknown card, or Auto with only a typed size.
  const totalInput = $<HTMLInputElement>("vramTotal");
  const typing = mem.kind === "vram" && (mode === "manual" || mem.vramUnknown || saved?.source === "manual");
  $("vramInput").hidden = !typing;
  $("vramAvail").hidden = typing;
  // Auto / Manual for dedicated VRAM; the Auto entry names the source, so the pill would repeat it.
  const modeSel = $<HTMLSelectElement>("vramMode");
  const choosing = mem.kind === "vram";
  modeSel.hidden = !choosing;
  (modeSel.previousElementSibling as HTMLElement).hidden = !choosing;
  $("vramSrc").hidden = choosing;
  if (document.activeElement !== totalInput) totalInput.value = vram != null ? String(+(vram / 1024).toFixed(1)) : "";
  const src = $("vramSrc");
  src.textContent = mem.measured
    ? "measured"
    : mem.totalFromBrowser
      ? "read by the browser"
      : mem.totalFromSaved
        ? SAVED_PILL[mem.totalFromSaved]
        : "enter";
  src.className = `pill${mem.vramUnknown ? " warn" : mem.measured || mem.totalFromBrowser ? " ok" : ""}`;
  if (choosing) {
    $("vramModeAuto").textContent =
      `Auto · ${mode === "manual" ? autoSourceLabel(store) : src.textContent === "enter" ? "not found" : src.textContent}`;
    if (document.activeElement !== modeSel) modeSel.value = mode;
  }

  renderLegend(mem);

  // "Auto" says what it found.
  const auto = memoryPicture(
    state.gpu,
    ram,
    { ...state.settings, whatIf: false, cpuOnly: false, unifiedOverride: null },
    state.helper,
    saved
  ).kind;
  $("kindAuto").textContent =
    `Auto · ${auto === "vram" ? "Dedicated VRAM" : auto === "unified" ? "Unified (shared memory)" : "CPU only"}`;
  $<HTMLSelectElement>("kind").value = state.settings.cpuOnly
    ? "cpu"
    : state.settings.unifiedOverride == null
      ? "auto"
      : state.settings.unifiedOverride
        ? "unified"
        : "vram";

  // Unified memory is one pool: one "Memory" bar under the GPU row, on the scale of the whole RAM, with the
  // part the GPU can reach striped. The RAM bar above it and its lever go; the GPU's lever is the only one.
  const uni = mem.kind === "unified" && ram != null && !typingRam;
  $("ramReal").hidden = uni;
  $("availLabel").textContent = uni
    ? "Memory"
    : mem.kind === "unified"
      ? "GPU can use"
      : mem.kind === "cpu"
        ? "Model memory"
        : "VRAM";
  // CPU only: no GPU memory to describe, so the row goes (RAM has its own above).
  $("vramRow").hidden = mem.kind === "cpu";
  if (mem.kind === "cpu") parts("vramAvail", "");
  else if (mem.vramUnknown) parts("vramAvail", "");
  // Without a reading of what other apps hold, "free" would only repeat the total: show the size alone.
  else if (mem.kind === "vram" && !mem.measured) parts("vramAvail", [size(mem.deviceTotalMib)]);
  else if (uni)
    parts("vramAvail", [gb(ram.availableMib)], " free of ", [size(ram.totalMib)], ...(type ? [` · ${type}`] : []));
  else parts("vramAvail", [gb(mem.deviceFreeMib)], " free of ", [size(mem.deviceTotalMib)]);
  // VRAM: free vs in use. LlamaToaster's own llama.cpp counts as in use here.
  // With no size known the bar is a hatched empty slot (.unknown) and has no lever (renderKeep hides it without a model).
  $("vramBar").classList.toggle("unknown", mem.kind !== "cpu" && mem.vramUnknown);
  if (mem.vramUnknown) setBar("vramBar", 0, 0, 1, []);
  else if (uni)
    setBar(
      "vramBar",
      llamaRam,
      ram.totalMib - ram.availableMib - llamaRam,
      ram.totalMib,
      barApps(state.helperRes?.ok ? state.helperRes.reading.topRam : null, APP_MIN_MIB.ram, state.helper?.apps)
    );
  else
    setBar(
      "vramBar",
      0,
      deviceInUseMib(mem),
      mem.deviceTotalMib,
      mem.measured ? barApps(state.helper?.apps, APP_MIN_MIB.vram) : []
    );
  $("vramBar").style.display = mem.kind === "cpu" ? "none" : "";
  // Stripes up to the GPU's limit; none when it can use (nearly) all of RAM, where they would only cover the bar.
  const reachShare = uni && ram.totalMib > 0 ? mem.deviceTotalMib / ram.totalMib : 1;
  const striped = uni && reachShare <= REACH_ALL;
  $("vramBar").classList.toggle("reach", striped);
  $("vramBar").querySelector<HTMLElement>("i.reach")!.style.width = `${Math.min(100, reachShare * 100)}%`;
  $("vramBar").title += striped ? ` · GPU can use up to ${gb(mem.deviceTotalMib)}` : "";
  $("legendReach").hidden = !striped;
  $("legendLlama").style.display = llamaRam > 0 ? "" : "none";
  $("legendLlamaText").textContent = uni ? "LlamaToaster" : "LlamaToaster (RAM)";

  // The size field's tooltip already says how to get the size: only the worker is offered, folded away
  // on the legend row. Shown while nothing measures free VRAM.
  const workerUp = mem.measured || !!state.helperRes?.ok;
  // (unified memory too: without the worker there is no list of what holds the memory, and the reason it is missing shows here)
  const offerWorker = mem.kind !== "cpu" && !workerUp;
  $("workerHead").hidden = !offerWorker;
  $("workerBody").hidden = !offerWorker || $("workerHead").getAttribute("aria-expanded") !== "true";
  if (offerWorker) {
    $("workerReason").textContent = helperReason(state.helperRes);
  }

  const note = $("memNote");
  note.className = "note";
  if (workerUp) {
    // The helper may take a moment to answer: the offer above disappears and this line takes its place.
    note.textContent =
      firefox && !read
        ? "The local helper on this machine is too old to read RAM for Firefox. Re-run its install command to update it."
        : "Local helper is installed: memory is read automatically.";
  } else note.textContent = "";
  // How the "GPU can use" share was found: a hover on its legend entry, and only while no helper reads it.
  const reachTip = workerUp
    ? ""
    : /apple/i.test(`${state.gpu?.vendor} ${state.gpu?.name}`)
      ? "Apple silicon: the GPU can use roughly 70-80% of RAM. This is an estimate (Apple publishes no formula); with the local helper it is read from the Mac."
      : "The GPU shares system RAM.";
  $("legendReach").title = reachTip;

  keepModels.ram = ram
    ? {
        total: ram.totalMib,
        base: ram.totalMib,
        inUse: ram.totalMib - ram.availableMib,
        mode: state.settings.ramMarginMode,
        fixed: state.settings.ramMarginMib,
        estimate: false,
      }
    : null;
  const gpuBase = mem.kind === "cpu" ? 0 : deviceBudget(mem, { ...state.settings, marginMode: "preset" }).freeMib;
  keepModels.vram =
    mem.kind === "cpu" || mem.deviceTotalMib <= 0
      ? null
      : uni
        ? // On the whole-RAM bar, like a card's VRAM: the model may fill the whole bar less what is kept free (0 at the right end); "in use now" sits where RAM in use starts.
          {
            total: ram.totalMib,
            base: ram.totalMib,
            inUse: Math.max(0, ram.totalMib - mem.deviceFreeMib),
            mode: state.settings.marginMode,
            fixed: state.settings.marginMib,
            estimate: false,
          }
        : {
            total: mem.deviceTotalMib,
            base: gpuBase,
            inUse: deviceInUseMib(mem),
            mode: state.settings.marginMode,
            fixed: state.settings.marginMib,
            estimate: !mem.measured && mem.kind === "vram",
          };
  if (keepDragging !== "ram") renderKeep("ram");
  if (keepDragging !== "vram") renderKeep("vram");
}
