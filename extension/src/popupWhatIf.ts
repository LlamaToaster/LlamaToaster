import { deviceInUseMib } from "./fit";
import type { MemoryPicture, RamSize } from "./hardware";
import { drawWhatIf, whatIfModel, wireWhatIfTrack, type WhatIfModel } from "./whatIfSlider";
import type { Settings } from "./settings";

import { state, type SaveSettings } from "./popupState";
import { $, APP_MIN_MIB, barApps, setBar } from "./popupBars";

// The popup's "What if" panel: imagined RAM/VRAM on the lever of whatIfSlider.ts.

const whatIfModels: Record<"ram" | "vram", WhatIfModel> = { ram: whatIfModel("ram", 0), vram: whatIfModel("vram", 0) };

function whatIfValue(id: "ram" | "vram"): number {
  const v = id === "ram" ? state.settings.whatIfRamMib : state.settings.whatIfVramMib;
  return v ?? whatIfModels[id].own;
}

export function renderWhatIf(real: MemoryPicture, ram: RamSize | null, llamaRam: number) {
  const unified = real.kind === "unified";
  const ownVram = real.kind === "vram" && !real.vramUnknown ? real.deviceTotalMib : 0;
  whatIfModels.ram = whatIfModel(unified ? "unified" : "ram", real.ramTotalMib ?? 0);
  whatIfModels.vram = whatIfModel("vram", ownVram);
  $<HTMLInputElement>("whatIfOn").checked = state.settings.whatIf;
  $("memory").classList.toggle("whatif", state.settings.whatIf);
  $("memTitle").textContent = state.settings.whatIf ? "What if" : "This machine";
  const whatIfTip = $("whatIfOn").parentElement!.getAttribute("data-tip") ?? "";
  if (state.settings.whatIf) $("memTitle").setAttribute("data-tip", whatIfTip);
  else $("memTitle").removeAttribute("data-tip");
  $("whatIfVramRow").style.display = unified ? "none" : "";
  $("whatIfRamLabel").textContent = unified ? "Unified memory" : "RAM";

  // Left half: this machine as the common bars draw it (free / in use).
  if (ram)
    setBar(
      "whatIfReal_ram",
      llamaRam,
      ram.totalMib - ram.availableMib - llamaRam,
      ram.totalMib,
      barApps(state.helperRes?.ok ? state.helperRes.reading.topRam : null, APP_MIN_MIB.ram)
    );
  setBar(
    "whatIfReal_vram",
    0,
    deviceInUseMib(real),
    ownVram,
    real.measured ? barApps(state.helper?.apps, APP_MIN_MIB.vram) : []
  );
  $("whatIfReal_ram").classList.toggle("empty", whatIfModels.ram.own <= 0);
  $("whatIfReal_vram").classList.toggle("empty", ownVram <= 0);

  // Right half: the possible sizes, brighter up to the lever.
  for (const id of ["ram", "vram"] as const) {
    const track = $(`whatIf_${id}`);
    drawWhatIf(
      { notches: $(`whatIfNotches_${id}`), track, value: $(`whatIfVal_${id}`) },
      whatIfModels[id],
      whatIfValue(id)
    );
    track.title = `Imagined ${id === "ram" ? "RAM" : "VRAM"} size`;
  }
  const note = unified ? "The GPU share follows the unified memory size. " : "";
  $("whatIfNote").textContent =
    `${note}Marks on open pages are checked against this imagined machine, with all of it free.`;
}

export function wireWhatIf(save: SaveSettings) {
  $<HTMLInputElement>("whatIfOn").addEventListener(
    "change",
    (e) => void save({ whatIf: (e.target as HTMLInputElement).checked }, true)
  );
  for (const id of ["ram", "vram"] as const) {
    const key = id === "ram" ? "whatIfRamMib" : "whatIfVramMib";
    wireWhatIfTrack(
      $(`whatIf_${id}`),
      () => ({ model: whatIfModels[id], value: whatIfValue(id) }),
      (mib, final) => void save({ [key]: mib } as Partial<Settings>, final)
    );
  }
}
