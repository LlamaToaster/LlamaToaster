// The popup's checkboxes and What if: imagined RAM and VRAM in place of yours.

import { drawWhatIf, whatIfModel, wireWhatIfTrack, type WhatIfModel } from "../src/whatIfSlider";
import { machine, settings } from "./machine";
import { $, prefs, render, savePrefs } from "./page";

/* ---------- the popup's checkboxes ---------- */

export function wireChecks() {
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
    wireWhatIfTrack(
      $(`whatIf_${id}`),
      () => ({ model: whatIfModels[id], value: whatIfValue(id) }),
      (mib) => {
        prefs[key] = mib / 1024;
        savePrefs();
        render();
      }
    );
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

export function renderWhatIf() {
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
    drawWhatIf(
      { notches: $(`whatIfNotches_${id}`), track, value: $(`whatIfVal_${id}`) },
      whatIfModels[id],
      whatIfValue(id)
    );
    track.title = `Imagined ${id === "ram" ? "RAM" : "VRAM"} size`;
  }
}
