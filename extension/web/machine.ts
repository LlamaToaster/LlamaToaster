import { looksUnified, memoryPicture, type MemoryPicture } from "../src/hardware";
import { DEFAULT_SETTINGS, type GpuInfo, type Settings } from "../src/settings";
import { prefs } from "./page";

/* ---------- the machine ---------- */

let detectedGpu: GpuInfo | null = null;
/** init() hands in what detectGpu found. */
export function setDetectedGpu(g: GpuInfo) {
  detectedGpu = g;
}

export function settings(): Settings {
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
    whatIfVramMib:
      prefs.whatIf && prefs.whatIfVramGb != null && prefs.memType !== "unified"
        ? Math.round(prefs.whatIfVramGb * 1024)
        : null,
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

export function machine(s: Settings = settings()): MemoryPicture {
  const ramMib = prefs.ramGb * 1024;
  // The size typed on the page is the remembered (manual) one for this card; it has no browser reading here.
  const typed = prefs.vramGb != null ? { mib: Math.round(prefs.vramGb * 1024), source: "manual" as const } : null;
  return memoryPicture(gpuInfo(), { totalMib: ramMib, availableMib: ramMib }, s, null, typed);
}
