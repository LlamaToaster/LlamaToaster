// The calls the replay tests make, shared by the recorder (scripts/record-replay.ts)
// and the test (replay.test.ts) so both always mean the same thing: one memory
// picture and one context per call, the same settings, the same snapshot of the
// answer. Changing these changes every recorded expectation, so re-record after.

import type { FitAnswer } from "../fit";
import type { MemoryPicture } from "../hardware";
import { DEFAULT_SETTINGS, type Settings } from "../settings";

const GB = 1024;

/** Machines to check each model on. MiB throughout, like MemoryPicture. */
export const MEMORY_PRESETS: Record<string, MemoryPicture> = {
  vram8: {
    kind: "vram",
    deviceTotalMib: 8 * GB,
    deviceFreeMib: 8 * GB,
    ramTotalMib: 32 * GB,
    ramAvailableMib: 24 * GB,
    vramUnknown: false,
    measured: true,
  },
  vram24: {
    kind: "vram",
    deviceTotalMib: 24 * GB,
    deviceFreeMib: 24 * GB,
    ramTotalMib: 32 * GB,
    ramAvailableMib: 24 * GB,
    vramUnknown: false,
    measured: true,
  },
  cpu32: {
    kind: "cpu",
    deviceTotalMib: 0,
    deviceFreeMib: 0,
    ramTotalMib: 32 * GB,
    ramAvailableMib: 24 * GB,
    vramUnknown: false,
    measured: true,
  },
  unified64: {
    kind: "unified",
    deviceTotalMib: 48 * GB,
    deviceFreeMib: 48 * GB,
    ramTotalMib: 64 * GB,
    ramAvailableMib: 56 * GB,
    vramUnknown: false,
    measured: false,
    fastUnified: true,
  },
};

/** Contexts to check at: a short one, a common one, and 1M (capped at each model's own maximum). */
export const CTX_PRESETS = [4096, 65536, 1048576];

/** The popup's defaults, with the two margins fixed so the answers do not depend on the machine. */
export function replaySettings(ctx: number): Settings {
  return {
    ...DEFAULT_SETTINGS,
    ctx,
    marginMode: "preset",
    marginMib: GB,
    ramMarginMode: "preset",
    ramMarginMib: 4 * GB,
  };
}

/** The parts of a FitAnswer the replay compares: what the mark and the hover say, and the placement. */
export interface ReplayExpectation {
  level: FitAnswer["level"];
  grade: FitAnswer["grade"];
  mark: string;
  headline: string;
  ctx: number;
  ctxCapped: boolean;
  sim: FitAnswer["sim"];
}

export function snapshot(a: FitAnswer): ReplayExpectation {
  return {
    level: a.level,
    grade: a.grade,
    mark: a.mark,
    headline: a.headline,
    ctx: a.ctx,
    ctxCapped: a.ctxCapped,
    sim: a.sim,
  };
}
