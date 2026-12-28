// What the popup knows about this machine and its settings, shared by its
// parts (popup.ts reads it in and keeps it current).

import type { GpuInfo, Settings } from "./settings";
import type { HelperGpu, HelperMemory, HelperRam, HelperResult } from "./helper";

export const state = {
  settings: undefined as unknown as Settings,
  gpu: null as GpuInfo | null,
  helperRes: null as HelperResult | null,
  helper: null as HelperGpu | null,
  /** RAM type and speed: read once from the helper and kept, it doesn't change. */
  ramInfo: null as HelperRam | null,
  /** The helper's RAM figures, for a browser without its own. */
  helperMemory: null as HelperMemory | null,
};

/** popup.ts's save(): merges a settings change and re-renders. */
export type SaveSettings = (patch: Partial<Settings>, now?: boolean) => Promise<void>;
