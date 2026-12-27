// Shown when the sweep's GPU layers look too large for the free memory.

import type { Dispatch, SetStateAction } from "react";
import { formatBytes } from "../../utils";
import type { Sweep } from "./sweepForm";
import type { VramFitEstimate } from "./useMemoryCheck";

export function VramWarning({
  vramFitEstimate,
  setSweep,
}: {
  vramFitEstimate: VramFitEstimate;
  setSweep: Dispatch<SetStateAction<Sweep>>;
}) {
  return (
    <div className="rounded-lg border border-warning/30 bg-warning-bg px-3.5 py-2.5 text-xs text-warning">
      <span className="font-semibold">May not fit in free VRAM.</span> This model
      (~{formatBytes(vramFitEstimate.modelSizeBytes)}) at the GPU-layers value(s) you've set needs an estimated
      ~{formatBytes(vramFitEstimate.neededMib * 1024 * 1024)}, but this worker currently has only
      ~{formatBytes(vramFitEstimate.freeMib * 1024 * 1024)} free. If it doesn't fit, llama.cpp may still
      report success while silently falling back to system RAM -- results would then reflect CPU, not GPU,
      performance (see the run's "Download logs" output for a warning if that happens). This is a rough
      estimate based on average layer size, not an exact calculation, and doesn't account for which GPU a
      multi-GPU worker actually uses.
      <div className="mt-2 flex flex-wrap items-center gap-2 border-t border-warning/30 pt-2">
        <button
          type="button"
          onClick={() =>
            setSweep((s) => ({
              ...s,
              n_gpu_layers: [...new Set(s.n_gpu_layers.map((v) => Math.min(v, vramFitEstimate.safeNgl)))],
            }))
          }
          className="rounded-md border border-warning/50 px-2.5 py-1 text-xs font-semibold text-warning hover:bg-warning/10"
        >
          Cap GPU layers to ~{vramFitEstimate.safeNgl} (estimated safe)
        </button>
        <span className="text-warning/80">
          Lowers every GPU-layers value in your sweep to fit the estimate above. Still approximate -- your run
          could fail with an out-of-memory error, especially for Mixture-of-Experts models where layer sizes
          vary.
        </span>
      </div>
    </div>
  );
}
