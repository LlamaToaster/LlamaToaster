// The GPU choice, shown for a machine with more than one.

import { useRocmSupport } from "../../api/useRocmSupport";
import { type Backend, detectBackend, type HardwareInfo, type Worker } from "../../types";
import { formatGpuLabel } from "../../utils";
import { inputCls } from "./sweepForm";
import type { GpuChoice } from "./useGpuChoice";

export function GpuPicker({
  gpu: { gpuList, selectedGpuRawIndex, setSelectedGpuRawIndex, gpuOverrideBackend, setGpuOverrideBackend },
  workerPlatform,
  workerDefaultBackend,
  workerHardware,
  rocmSupport,
}: {
  gpu: GpuChoice;
  workerPlatform: NonNullable<Worker["platform"]> | undefined;
  workerDefaultBackend: Backend | undefined;
  workerHardware: HardwareInfo | undefined;
  rocmSupport: ReturnType<typeof useRocmSupport>;
}) {
  return (
    <label className="flex flex-col gap-1.5 text-sm">
      <span className="text-muted">GPU</span>
      <select
        value={selectedGpuRawIndex ?? ""}
        onChange={(e) => {
          const raw = e.target.value === "" ? undefined : Number(e.target.value);
          if (raw == null) {
            setSelectedGpuRawIndex(undefined);
            setGpuOverrideBackend(undefined);
            return;
          }
          const gpu = gpuList[raw];
          const required = workerPlatform ? detectBackend(workerPlatform, [gpu], rocmSupport) : workerDefaultBackend;
          // Only a real mismatch (both known, and different) needs
          // confirming -- an unreachable/unknown worker backend
          // falls back to "assume it matches," same as CustomTest.tsx's noGpu,
          // rather than blocking every selection on missing data.
          if (workerDefaultBackend && required && required !== workerDefaultBackend) {
            const proceed = window.confirm(
              `${formatGpuLabel(gpu)} needs the "${required}" llama.cpp backend -- this worker's build is ` +
                `currently "${workerDefaultBackend}".\n\n` +
                `Install and activate a ${required} build for just this run? (The worker's own default ` +
                `stays ${workerDefaultBackend} for every other run.)\n\n` +
                `Choose Cancel to pick a different GPU instead.`
            );
            if (!proceed) {
              // The native <select> already jumped to the clicked
              // option before this handler ran; since state (and
              // therefore the controlled `value` prop) isn't
              // changing on a cancel, nothing would otherwise force
              // the DOM back in sync with React's model -- revert it
              // imperatively instead of leaving the visible
              // selection out of sync with selectedGpuRawIndex.
              e.target.value = selectedGpuRawIndex != null ? String(selectedGpuRawIndex) : "";
              return;
            }
            setGpuOverrideBackend(required);
          } else {
            setGpuOverrideBackend(undefined);
          }
          setSelectedGpuRawIndex(raw);
        }}
        className={`${inputCls} w-56`}
      >
        <option value="">Auto (split across all GPUs)</option>
        {gpuList.map((g, i) => (
          <option key={i} value={i}>
            {i}: {formatGpuLabel(g, workerHardware?.unified_memory)}
          </option>
        ))}
      </select>
      {gpuOverrideBackend && (
        <span className="text-xs text-muted">
          Will install/activate a {gpuOverrideBackend} build for this run only.
        </span>
      )}
    </label>
  );
}
