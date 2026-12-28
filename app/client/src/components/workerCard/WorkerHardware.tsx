// The "Hardware & OS" block on a machine card.

import type { Worker } from "../../types";
import { HardwareSummary } from "../HardwareSummary";
import { Tooltip } from "../Tooltip";

export function WorkerHardware({ worker }: { worker: Worker }) {
  return (
    <div className="mt-4">
      <h4 className="text-xs font-semibold text-muted">Hardware &amp; OS</h4>
      {/* One row per piece: OS, CPU, RAM, and every GPU (max usable / total VRAM). */}
      <div className="mt-1.5">
        <HardwareSummary hardware={worker.hardware} platform={`${worker.platform} (${worker.arch})`} layout="lines" />
      </div>
      <dl className="mt-1.5 grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-sm">
        {worker.hardware?.nvidia_driver && (
          <>
            <dt className="text-muted">NVIDIA driver</dt>
            <dd className="text-fg">
              {worker.hardware.nvidia_driver.version}
              <span className="text-muted">
                {" "}
                · runs CUDA up to{" "}
                <Tooltip text="Reported by nvidia-smi on the machine itself -- this is what decides which llama.cpp CUDA build variant (cuda-12.x vs cuda-13.x) can load here.">
                  <span className="cursor-help underline decoration-dotted underline-offset-2">
                    {worker.hardware.nvidia_driver.cuda_version}
                  </span>
                </Tooltip>
              </span>
            </dd>
          </>
        )}
      </dl>
    </div>
  );
}
