// Which of the machine's GPUs the test runs on, and the backend it needs if that is not the machine's own.

import { useEffect, useState } from "react";
import { type Backend, backendVisibleGpus, type HardwareInfo } from "../../types";

export type GpuChoice = ReturnType<typeof useGpuChoice>;

export function useGpuChoice(
  workerId: string,
  workerHardware: HardwareInfo | undefined,
  workerDefaultBackend: Backend | undefined
) {
  // Raw index into the selected worker's hardware.gpu array (the picker's
  // own display order) -- undefined means "Auto" (let llama.cpp use its own
  // default, split across every visible GPU). Distinct from the mainGpu
  // value actually sent to the server: that one must be relative to
  // whichever backend will run this request (backendVisibleGpus), which can
  // differ from this raw index whenever gpuOverrideBackend below is set --
  // see mainGpuForSubmit/mainGpuBackendForSubmit further down. Only ever
  // meaningful when that worker's own GPU list has more than one entry, see
  // showGpuPicker below.
  const [selectedGpuRawIndex, setSelectedGpuRawIndex] = useState<number | undefined>(undefined);
  // Set once the user confirms switching backends for a GPU the worker's own
  // default backend can't see at all (see GpuPicker.tsx's onChange)
  // -- the specific backend confirmed, forwarded as TestConfig.main_gpu_backend
  // so the server installs (without disturbing the worker's own default) and
  // the worker runs this one sweep against it. Cleared whenever the
  // selection changes back to Auto or a GPU the default backend already
  // covers.
  const [gpuOverrideBackend, setGpuOverrideBackend] = useState<Backend | undefined>(undefined);

  // The full, unfiltered picker -- every physically detected GPU is offered,
  // even ones the worker's current default backend can't see at all (e.g.
  // an Intel iGPU under a cuda build). Picking one of those triggers a
  // confirm prompt in GpuPicker.tsx rather than being
  // silently hidden or silently mis-routed -- see gpuOverrideBackend above.
  const gpuList = workerHardware?.gpu ?? [];
  const showGpuPicker = gpuList.length > 1;

  // The backend this run will actually execute under: the confirmed
  // override if the user picked a GPU the worker's own default backend
  // can't see, otherwise that default.
  const effectiveBackend = gpuOverrideBackend ?? workerDefaultBackend;
  const selectedGpu = selectedGpuRawIndex != null ? gpuList[selectedGpuRawIndex] : undefined;
  // mainGpu sent to the server must be relative to whichever backend will
  // actually run this request (see shared/types.ts's backendVisibleGpus'
  // doc comment on TestConfig.main_gpu) -- not selectedGpuRawIndex above,
  // which is just this picker's own display order.
  const mainGpuForSubmitRaw =
    selectedGpu && effectiveBackend ? backendVisibleGpus(gpuList, effectiveBackend).indexOf(selectedGpu) : -1;
  const mainGpuForSubmit = mainGpuForSubmitRaw >= 0 ? mainGpuForSubmitRaw : undefined;

  // A GPU picked for one worker doesn't carry over to a different one --
  // its hardware.gpu array (and therefore what index N even refers to) is
  // specific to that worker, and any pending backend-switch confirmation
  // was about that worker's own build, not the new one.
  useEffect(() => {
    setSelectedGpuRawIndex(undefined);
    setGpuOverrideBackend(undefined);
  }, [workerId]);

  return {
    gpuList,
    showGpuPicker,
    selectedGpuRawIndex,
    setSelectedGpuRawIndex,
    gpuOverrideBackend,
    setGpuOverrideBackend,
    mainGpuForSubmit,
  };
}
