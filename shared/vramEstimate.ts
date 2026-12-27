// Cheap, honestly-approximate VRAM-fit estimate shared by the client's
// pre-flight banner (CustomTest.tsx, warning + auto-cap) and the worker's
// post-run discrepancy check (jobs/sweepItem.ts's finalizeSweepItemResult) -- one
// formula so the two numbers can never silently drift apart. Motivated by a
// diagnosed real case: a 14.2GB MoE model on a 10GB GPU had llama.cpp report
// "31/31 layers offloaded" (no error) while the actually-measured
// vram_peak_mib stayed under 1GB the whole run -- Windows' NVIDIA driver had
// silently backed the overcommitted CUDA allocation with system RAM instead
// of erroring, and llama.cpp's own "offloaded X/Y" line only ever reflects
// buffer *assignment*, never actual VRAM residency (the OS hides the
// fallback from the CUDA runtime itself, so there's no more-detailed log
// line to go parse instead).
//
// Everything is imported from here; the parts live in the files below.

export {
  hasTiedOutput,
  placeWeightBytes,
  placeWeightPools,
  rowTablesMinBytes,
  rowTableTokenRows,
  type TensorLayerBreakdown,
  type WeightPlacementBytes,
} from "./weightPlacement.js";
export {
  estimateKvCacheMib,
  estimateKvLayoutMib,
  estimateRuntimeExtrasMib,
  isKvLayout,
  kvBytesPerToken,
  type KvBytesPerToken,
  type KvGeometry,
  type KvLayout,
} from "./kvCache.js";
export {
  estimateSafeNgl,
  estimateVramNeededMib,
  VRAM_ESTIMATE_FIXED_OVERHEAD_MIB,
  type VramNeedEstimateInput,
} from "./vramNeed.js";
export {
  estimateResidentGpuLayers,
  estimateResidentGpuLayersFromBufferSizes,
  isPrefillCliff,
  isVramDiscrepancy,
  PREFILL_CLIFF_RATIO,
  VRAM_DISCREPANCY_RATIO,
  type ResidentGpuLayersInput,
} from "./gpuResidency.js";
export { maxAffordableContext, residentWeightsMibFromPeak, type MaxCtxEstimate, type MaxCtxInput } from "./maxContext.js";
export {
  computeDualPoolFit,
  MIN_FEASIBLE_CTX,
  RAM_ESTIMATE_FIXED_OVERHEAD_MIB,
  suggestPlacementConfigs,
  type DualPoolFit,
  type DualPoolInput,
  type PoolFit,
  type PoolReading,
  type SuggestedConfig,
  type SuggestedConfigLabel,
  type SuggestInput,
  type SuggestionResult,
} from "./poolFit.js";
