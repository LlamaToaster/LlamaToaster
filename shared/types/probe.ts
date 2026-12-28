// The context test (probe): its job, its loads and its result.

import type { ProbeGranularity, ProbeMode } from "../probeLadder.js";
import type { Backend } from "./backends.js";
import type { Model } from "./models.js";

// N2 -- one probe's whole ladder. Success per rung = no OOM, no spill, gen
// tok/s above floor. The search itself (which axis moves, how far, when it
// stops) lives in shared/probeLadder.ts; this payload only carries what that
// module needs as inputs.
export interface TestProbeJobPayload {
  run_id: string;
  model_id: string;
  // The full record, exactly as BenchmarkJob carries it: the worker resolves
  // a path from filename/source/hf_* and cannot do that from an id alone.
  model: Model;
  candidateCtx: number;
  placement: { ngl: number; nCpuMoe?: number; slots: number };
  kvPair: [string, string];
  llama_cpp_build: string;
  llama_cpp_backend: Backend;
  main_gpu?: number;
  trained_ctx?: number | null;
  gpu_total_mib?: number | null;
  // Absent means the pre-modes behavior -- see ProbeTriggerSpec.
  mode?: ProbeMode;
  granularity?: ProbeGranularity;
  // See ProbeTriggerSpec.ladder and friends.
  ladder?: import("../moePlacement.js").PlacementState[];
  ctx_stops?: number[];
  seed?: Record<string, number>;
  cap?: Record<string, number>;
  fa?: "on" | "off";
}

// One rung of the ladder, as reported by the worker and persisted verbatim
// into probe_attempts. Every field past `spill` is optional: a worker built
// before these existed still validates, and its rows simply read "—".
export interface ProbeAttemptReport {
  candidate_ctx: number;
  ok: boolean;
  oom: boolean;
  spill: boolean;
  // The placement this rung actually loaded at. The ladder moves ngl as well
  // as context, so a row is only interpretable alongside the ngl it used.
  ngl?: number | null;
  // MemorySampler's used.mib stream -- WHOLE-ADAPTER usage (every process on
  // the GPU combined, app/worker/src/vram/common.ts's GpuMemoryReading.used doc
  // comment: "never process-isolated"), despite the name. Kept as-is for
  // back-compat with every existing consumer (CSV columns, the
  // vram_discrepancy heuristic); vram_process_peak_mib below is the
  // llama.cpp-only figure this name alone would suggest.
  vram_peak_mib?: number | null;
  // MemorySampler's own RSS peak for the probe process -- the real measured,
  // per-process RAM usage. Pairs with ram_total_peak_mib below the same way
  // vram_process_peak_mib pairs with vram_peak_mib, just with the
  // total/per-process roles on the opposite field names (RAM's per-process
  // reading came first here; VRAM's whole-adapter reading did).
  ram_peak_mib?: number | null;
  // MemorySampler's vram_process_peak_mib -- this process's OWN peak VRAM
  // usage (nvidia-smi --query-compute-apps, Windows' "GPU Process Memory"
  // counter, rocm-smi --showpids/fdinfo), as distinct from vram_peak_mib's
  // whole-adapter reading above. Absent wherever the backend/platform never
  // attributed a reading to this pid during the whole load (not a measured
  // 0), including every worker predating this reading -- which is more
  // likely here than for vram_peak_mib: per-process attribution can lag a
  // fresh spawn or never catch up on a very short load.
  vram_process_peak_mib?: number | null;
  // MemorySampler's ram_total_peak_mib -- WHOLE-SYSTEM RAM in use (every
  // process combined, si.mem().active), the RAM-side counterpart to
  // vram_peak_mib's whole-adapter reading. Absent from a worker predating
  // this reading.
  ram_total_peak_mib?: number | null;
  // MemorySampler's vram_process_shared_peak_mib -- this same process's peak
  // system-RAM-backed GPU allocation (Windows WDDM "Shared Usage" or Linux
  // amdgpu GTT, see app/worker/src/vram/common.ts's GpuMemoryReading.processShared). The
  // DIRECT measured answer to "how much silently spilled into system RAM
  // instead of erroring" -- vram_discrepancy below only ever INFERS that from
  // a needed-vs-peak gap. Null wherever no such counter/file exists at all
  // (not a measured 0), including every worker predating this reading.
  vram_shared_peak_mib?: number | null;
  // Whole-adapter system-RAM-backed GPU memory peak (every process combined),
  // the total beside vram_shared_peak_mib's llama-only figure -- the same
  // pairing vram_peak_mib has with vram_process_peak_mib. Absent where no
  // such counter exists.
  vram_shared_total_peak_mib?: number | null;
  // llama-server's own dedicated + shared GPU memory, summed within one
  // reading and peaked -- everything it claimed on the device, however the
  // driver split that between VRAM and system RAM. Absent when no per-process
  // dedicated reading was taken at all -- a platform with no such counter, or
  // a load too short for one to be attributed.
  vram_claimed_peak_mib?: number | null;
  gen_tps?: number | null;
  // Prompt-processing rate and time-to-first-token for this rung. Prefill has
  // a SEPARATE, earlier placement cliff than generation (measured: pp fell
  // 69.2 -> 17.7 t/s and ttft rose 2583 -> 10056 ms across one layer, while
  // gen tok/s kept improving for three more), so neither is derivable from
  // gen_tps and both are recorded per rung.
  pp_tps?: number | null;
  ttft_ms?: number | null;
  // Set when pp_tps collapsed against the best non-host-backed rung in the
  // same run (shared/vramEstimate.ts's isPrefillCliff). Reported, never
  // failed: the placement works, it is just a poor trade for prompt-heavy use.
  prefill_cliff?: boolean;
  // Which evidence decided vram_discrepancy -- "slope" against a comparable
  // lower-ngl rung, "ratio" for the single-rung bootstrap -- and the measured
  // slope itself, in layers of system RAM per layer added.
  host_backed_method?: "slope" | "ratio" | null;
  host_backed_slope?: number | null;
  // CONTEXT axis only: the share of this context's newly allocated memory the
  // OS put in system RAM. Sent only by workers predating the measured gpu_*
  // fields below, whose slope-based detector failed a rung above 0.6.
  kv_host_backed_frac?: number | null;
  // The measured spill (shared/gpuSpill.ts): every buffer llama.cpp reported
  // putting on the GPU, how much of that this process's dedicated VRAM did NOT
  // hold once loaded (negative when VRAM holds more, the normal clean reading),
  // and how far the dedicated readings moved -- the only tolerance the rule
  // applies. Null where the spill could not be measured; absent from a worker
  // predating them. host_backed_method/host_backed_slope/kv_host_backed_frac
  // above are what those older workers sent instead.
  gpu_buffers_mib?: number | null;
  gpu_in_system_ram_mib?: number | null;
  gpu_spill_jitter_mib?: number | null;
  // What `llama-server --list-devices` reported free on the devices the probe
  // uses, read once before its first load and repeated on every rung. With
  // gpu_buffers_mib -- sent whenever llama.cpp printed its buffers, measured
  // spill or not -- it is the probe's second target: the claim fits when it is
  // below this. Absent from a worker predating it.
  list_devices_free_mib?: number | null;
  // "full" -- loaded, prompted, generated, spill judged. "claim_stop" -- the
  // claim did not fit free VRAM once the server was ready, so the load stopped
  // there: no generation and no spill verdict. "claim_only" -- the claim fit,
  // but the load could only ever answer that target (shared/probeLadder.ts
  // nextClaimOnly), so it stopped there too. "error" -- failed for a reason
  // that is not memory, so it decides nothing about the claim. Absent = "full".
  load_kind?: "full" | "claim_stop" | "claim_only" | "error";
  // Target 2's verdict recorded at load time, per device where possible (see
  // shared/probeLadder/vocabulary.ts claimFitsFreeByDevice). Absent from older workers,
  // whose rows fall back to comparing the totals.
  claim_fits_free?: boolean | null;
  // Spill by phase. With spill_method set (shared/gpuSpill.ts
  // measureGrowthSpill): each phase's spill -- min(s, d) against the anchor --
  // and its tolerance. On earlier rows: llama.cpp's buffers minus dedicated
  // VRAM, and how far the readings moved. Null where a phase had no reading.
  spill_ready_mib?: number | null;
  spill_ready_jitter_mib?: number | null;
  spill_work_mib?: number | null;
  spill_work_jitter_mib?: number | null;
  // Which rule judged this load: "anchor" -- one of the probe's two anchor
  // loads, which every other load is measured against; "growth" -- judged as
  // growth over that anchor. Absent on rows judged against zero, and on loads
  // with no spill verdict at all (stopped at ready, failed).
  spill_method?: "anchor" | "growth" | null;
  // The worse phase's two accounts of growth since the anchor: s, this
  // process's shared GPU memory (null where no shared counter exists), and d,
  // claim growth dedicated VRAM did not take. gpu_in_system_ram_mib is then
  // min(s, d) and gpu_spill_jitter_mib the tolerance.
  spill_shared_growth_mib?: number | null;
  spill_unlanded_growth_mib?: number | null;
  /** llama.cpp's *_Host buffers, which shared GPU memory counts, and CPU_Mapped
   * model buffers, which it never sees. Null from a worker predating them. */
  gpu_host_pinned_mib?: number | null;
  gpu_cpu_mapped_mib?: number | null;
  // The ladder's own bounds (llama.cpp's -ngl ceiling for the model, and its
  // maximum context), repeated on every row so a stored probe can be re-resolved
  // exactly by shared/probeLadder.ts's probeOutcome.
  ladder_ngl_max?: number | null;
  ladder_max_ctx?: number | null;
  // Which spill failed this rung: the layers (no smaller context fixes it) or
  // the context's buffers. Null on a pass or any other failure.
  host_backed_fail?: "layers" | "cache" | null;
  // What computeDualPoolFit PREDICTED this rung would need, and what the
  // machine actually had free just before the load -- the predicted-vs-real
  // pair that until now only ever reached a log line.
  vram_needed_mib?: number | null;
  vram_free_mib?: number | null;
  ram_needed_mib?: number | null;
  ram_free_mib?: number | null;
  error?: string;
  /** N2 batch dedup -- set when this rung was reused from an earlier sibling
   * run's own measurement instead of actually being loaded (see
   * shared/api-v8.ts's ProbeDedupPoint). */
  reused_from_run_id?: string | null;
  /** True when this rung's observed vram_peak_mib came in far below
   * vram_needed_mib for the ngl it claimed -- app/worker/src/runtimeBench.ts's
   * probeSucceeded, via shared/vramEstimate.ts's isVramDiscrepancy. The same
   * silent-sysmem-fallback signature shared/vramEstimate.ts's top comment
   * documents (confirmed on both NVIDIA/CUDA and AMD/Vulkan): llama.cpp's own
   * offload claim only reflects buffer assignment, never residency. Absent
   * from a worker predating this check. */
  vram_discrepancy?: boolean;
  /** How many of `ngl`'s claimed layers actually landed in a GPU buffer, per
   * llama.cpp's own post-allocation buffer-size report (app/worker/src/bench.ts's
   * parseModelBufferSizes, via app/worker/src/benchOutput.ts's computeResidentLayers) --
   * the same claimed-vs-landed check ResultRow.gpu_layers_resident_est already
   * runs on the sweep path. Null when ngl<=0, an older worker, or the load
   * failed before tensor loading finished. */
  gpu_layers_resident_est?: number | null;
  /** True when gpu_layers_resident_est came from llama.cpp's own per-layer
   * "assigned to device" lines (an exact count, only printed under -v),
   * false when it's the coarser buffer-byte-ratio estimate. Meaningless when
   * gpu_layers_resident_est is null. */
  gpu_layers_resident_exact?: boolean;
}

// failed_unsupported: not a capacity/config failure at all -- llama-server
// rejected the model's own generated output the same way at every placement
// tried (see app/worker/src/runtimeBench.ts's LlamaServerOutputError). Distinct
// from failed/failed_oom so the UI can say "this model can't be tested"
// instead of implying a VRAM/RAM/config problem the user could fix.
export type ProbeResultStatus = "verified" | "failed" | "failed_oom" | "failed_unsupported" | "stopped";

export interface ProbeResultInput {
  status: ProbeResultStatus;
  verified_ctx_tokens: number | null;
  /**
   * The layer count the winning rung actually loaded at. The ladder searches
   * this axis in most modes, so it is routinely NOT the ngl the probe was
   * requested with -- and the stored ceiling is keyed on the placement it was
   * verified at, not the one that was asked for. Optional so a worker
   * predating this field still reports successfully (the server then falls
   * back to the requested placement, exactly as it always did).
   */
  verified_ngl?: number | null;
  margin_observed_frac?: number | null;
  method_version?: number;
  attempts: ProbeAttemptReport[];
  error?: string;
}
