// What llama.cpp printed about the load: layers offloaded, where the weights went, and the memory it put on the GPU.

// llama.cpp's own one-line model-load summary, printed once *per model
// loaded* by either binary once that model's tensor loading finishes --
// confirmed live against the real binaries across -ngl 0 ("0/43"), a partial
// value ("10/43", matching the per-layer "layer N assigned to device" lines
// it also prints at this same verbosity), and full offload ("43/43"). X =
// gpu_layers_loaded, Y = total_model_layers -- Y is the GGUF's real
// transformer layer count + 1 (the output layer), not the same number as
// models.metadata.n_layer, so this is the only correct source for either
// value. Requires -v (llama-bench, see ../bench.ts's supportsVerboseFlag) or -lv 4+
// (llama-server -- both server buildArgs functions now pass 5, but this
// summary line was already present at 4, confirmed live against b10405) --
// absent at default verbosity on both binaries. `g` flag so parseOffloadLayers
// below can collect every occurrence, not just the first -- an MTP item
// loads TWO models (base + --model-draft companion) via llama-server, each
// printing its own line.
const OFFLOAD_LAYERS_RE = /load_tensors: offloaded (\d+)\/(\d+) layers to GPU/g;
// Non-global sibling of the above, for matching a single already-isolated
// line (e.g. app/worker/src/jobs/sweepItem.ts's live onStderrLine scan) without having to
// worry about a shared regex's lastIndex state across repeated .exec calls.
export const OFFLOAD_LAYERS_LINE_RE = /load_tensors: offloaded (\d+)\/(\d+) layers to GPU/;

export interface OffloadInfo {
  gpu_layers_loaded: number;
  total_model_layers: number;
}

export interface OffloadResult {
  // The base/target model's offload -- always the model at `modelPath`, and
  // (for a non-MTP item) the only model loaded at all.
  main: OffloadInfo | null;
  // The MTP/--model-draft companion's own offload, only meaningful when
  // hasMtpDraft is true. Null when hasMtpDraft is false, or when only one
  // "load_tensors: offloaded" line was actually captured (e.g. a build that
  // doesn't log the draft model's own load at this verbosity) -- there's
  // nothing to disambiguate from in that case, so the single match is
  // attributed to main and draft is left unset rather than guessed.
  draft: OffloadInfo | null;
}

// A plain llama-bench item (../bench.ts's own path) always loads exactly one
// model, so a single "offloaded X/Y" line is unambiguous. An MTP item run
// through llama-server (serverBench.ts's path, hasMtpDraft true) loads two:
// the base model and its --model-draft companion, each printing its own
// line. Simply taking the first match here (a previous behavior) silently
// reported whichever model's line happened to print first as if it were the
// base model's -- confirmed live against real MTP run output that this is
// actually the *draft* model's line, not the base model's, so
// gpu_layers_loaded/total_model_layers on every MTP row previously showed
// the tiny draft head's own e.g. "5/5" instead of the real base model's e.g.
// "43/43". Disambiguated here by total layer count instead of match
// position, which is robust regardless of which model's line prints first:
// an MTP draft/companion model is, by definition and by how much smaller
// speculative-decoding heads are than the base models they're paired with,
// always the one with far fewer transformer layers -- so of at most two
// matches, the larger total_model_layers is always the base model's line and
// the smaller is always the draft's.
export function parseOffloadLayers(stderr: string, hasMtpDraft: boolean): OffloadResult {
  const matches: OffloadInfo[] = [...stderr.matchAll(OFFLOAD_LAYERS_RE)].map((m) => ({
    gpu_layers_loaded: Number(m[1]),
    total_model_layers: Number(m[2]),
  }));
  if (matches.length === 0) return { main: null, draft: null };
  if (!hasMtpDraft || matches.length < 2) {
    const main = matches.reduce((a, b) => (b.total_model_layers > a.total_model_layers ? b : a));
    return { main, draft: null };
  }
  const [main, draft] = [...matches].sort((a, b) => b.total_model_layers - a.total_model_layers);
  return { main, draft };
}

// Live sibling of parseOffloadLayers, for a caller streaming stderr one line
// at a time (app/worker/src/jobs/sweepItem.ts's onStderrLine) that wants to surface
// offload as soon as it's known -- right when model loading finishes, well
// before the first benchmark repeat -- rather than only after the whole
// process has exited. Only ever finds the *first* model's own line this way
// (a non-MTP llama-bench item has only one anyway); the authoritative,
// disambiguated-against-a-draft-model result still comes from
// parseOffloadLayers over the full captured stderr once the process closes.
export function matchOffloadLine(line: string): OffloadInfo | null {
  const m = OFFLOAD_LAYERS_LINE_RE.exec(line);
  if (!m) return null;
  return { gpu_layers_loaded: Number(m[1]), total_model_layers: Number(m[2]) };
}

// llama.cpp's own per-backend-buffer allocation summary, printed once per
// buffer type actually *created* while loading a model's tensors, e.g.:
//   load_tensors:   CPU_Mapped model buffer size =   137.42 MiB
//   load_tensors:        CUDA0 model buffer size =  4368.51 MiB
// Unlike OFFLOAD_LAYERS_RE above -- which reflects the ggml scheduler's
// *plan* for where each layer should go, printed before any buffer is
// actually allocated -- this line is emitted after allocation, so a weight
// buffer the scheduler assigned to the GPU but that a backend-level failure
// bounced back to the CPU shows up here as CPU_Mapped, not CUDA0. This is
// the ground-truth signal app/worker/src/jobs/sweepItemResult.ts's finalizeSweepItemResult
// prefers for its VRAM-discrepancy check over the external VRAM-sample-based
// estimate, when available. VERIFIED against real captured transcripts from
// this repo's own b10605 build (llama-bench and llama-server with a real
// base+draft MTP pair): llama-bench prints these un-prefixed while
// llama-server prefixes every line with its own logger header
// ("00.02.638.073 I load_tensors: ..."), so the regex tolerates an optional
// prefix rather than anchoring at column 0. Applied per line (no `g`/`m`
// statefulness to leak lastIndex across repeated .exec calls).
export const MODEL_BUFFER_SIZE_LINE_RE = /^.*?load_tensors:\s*(\S+) model buffer size\s*=\s*([\d.]+)\s*MiB/;
// Buffers that live in host RAM, not on a GPU. CPU-resident weights are NOT
// always CPU_Mapped: with mmap off (every speed run -- --mmap 0 /
// --no-mmap / --load-mode mlock) llama.cpp's make_cpu_buft_list puts them in
// the first GPU device's pinned host buffer instead, and repacked/accelerated
// CPU layouts get their own names. Names read from b11529's ggml backends:
// CPU, CPU_Mapped, CPU_REPACK, CPU_KLEIDIAI, AMX, and <backend>_Host
// (CUDA_Host / ROCm_Host, Vulkan_Host, SYCL_Host). Verified live on b11529
// Vulkan: the same -ngl 0 load prints "Vulkan_Host model buffer" under
// --load-mode mlock and "CPU_Mapped model buffer" under mmap+mlock.
const HOST_BUFFER_NAME_RE = /^CPU|^AMX$|_Host$/i;
const PINNED_HOST_BUFFER_NAME_RE = /_Host$/i;

// llama.cpp's EXACT per-layer placement decision, printed once per layer at
// DEBUG log level -- and llama-bench runs at DEBUG whenever this app's own
// -v flag probe passes (llama-bench maps -v to GGML_LOG_LEVEL_DEBUG, verified
// against b10612's tools/llama-bench/llama-bench.cpp), so these lines are
// already in every stderr we capture:
//   load_tensors: layer  0 assigned to device CPU, is_swa = 0
//   load_tensors: layer 30 assigned to device CUDA0, is_swa = 0
// This is the ground truth the "~N/M resident" estimate could only ever
// approximate: unlike the "offloaded X/Y" claim (computed from -ngl alone,
// before any allocation, and pure fiction when e.g. cuInit failed and no
// CUDA device exists at all), these lines reflect where the loader ACTUALLY
// routed each individual layer. Counting non-CPU assignments gives an exact
// resident-on-GPU layer count. Tolerates an optional logger prefix (llama-
// server prefixes every line); the trailing ", is_swa = N" is not required --
// older builds printed this line without it.
const LAYER_DEVICE_LINE_RE = /^.*?load_tensors:\s*layer\s+\d+\s+assigned to device\s+([^\s,]+)/;
// ggml's CPU backend device/buffer name -- anything else on a layer line
// (CUDA0, CUDA1, ROCm0, Vulkan, Metal, SYCL, ...) means that layer was
// assigned to an accelerator.
const CPU_DEVICE_NAME_RE = /^CPU$/i;

export interface ModelBufferSizes {
  // Sum of every non-CPU buffer (CUDA0, CUDA1, ROCm0, Vulkan0, Metal, ...).
  gpuMib: number;
  // Sum of every host-RAM buffer (HOST_BUFFER_NAME_RE: CPU, CPU_Mapped,
  // CPU_REPACK, Vulkan_Host, CUDA_Host, ...) -- includes weights the scheduler
  // itself assigned to the CPU (e.g. the untouched remainder of a partial
  // offload), not just a sysmem-fallback bounce off a GPU assignment.
  cpuMib: number;
  // EXACT number of layers this model's own loader assigned to a GPU device,
  // counted from the per-layer "assigned to device" lines above -- not a
  // proportional split of buffer bytes like the old estimate. Null when this
  // build/item produced no layer lines at all (pre-DEBUG builds, or the item
  // died before tensor creation started): callers then fall back to the
  // byte-ratio estimate instead of inventing precision.
  gpu_layers_exact: number | null;
}

// Per-model split of ModelBufferSizes, one entry per model actually loaded.
// An MTP item (llama-server + --model-draft) loads two models, each printing
// its own "offloaded X/Y" line followed by its own buffer-size lines (order
// verified live against the real binary); a plain llama-bench item loads one.
// Each buffer-size line is attributed to whichever model's "offloaded X/Y"
// line most recently preceded it, then the resulting groups are assigned
// main-vs-draft by total layer count -- the larger transformer stack is
// always the base model, the same rule parseOffloadLayers uses, so this is
// robust regardless of load order. Null members mean "no buffer lines
// captured for that model" (draft is null on every single-model run).
export interface ModelBufferSizesByModel {
  main: ModelBufferSizes | null;
  draft: ModelBufferSizes | null;
}

// Parses the whole stderr, grouping each run of buffer-size lines under the
// "offloaded X/Y" line that precedes it -- so an MTP item's base-model
// buffers and draft-model buffers are reported separately instead of the old
// aggregated-together behavior (which the draft's tiny footprint made only
// mildly wrong for the base model but impossible to report at all for the
// draft itself -- see estimateResidentGpuLayersFromBufferSizes). Null (not
// zero) when no buffer line was ever seen -- an older build without
// -v/-lv 4 support, or an item that failed before tensor loading finished --
// so callers can tell "no GPU buffer, confirmed" apart from "we have no
// idea," exactly like OffloadResult's own null already does for the
// layer-count line.
//
// Per-model stderr ordering (verified against b10612's llama-model.cpp):
// the per-layer "assigned to device" DEBUG lines stream out DURING tensor
// creation, then the model's "offloaded X/Y" claim line, then its buffer-size
// lines. So each group's exact layer count comes from the layer lines that
// accumulated since the previous claim line, clamped to that claim's X.
export function parseModelBufferSizes(stderr: string): ModelBufferSizesByModel | null {
  const groups: ModelBufferSizes[] = [];
  const groupTotalLayers: number[] = [];
  let current = -1;
  // Layer-device lines seen since the last claim line -- flushed into the
  // next claim's group. GPU-assigned ones are counted as they arrive.
  let pendingLayerLinesSeen = false;
  let pendingGpuLayers = 0;
  for (const line of stderr.split("\n")) {
    const layerMatch = LAYER_DEVICE_LINE_RE.exec(line);
    if (layerMatch) {
      if (!CPU_DEVICE_NAME_RE.test(layerMatch[1])) pendingGpuLayers++;
      pendingLayerLinesSeen = true;
      continue;
    }
    const offloadMatch = OFFLOAD_LAYERS_LINE_RE.exec(line);
    if (offloadMatch) {
      const claimed = Number(offloadMatch[1]);
      groups.push({
        gpuMib: 0,
        cpuMib: 0,
        gpu_layers_exact: pendingLayerLinesSeen ? Math.min(pendingGpuLayers, claimed) : null,
      });
      groupTotalLayers.push(Number(offloadMatch[2]));
      current = groups.length - 1;
      pendingGpuLayers = 0;
      pendingLayerLinesSeen = false;
      continue;
    }
    const bufferMatch = MODEL_BUFFER_SIZE_LINE_RE.exec(line);
    if (!bufferMatch) continue;
    if (current === -1) {
      groups.push({ gpuMib: 0, cpuMib: 0, gpu_layers_exact: null });
      groupTotalLayers.push(-1);
      current = 0;
    }
    const mib = Number(bufferMatch[2]);
    if (!Number.isFinite(mib)) continue;
    if (HOST_BUFFER_NAME_RE.test(bufferMatch[1])) groups[current].cpuMib += mib;
    else groups[current].gpuMib += mib;
  }
  const withBuffers = groups
    .map((g, i) => ({ ...g, totalLayers: groupTotalLayers[i] }))
    .filter((g) => g.gpuMib > 0 || g.cpuMib > 0 || g.gpu_layers_exact != null);
  if (withBuffers.length === 0) return null;
  const sorted = [...withBuffers].sort((a, b) => b.totalLayers - a.totalLayers);
  return {
    main: { gpuMib: sorted[0].gpuMib, cpuMib: sorted[0].cpuMib, gpu_layers_exact: sorted[0].gpu_layers_exact },
    draft:
      sorted.length > 1
        ? { gpuMib: sorted[1].gpuMib, cpuMib: sorted[1].cpuMib, gpu_layers_exact: sorted[1].gpu_layers_exact }
        : null,
  };
}

// llama.cpp's whole allocation report for one load -- not only the weights'
// "model buffer size" lines above but every buffer created after them. As
// printed by b10956's llama-server, logger prefix included:
//
//   0.00.697.538 I load_tensors:      Vulkan0 model buffer size =   863.64 MiB
//   0.02.210.847 I llama_context: Vulkan_Host  output buffer size =     0.58 MiB
//   0.02.218.676 I llama_kv_cache:    Vulkan0 KV buffer size =    24.00 MiB
//   0.02.240.524 I sched_reserve:    Vulkan0 compute buffer size =    33.01 MiB
//   0.02.240.526 I sched_reserve: Vulkan_Host compute buffer size =     4.51 MiB
//
// plus "RS buffer size" for a hybrid model's recurrent state. Host-side buffers
// (HOST_BUFFER_NAME_RE above: CPU*, AMX, and the *_Host pinned buffers) are not
// GPU memory and are left out. Weights are summed. The caches (KV, RS) are
// summed within one run of cache lines -- a sliding-window model allocates two
// KV caches on the same device (b9503, Gemma-4 E4B at 131072 tokens:
// "Vulkan0 KV buffer size = 2048.00 MiB" for the full-attention layers, then
// "Vulkan0 KV buffer size = 40.00 MiB" for the window) -- and a later run, the
// context created again, replaces the earlier one. Compute and output keep
// their LAST size per device, because a context can be reserved more than
// once and each reservation replaces the one before. Single-model loads only --
// an MTP draft's buffers would be counted in. Null when no buffer line was seen
// at all. The shape is shared/gpuSpill.ts's GpuBufferReport.
const GPU_BUFFER_SIZE_LINE_RE = /^.*?:\s*(\S+)\s+(model|KV|RS|compute|output)\s+buffer size\s*=\s*([\d.]+)\s*MiB/;

// A pinned chunk the driver refused (see stripSurvivedPinnedRefusals): with a
// size on CUDA/ROCm ("ggml_cuda_host_malloc: failed to allocate 4048.00 MiB of
// pinned memory: out of memory") and Vulkan's host-invisible case ("failed to
// allocate 512.00 MB of pinned memory"), without one in Vulkan's usual case.
// ROCm's 1 MiB "...pinned memory: unspecified launch failure" is the trace of a
// crash, not a refusal, and is not counted.
const PINNED_REFUSAL_SIZED_RE = /failed to allocate ([\d.]+) (?:MiB|MB) of pinned memory(?:: out of memory|\s*$)/gim;
const PINNED_REFUSAL_UNSIZED_RE = /ggml_vulkan: Failed to allocate pinned memory/g;

/** A line parseGpuBufferReport counts as a refusal, for a reader that keeps only some lines. */
export function isPinnedRefusalLine(line: string): boolean {
  return line.search(PINNED_REFUSAL_SIZED_RE) >= 0 || line.search(PINNED_REFUSAL_UNSIZED_RE) >= 0;
}

export function parseGpuBufferReport(stderr: string): {
  deviceMib: number;
  contextMib: number;
  byDeviceMib: Record<string, number>;
  hostPinnedMib: number;
  cpuMappedMib: number;
  pinnedRefusedMib?: number;
  pinnedRefusalsUnsized?: number;
} | null {
  let seen = false;
  const byDeviceMib: Record<string, number> = {};
  // Host RAM the GPU driver pins: with mmap off, CPU-resident weights land in
  // <backend>_Host, which WDDM counts as this process's shared GPU memory.
  let hostPinnedMib = 0;
  // With mmap on, the same weights land in CPU_Mapped instead: an ordinary file
  // mapping, which shared GPU memory never counts.
  let cpuMappedMib = 0;
  const latest = new Map<string, { device: string; kind: string; mib: number }>();
  let caches = new Map<string, { device: string; kind: string; mib: number }>();
  let inCacheRun = false;
  for (const line of stderr.split("\n")) {
    const m = GPU_BUFFER_SIZE_LINE_RE.exec(line);
    if (!m) continue;
    seen = true;
    const isCache = m[2] === "KV" || m[2] === "RS";
    if (isCache && !inCacheRun) caches = new Map();
    inCacheRun = isCache;
    const mib = Number(m[3]);
    const pinned = PINNED_HOST_BUFFER_NAME_RE.test(m[1]);
    if (Number.isFinite(mib) && m[2] === "model" && HOST_BUFFER_NAME_RE.test(m[1]) && !pinned) cpuMappedMib += mib;
    if (!Number.isFinite(mib) || (HOST_BUFFER_NAME_RE.test(m[1]) && !pinned)) continue;
    const key = `${m[1]}:${m[2]}`;
    if (m[2] === "model") {
      if (pinned) hostPinnedMib += mib;
      else byDeviceMib[m[1]] = (byDeviceMib[m[1]] ?? 0) + mib;
    } else if (isCache) caches.set(key, { device: m[1], kind: m[2], mib: (caches.get(key)?.mib ?? 0) + mib });
    else latest.set(key, { device: m[1], kind: m[2], mib });
  }
  for (const [key, entry] of caches) latest.set(key, entry);
  if (!seen) return null;
  let contextMib = 0;
  for (const { device, kind, mib } of latest.values()) {
    if (PINNED_HOST_BUFFER_NAME_RE.test(device)) {
      hostPinnedMib += mib;
      continue;
    }
    byDeviceMib[device] = (byDeviceMib[device] ?? 0) + mib;
    if (kind === "KV" || kind === "compute") contextMib += mib;
  }
  const deviceMib = Object.values(byDeviceMib).reduce((sum, mib) => sum + mib, 0);
  // Refused chunks were reported under <backend>_Host but live in ordinary RAM.
  const pinnedRefusedMib = [...stderr.matchAll(PINNED_REFUSAL_SIZED_RE)].reduce((sum, m) => sum + Number(m[1]), 0);
  const pinnedRefusalsUnsized = (stderr.match(PINNED_REFUSAL_UNSIZED_RE) ?? []).length;
  if (pinnedRefusedMib === 0 && pinnedRefusalsUnsized === 0)
    return { deviceMib, contextMib, byDeviceMib, hostPinnedMib, cpuMappedMib };
  return {
    deviceMib,
    contextMib,
    byDeviceMib,
    hostPinnedMib: Math.max(0, hostPinnedMib - pinnedRefusedMib),
    cpuMappedMib,
    pinnedRefusedMib,
    pinnedRefusalsUnsized,
  };
}
