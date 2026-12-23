import { estimateResidentGpuLayersFromBufferSizes } from "../../shared/vramEstimate.js";
import type { OffloadInfo, ModelBufferSizes } from "./bench.js";

// Exact-vs-estimated actual-residency figure for one model.
//   layers: how many of llama.cpp's claimed GPU layers are really on the GPU
//   exact:  true when `layers` was counted from llama.cpp's own per-layer
//           "assigned to device" lines (ground truth); false when it's the
//           proportional byte-ratio estimate from shared/vramEstimate.ts
export interface ResidentLayers {
  layers: number | null;
  exact: boolean;
}

// The always-on "how many of the claimed layers actually landed in a GPU
// buffer" figure for one model. Two tiers, best available first:
//   1. EXACT -- counted from llama.cpp's own per-layer "assigned to device"
//      DEBUG lines (bench.ts's parseModelBufferSizes now carries it as
//      gpu_layers_exact). llama-bench always emits these under its own -v;
//      both llama-server paths (serverBench.ts's MTP path and loadDriver.ts's
//      probe/{engine:"server"} path) now run at --verbosity 5 specifically to
//      get them too (see those files' buildArgs). This is where the
//      MX150-class "claimed 49/49, driver never saw a CUDA device" case
//      resolves to an exact 0 instead of a guess.
//   2. Byte-ratio estimate -- proportional split of the post-allocation
//      "model buffer size" lines (shared/vramEstimate.ts's
//      estimateResidentGpuLayersFromBufferSizes), for builds too old to print
//      layer assignments.
// Null layers when there's nothing to compute against: no claim at all
// (ngl=0 / cpu backend), or no buffer report captured.
export function computeResidentLayers(
  info: OffloadInfo | null | undefined,
  buffers: ModelBufferSizes | null,
  // The N2 probe's own "resident" column (ProbeAttempts.tsx) dropped the
  // byte-ratio tier entirely -- a coarse guess sitting next to real measured
  // columns (VRAM peak, shared) read as a fact, and every probe load now runs
  // at verbosity 5 anyway (see above), so tier 2 firing there would mean the
  // exact tier failed to parse rather than an old build being probed. true
  // makes that failure surface as "--" instead of a silently-approximate
  // number. The sweep path's own callers leave this false: an older/unusual
  // llama-bench build with no -v support is still worth an estimate there.
  exactOnly = false
): ResidentLayers {
  if (!info || info.gpu_layers_loaded <= 0 || !buffers) return { layers: null, exact: false };
  if (buffers.gpu_layers_exact != null) {
    // Defensive clamp -- the loader can't have put more layers on the GPU
    // than it claimed to offload in the first place.
    return { layers: Math.min(buffers.gpu_layers_exact, info.gpu_layers_loaded), exact: true };
  }
  if (exactOnly) return { layers: null, exact: false };
  return {
    layers: estimateResidentGpuLayersFromBufferSizes(info.gpu_layers_loaded, info.total_model_layers, buffers.gpuMib, buffers.cpuMib),
    exact: false,
  };
}

// llama.cpp's own diagnostic stderr (device detection, model metadata,
// hundreds of per-tensor "loading tensor blk.N...." lines, timing breakdown)
// is always saved in full to the per-item raw JSON dump (writeRawJson below)
// regardless of log level, so nothing is lost by keeping it out of the
// worker's own info-level text log -- confirmed live that mirroring it there
// unfiltered (the previous behavior) buried the structured
// params/offload/per-run/summary lines this file now logs for every test
// (see formatItemParams and friends above) under tens of thousands of
// characters of tensor-by-tensor noise for a single MTP item alone.
// logDiagnosticOutput below still mirrors it into the log file, just at
// debug level (see LOG_LEVEL) so it's there on demand for troubleshooting
// without being what a normal `pm2 logs`/daily-log read has to scroll past.
// Filtered defensively regardless of level: both llama-server paths (the MTP
// path in serverBench.ts's buildArgs, and the {engine:"server"} path in
// loadDriver.ts's buildServerArgs) now run at the max level 5 ("debug")
// rather than 4 ("trace"), specifically to also get the per-layer "assigned
// to device" lines bench.ts's LAYER_DEVICE_LINE_RE reads for an exact
// resident-GPU-layer count -- a byte-ratio guess at level 4. The tradeoff
// is level 5's own per-token/per-draft-candidate trace, which bench.ts's
// appendBoundedOutput now caps at the live-capture stage so it can't grow
// the per-item raw JSON dump unbounded. That extra verbosity is also why a
// request/response body -- including this app's own synthetic filler-token
// prompts and the model's generated text -- could plausibly appear verbatim
// in a line at this level. Genuine llama.cpp diagnostic lines are short,
// structured, human-authored strings; a dumped prompt/response array or
// generated-text blob is not, so any line past a generous length threshold
// is elided rather than printed in full -- this trades away logging an
// unusually long *legitimate* diagnostic line (none observed live against
// either binary) for never printing raw prompt/reply content into the log.
const MAX_LOGGED_LINE_CHARS = 300;

export function filterDiagnosticOutput(stderr: string): string {
  return stderr
    .split("\n")
    .map((line) =>
      line.length > MAX_LOGGED_LINE_CHARS
        ? `${line.slice(0, MAX_LOGGED_LINE_CHARS)} ...[${
            line.length - MAX_LOGGED_LINE_CHARS
          } more chars elided -- see the raw JSON dump for the full line]`
        : line
    )
    .filter((line) => line.trim().length > 0)
    .join("\n");
}
