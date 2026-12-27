// Why a load or a run died: out of memory, timed out, or something else.

// Best-effort, same honest posture as the worker's other diagnostic-only
// signals (see hardware.ts, sampler.ts's VRAM comment): a signal-killed
// process (and it wasn't our own bench_timeout_ms kill, tracked separately
// via BenchResult.timedOut) is what an OS OOM-killer looks like from here,
// and a handful of common allocator error phrases catch the rest. Won't be
// 100% precise -- some non-OOM context-creation failures may still just say
// "failed".
export const OOM_STDERR_PATTERN =
  /out of memory|failed to allocate|cudaMalloc|insufficient memory|bad_alloc|not enough (memory|vram)/i;

// A refused request for pinned host memory is survived by design: llama.cpp
// falls back to an ordinary CPU buffer and goes on loading (ggml-cuda.cu
// ggml_backend_cuda_host_buffer_type_alloc_buffer, ggml-vulkan's host buffer
// type). On Windows it happens whenever the RAM-side weights outgrow the
// adapter's shared-memory limit (half of RAM), so a large model prints it on
// every load. It must not make a later, unrelated death (ROCm's "unspecified
// launch failure", whose own trace is a 1 MiB "...pinned memory: unspecified
// launch failure" line) read as "did not fit". A fallback that also failed
// says so on its own line ("failed to allocate CPU buffer ...").
const SURVIVED_PINNED_REFUSAL_LINE_RE = /^.*(?:of pinned memory|Failed to allocate pinned memory).*$/gim;

export function stripSurvivedPinnedRefusals(stderr: string): string {
  return stderr.replace(SURVIVED_PINNED_REFUSAL_LINE_RE, "");
}

// Structural subset of BenchResult -- the only fields the verdict actually
// needs. Kept as its own type (rather than requiring a full BenchResult) so
// the runtime-server/probe path (which never produces a BenchResult at all)
// can classify a crash through the exact same rule as the llama-bench-CLI
// sweep path, instead of maintaining a second copy of this regex.
export interface FailureClassificationInput {
  stderr: string;
  signal: NodeJS.Signals | null;
  timedOut: boolean;
}

export function classifyFailure(input: FailureClassificationInput): "failed_oom" | "failed_timeout" | "failed" {
  // Checked first and unconditionally: this worker's own idle-watchdog kill
  // (BenchResult.timedOut, see ../bench.ts's runBench) is an unambiguous, known
  // reason to die -- distinct from both an OS OOM-killer's SIGKILL and any
  // OOM-flavored stderr text a slow-but-otherwise-healthy process happened
  // to have printed before going quiet.
  if (input.timedOut) {
    return "failed_timeout";
  }
  if (input.signal === "SIGKILL" || input.signal === "SIGABRT") {
    return "failed_oom";
  }
  if (OOM_STDERR_PATTERN.test(stripSurvivedPinnedRefusals(input.stderr))) {
    return "failed_oom";
  }
  return "failed";
}
