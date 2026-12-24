// How numbers were measured: accuracy levels, sensor sources and method versions.

// How a GPU memory figure was obtained, and how much to trust it -- see
// worker/src/vram.ts's per-backend readGpuMemory dispatcher, which is the
// only thing that ever assigns these. "unavailable" is a real, valid state
// (not an absence): whenever a GPU memory value is null, its accuracy is
// always "unavailable" and its source always null, never the other way
// around. Never fabricate a value to avoid reporting "unavailable" -- that's
// the one hard rule every backend's collection code follows.
export const GPU_MEMORY_ACCURACY_LEVELS = ["exact", "high", "estimated", "unavailable"] as const;
export type GpuMemoryAccuracyLevel = (typeof GPU_MEMORY_ACCURACY_LEVELS)[number];

// "exact" = a first-party vendor tool's per-process reading (e.g. nvidia-smi
// --query-compute-apps matched against the benchmark's own PID). "high" = a
// real driver/kernel reading that exists but isn't process-isolated (whole-
// adapter usage, e.g. Windows' GPU Adapter Memory perf counter or Linux's
// amdgpu sysfs vram_used). "estimated"/"budget"/"unified" sources are for
// backends with no direct usage reading at all (Metal's unified memory).
export const GPU_MEMORY_MEASUREMENT_SOURCES = [
  "process_gpu_usage",
  "driver_reported_memory",
  "backend_allocation_tracking",
  "memory_budget_estimate",
  "unified_memory_estimate",
] as const;
export type GpuMemoryMeasurementSource = (typeof GPU_MEMORY_MEASUREMENT_SOURCES)[number];

// M6 sensor provenance -- worst-source tracking across an item's samples,
// exactly like the memory streams above.
export const SENSOR_MEASUREMENT_SOURCES = [
  "sensor_nvidia_smi",
  "sensor_rocm_smi",
  "sensor_amdgpu_hwmon",
  "sensor_lhm",
] as const;
export type SensorMeasurementSource = (typeof SENSOR_MEASUREMENT_SOURCES)[number];

// BENCHMARKING_PLAN_V8.md §0.1 -- increments whenever measurement semantics
// change (warmup added, TTFT derived→streamed, suspect filter applied to both
// sides of a pair, stddev floor). Stamped by the worker on every ingested row;
// rows of different vintages are surfaced together but never averaged together
// in scoring or curves.
export const METHOD_VERSION = 1;

// N1's context-curve points are a real semantics change under §0.1, so they
// stamp this instead -- which is also what keeps ordinary runtime rows'
// warm-biased TTFT out of curves without a dedicated marker column.
// v5 (2026-09-17): dropped the warm_discard throwaway request ahead of the
// cold prefill (loadDriver.ts's planCurvePoint) -- the cold prefill now hits
// a genuinely unwarmed server, so its TTFT/pp are colder than v4's and must
// not be averaged with it.
// v7 (2026-09-20): every repeat is now a cold, cache-free request, and tg
// comes from llama-server's own decode timer instead of the wall-clock span
// after the first streamed chunk. The old warm repeats measured generation
// over a window that contained no generation whenever the prefix cache did
// not hold -- observed live producing 1 token / 1 ms = 1000 tok/s on a CPU
// load whose prefill ran at 15 tok/s. v5 rows carry those readings and must
// never be averaged with v7. Skips 6: FILL_CURVE_METHOD_VERSION already
// holds it, and fill-curve rows share this column AND engine "server", so
// reusing 6 here would let prefill slices leak into context curves.
// v10 (2026-11-01): weights read into RAM and locked (--load-mode mlock) instead of
// mapped and locked (mmap+mlock). RAM figures drop by the weights on the GPU, which
// mmap+mlock pinned a second time, and CPU-resident weights move to the GPU's
// pinned host buffer. Speed between the two modes has not been compared, so v7 rows
// must not be averaged with v10. Skips 8 and 9: SPEED_RUN_METHOD_VERSION and
// KNEE_METHOD_VERSION hold them.
export const CURVE_METHOD_VERSION = 10;

// The cache-free curve vintage that held weights with mmap+mlock. Named because
// stored rows still carry it and N7 bundles still have to describe it.
export const MMAP_MLOCK_CURVE_METHOD_VERSION = 7;

// N5's concurrency ladder: a server row like SERVER_METHOD_VERSION's, but split
// out when it moved to --load-mode mlock (2026-11-01). The MTP path shares that
// constant and was on mlock all along, so bumping it would falsely invalidate them.
// Below CURVE_METHOD_VERSION on purpose: profile scoring keeps a chain's highest
// vintage, and knee rows must not displace curve points there.
export const KNEE_METHOD_VERSION = 9;

// The optimization flow's baseline/confirm speed runs: the curve harness, but
// at a -c larger than the prompt, after a discarded warm-up request, and with
// whatever placement the candidate names. Their own vintage so they never
// surface as context-curve points (rows share engine "server" with curves).
export const SPEED_RUN_METHOD_VERSION = 8;

// The curve vintage that measured generation from the post-first-chunk
// wall-clock window. Named because stored rows still carry it and N7 bundles
// still have to describe -- honestly -- how they were measured.
export const WALL_CLOCK_CURVE_METHOD_VERSION = 5;

// Rows measured THROUGH llama-server (N5's concurrency ladder and the MTP
// path). Split out from METHOD_VERSION when the synthetic filler prompt became
// a tokenized mixed-register passage: on a mixture-of-experts model with
// experts on CPU, that change alone moved measured prefill by 58% (the old
// filler collapsed expert routing and read 70% above llama-bench on the same
// model and flags). llama-bench builds its own prompt internally, so its rows
// are untouched by that change and stay at METHOD_VERSION -- bumping the
// shared constant would have falsely invalidated them.
export const SERVER_METHOD_VERSION = 3;

// The MTP path (worker/src/serverBench.ts) since it sends one discarded
// warm-up request before the timed repeats (2026-11-08). Until then repeat 1
// hit a freshly started server and carried its one-time costs (pp 111 vs ~707
// tok/s on the next repeats, observed live), so v3 MTP rows include a cold
// repeat and must not be averaged with these. SERVER_METHOD_VERSION stays to
// describe the stored v3 rows. 11, not a free lower number: every value below
// is taken by a stored vintage. Profile scoring only reads sweep runs, so this
// sitting above CURVE_METHOD_VERSION cannot displace curve points.
export const MTP_METHOD_VERSION = 11;

// Prefill speed per slice of one growing prompt (shared/fillCurve.ts): each
// row's rate covers only the tokens appended on top of a cached prefix, so it
// must never be averaged with a whole-prompt pp reading.
export const FILL_CURVE_METHOD_VERSION = 6;

// The curve vintage that shipped before the filler-prompt rewrite. Kept as a
// named constant because stored rows still carry it and N7 bundles still have
// to describe how they were measured.
export const LEGACY_CURVE_METHOD_VERSION = 2;
