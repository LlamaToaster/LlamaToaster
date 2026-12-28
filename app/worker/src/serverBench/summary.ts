// Averages of a run's repeats, leaving out readings that cannot be right.

import { meanAndSampleStddev } from "../../../../shared/rowStats.js";

// Sample standard deviation (n-1 denominator, Bessel's correction) --
// deliberately matches llama-bench's own stdev() (confirmed against its
// actual upstream source, tools/llama-bench/llama-bench.cpp: `sq_sum /
// (n - 1) - mean*mean*n/(n - 1)`), not population variance (n denominator).
// This function's result is the ONLY stddev source for the llama-server/MTP
// path -- the llama-bench-CLI path (bench.ts) instead trusts llama-bench's
// own reported stddev_ts verbatim -- so the two paths must use the identical
// formula or "stddev" would silently mean two different things depending on
// which engine produced a given row, even though both feed the same
// TestDetail/Compare.tsx columns side by side. n<2 has no well-defined sample
// variance (0/0) -- returns 0 rather than NaN/Infinity, since "not enough
// data to measure spread" is a more honest zero-cost default than surfacing
// not-a-number to the UI.
function average(values: number[]): { avg: number; stddev: number } {
  const { mean, stddev } = meanAndSampleStddev(values);
  return { avg: mean, stddev };
}

interface PhaseSummary {
  avg: number;
  stddev: number;
  sampleCount: number;
  suspectCount: number;
  suspectValues: number[];
  warning?: string;
}

// Prefers averaging only the clean (non-suspect) readings, same protective
// behavior the old sanitizeRate-based filtering had -- a single garbage
// reading (e.g. the observed 1,000,000 tok/s MTP timer glitch) can't skew
// the reported avg_tps. But unlike the old behavior, this never just
// vanishes a test_type: if every reading this item got was suspect, it
// falls back to averaging those anyway so a real (if flagged) number is
// still reported instead of the row being silently omitted. Returns
// undefined only when there is truly nothing at all to average.
export function buildPhaseSummary(
  phase: "pp" | "tg",
  clean: number[],
  suspect: number[],
  ceiling: number
): PhaseSummary | undefined {
  const usable = clean.length > 0 ? clean : suspect;
  if (usable.length === 0) return undefined;
  const { avg, stddev } = average(usable);
  const sampleCount = clean.length + suspect.length;
  let warning: string | undefined;
  if (suspect.length > 0) {
    const rawValues = suspect.map((v) => v.toFixed(1)).join(", ");
    warning =
      clean.length > 0
        ? `${phase}: ${suspect.length} of ${sampleCount} repeat(s) reported an implausible speed (raw: ${rawValues} tok/s, ` +
          `ceiling ${ceiling}) -- excluded from the ${avg.toFixed(2)} tok/s average above, likely the known ` +
          `llama-server MTP timing bug (ggml-org/llama.cpp#25072)`
        : `${phase}: all ${sampleCount} repeat(s) reported an implausible speed (raw: ${rawValues} tok/s, ceiling ${ceiling}) ` +
          `-- no clean reading was available, so the ${avg.toFixed(2)} tok/s average above is derived from these flagged ` +
          `values and should not be trusted; likely the known llama-server MTP timing bug (ggml-org/llama.cpp#25072)`;
  }
  return { avg, stddev, sampleCount, suspectCount: suspect.length, suspectValues: suspect, warning };
}
