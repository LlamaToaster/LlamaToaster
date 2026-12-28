// Did the draft model really contribute? Read from llama-server's /metrics.

import type { BenchLogger } from "../bench.js";

interface SpecDecodeMetrics {
  drafted: number;
  accepted: number;
}

// Prometheus counters from llama-server's /metrics (see --metrics in
// buildArgs). Per llama-server's own doc comment these are absent entirely
// (not zeroed) until the first *completed* speculative request, so a missing
// match is a distinct, reportable condition from a present-but-zero one.
const SPEC_DRAFTED_METRIC = /^llamacpp:spec_decode_num_draft_tokens_total\s+(\S+)/m;
const SPEC_ACCEPTED_METRIC = /^llamacpp:spec_decode_num_accepted_tokens_total\s+(\S+)/m;

async function fetchSpecDecodeMetrics(port: number): Promise<SpecDecodeMetrics | undefined> {
  try {
    const res = await fetch(`http://127.0.0.1:${port}/metrics`, { signal: AbortSignal.timeout(5000) });
    if (!res.ok) return undefined;
    const text = await res.text();
    const drafted = Number(SPEC_DRAFTED_METRIC.exec(text)?.[1]);
    const accepted = Number(SPEC_ACCEPTED_METRIC.exec(text)?.[1]);
    if (!Number.isFinite(drafted) || !Number.isFinite(accepted)) return undefined;
    return { drafted, accepted };
  } catch {
    // /metrics is diagnostic only -- never let it fail an otherwise-good run.
    return undefined;
  }
}

interface SpecDecodeCheck {
  // Absent when /metrics itself was unreachable or reported no counters at
  // all -- distinct from a present metrics object with drafted: 0.
  metrics?: SpecDecodeMetrics;
  // Set for every non-confirmed outcome (missing counters, 0 drafted, 0
  // accepted) so the caller can fold it into the item's stored warning --
  // the same field TestDetail.tsx already renders in red for a "done" item
  // that still has something worth flagging (see the ppSummary/tgSummary
  // .warning pattern in ../serverBench.ts). Left undefined only when accepted > 0.
  warning?: string;
}

// Checks whether the draft model actually contributed accepted tokens this
// item, distinct from the pp/tg numbers, which stay plausible-looking
// even if speculative decoding silently never engaged (e.g. a --model-draft
// file llama-server accepted at startup but rejected/ignored per-request).
// Still logs unconditionally (not just the bad cases) so the worker's own
// log has a permanent record, but the *return value* is what actually
// reaches the stored run item / CSV export -- see runServerBench.
export async function checkSpecDecodeMetrics(
  port: number,
  label: string,
  repeats: number,
  log?: BenchLogger
): Promise<SpecDecodeCheck> {
  const metrics = await fetchSpecDecodeMetrics(port);
  if (!metrics) {
    const warning =
      `MTP: /metrics reported no speculative-decoding counters -- cannot confirm the draft model actually ran ` +
      `(spec decode may never have engaged despite --spec-type draft-mtp)`;
    log?.warn(`${label}: ${warning}`);
    return { warning };
  }
  if (metrics.drafted === 0) {
    const warning = `MTP: draft model drafted 0 tokens across ${repeats} repeat(s) -- speculative decoding did not run`;
    log?.warn(`${label}: ${warning}`);
    return { metrics, warning };
  }
  const rate = (metrics.accepted / metrics.drafted) * 100;
  if (metrics.accepted === 0) {
    const warning =
      `MTP: draft model drafted ${metrics.drafted} tokens but 0 were accepted -- draft model is not contributing ` +
      `(likely a base/draft model mismatch)`;
    log?.warn(`${label}: ${warning}`);
    return { metrics, warning };
  }
  log?.info(
    `${label}: MTP draft model confirmed working -- ${metrics.accepted}/${metrics.drafted} drafted tokens accepted (${rate.toFixed(1)}%)`
  );
  return { metrics };
}
