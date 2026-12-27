// One /completion request and the speeds read from it, with checks against the server's timer bug.

import { buildPromptTokens, type FillerBlocks } from "../fillerPrompt.js";
import { MAX_PLAUSIBLE_TG_TOKENS_PER_SECOND } from "../loadDriver.js";

interface CompletionTimings {
  prompt_n?: number;
  prompt_ms?: number;
  prompt_per_second?: number;
  predicted_n?: number;
  predicted_ms?: number;
  predicted_per_second?: number;
}

// One /completion call's full outcome -- timings plus the two independent
// cross-checks used by computeWallClockTgFallback below when timings itself
// is caught by the MTP timer bug (see MAX_PLAUSIBLE_TG_TOKENS_PER_SECOND).
export interface CompletionOutcome {
  timings: CompletionTimings;
  // llama-server's top-level response field (sibling of `timings`, NOT
  // `timings.predicted_n`) -- populated from the completion loop's own
  // n_decoded counter, a different code path than the corrupted
  // timings.predicted_n/predicted_ms pair. Observed live alongside a
  // predicted_n:1 / predicted_ms:0.001 garbage reading for an actual
  // 128-token generation, so it is NOT assumed trustworthy by construction --
  // callers still sanity-check it (see computeWallClockTgFallback) -- but
  // it's a genuinely separate measurement, not just a rename of the same
  // broken field.
  tokensPredicted?: number;
  // Wall-clock ms for the whole HTTP round trip (performance.now() spanning
  // the fetch call through the response body being parsed), measured on
  // this side of the connection -- entirely independent of any timer inside
  // llama-server itself, so it can't be corrupted by the same bug. Covers
  // the *whole* request (prompt processing + generation combined, since a
  // single /completion call does both); computeWallClockTgFallback isolates
  // the generation-only portion by subtracting the (separately trusted)
  // prompt_ms back out.
  wallClockMs: number;
}

// llama-server's own pre-divided *_per_second timings have been observed
// live to report wildly implausible values under MTP speculative decoding
// -- e.g. predicted_per_second: 1000000.00 for a 128-token generation on
// hardware that otherwise measures ~14 tok/s without MTP -- consistent with
// an upstream timer bug where the elapsed-ms side of the division collapses
// to a near-zero value for some repeats. Recomputing from the raw
// token-count/elapsed-ms pair (also present in the same timings object) is
// strictly no less reliable than trusting the server's own division, and an
// absolute ceiling -- generous enough that no real single-request
// prefill/decode on the hardware this tool targets could plausibly hit it,
// yet nowhere near the ~1e6 garbage value seen live -- catches whatever's
// left uncaught by that (e.g. a corrupted *_ms field itself) instead of
// silently averaging garbage into the reported result.
// The two ceilings live in loadDriver.ts (imported here): the curve path
// applies the same numbers, and two copies of a constant like this drift the
// moment one of them is tuned.

interface RateReading {
  value: number;
  // True when the computed value is outside plausible bounds (<=0 or over
  // the ceiling) -- kept and reported rather than discarded, see the two
  // call sites in ../serverBench.ts and ./summary.ts's buildPhaseSummary.
  suspect: boolean;
}

// Previously named sanitizeRate and returned undefined for an implausible
// value, silently discarding it -- a repeat whose *only* readings were all
// implausible (observed live: every tg repeat hitting the timer bug
// described above) then produced literally zero data for that test_type,
// with the item still reporting "done" (see finalizeSweepItemResult in
// app/worker/src/jobs/sweepItem.ts, which only checks results.length > 0). Now always
// returns the computed value when one exists at all, flagged suspect
// instead of erased, so the caller can still show a real number -- labeled
// as questionable -- instead of a silent gap. Returns undefined only when
// no value is computable at all (missing/non-finite fields).
export function evaluateRate(
  n: number | undefined,
  ms: number | undefined,
  perSecondFallback: number | undefined,
  ceiling: number
): RateReading | undefined {
  const value = typeof n === "number" && typeof ms === "number" && ms > 0 ? (n / ms) * 1000 : perSecondFallback;
  if (typeof value !== "number" || !Number.isFinite(value)) return undefined;
  return { value, suspect: value <= 0 || value > ceiling };
}

export async function runCompletion(
  port: number,
  nPrompt: number,
  nGen: number,
  timeoutMs: number,
  promptOffset = 0,
  fillerBlocks: FillerBlocks = []
): Promise<CompletionOutcome> {
  const startedAt = performance.now();
  const res = await fetch(`http://127.0.0.1:${port}/completion`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({
      prompt: buildPromptTokens(nPrompt, promptOffset, 0, fillerBlocks),
      n_predict: nGen,
      // Without this, llama-server stops as soon as it samples an EOS/stop
      // token instead of decoding all nGen tokens -- confirmed live on an
      // MTP run where every repeat returned tokens_predicted=1 (the
      // instruct-tuned model treating the out-of-distribution filler prompt
      // as already "finished"), which starved the draft model of anything
      // to speculate on (0 tokens drafted every time) and fed the wall-clock
      // tg fallback below a near-meaningless 1-token/lots-of-jitter ratio.
      // llama-bench's own tg loop (used for the non-MTP tests) never checks
      // for EOS either, so this keeps the two engines comparing like for like.
      ignore_eos: true,
      // Otherwise a cache hit on a repeated identical synthetic prompt would
      // skew pp timings toward zero on every repeat after the first.
      cache_prompt: false,
      stream: false,
      // Greedy decoding (llama-server treats temp<=0 as "ignore top_k/top_p,
      // always take the argmax token"), not left at the server's stochastic
      // defaults (temp 0.8 / top_p 0.95) -- makes a benchmark repeat
      // reproducible instead of sampling a different token path every time.
      // NOT confirmed to reduce the invalid-UTF-8-byte 500 described by
      // ../serverBench.ts's RETRYABLE_SERVER_PARSE_FAILURE -- live evidence points the
      // other way (the exact same failure reproduced 3/3 times once
      // sampling was made deterministic), so retries compensate by varying
      // the prompt instead of relying on this. Trade-off worth knowing:
      // greedy can degenerate into repeating one token on our already-out-
      // of-distribution filler prompt, which could measure MTP's draft-
      // acceptance rate as higher than it'd be on realistic text -- an
      // extension of the same "content is irrelevant, only token count
      // matters" approximation this whole synthetic-prompt design already
      // makes, not a new one.
      temperature: 0,
    }),
    signal: AbortSignal.timeout(timeoutMs),
  });
  if (!res.ok) {
    const text = await res.text().catch(() => "");
    throw new Error(`llama-server /completion failed: ${res.status} ${text.slice(0, 500)}`);
  }
  const data = (await res.json()) as { timings?: CompletionTimings; tokens_predicted?: number };
  // Measured after the body is fully parsed, not right after fetch() resolves
  // (which only means headers arrived) -- stream:false above means the whole
  // response is one JSON blob, so this is genuinely "request fully done."
  const wallClockMs = performance.now() - startedAt;
  if (!data.timings) throw new Error("llama-server /completion response had no timings");
  return { timings: data.timings, tokensPredicted: data.tokens_predicted, wallClockMs };
}

// Fallback tg measurement used only when llama-server's own predicted_n/
// predicted_ms pair is flagged suspect (see MAX_PLAUSIBLE_TG_TOKENS_PER_SECOND
// and evaluateRate) -- independent of that internal timer entirely, built
// from this side's own wall-clock measurement of the /completion request
// (CompletionOutcome.wallClockMs) plus the top-level tokens_predicted count.
// "Ignoring prompt processing": a single /completion call measures pp+tg
// together, so the raw wall-clock span alone would conflate a slow/fast
// prompt phase into the reported tg rate -- this subtracts the *trusted*
// prompt_ms (pp has not been observed live to hit the same timer bug) back
// out first, isolating a generation-only duration, before dividing by the
// token count. Deliberately conservative: returns undefined (caller keeps
// reporting the original suspect reading) unless every input needed is
// actually usable -- a real token count, a positive isolated duration, and
// (via the ceiling check below) a result that itself looks plausible. This
// is a prototype cross-check, not a guarantee: tokensPredicted comes from a
// different llama-server code path than the broken timings.predicted_n, but
// hasn't been proven immune to the same bug class, hence the ceiling check.
export function computeWallClockTgFallback(
  timings: CompletionTimings,
  tokensPredicted: number | undefined,
  wallClockMs: number,
  ppSuspect: boolean
): RateReading | undefined {
  if (typeof tokensPredicted !== "number" || !Number.isFinite(tokensPredicted) || tokensPredicted <= 0) {
    return undefined;
  }
  const trustedPromptMs = !ppSuspect && typeof timings.prompt_ms === "number" ? timings.prompt_ms : 0;
  const genOnlyMs = wallClockMs - trustedPromptMs;
  if (!Number.isFinite(genOnlyMs) || genOnlyMs <= 0) return undefined;
  const value = (tokensPredicted / genOnlyMs) * 1000;
  if (!Number.isFinite(value)) return undefined;
  return { value, suspect: value <= 0 || value > MAX_PLAUSIBLE_TG_TOKENS_PER_SECOND };
}
