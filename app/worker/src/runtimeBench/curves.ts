// The measured runs over a live server: one context point, prefill along a context's fill, and parallel streams.

import {
  CURVE_METHOD_VERSION,
  FILL_CURVE_METHOD_VERSION,
  type IngestResultInput,
  KNEE_METHOD_VERSION,
} from "../../../../shared/types.js";
import { fillBoundaries, fillTarget } from "../../../../shared/fillCurve.js";
import { meanAndSampleStddev } from "../../../../shared/rowStats.js";
import type { SweepItem } from "../../../../shared/sweep.js";
import {
  type BenchLogger,
  type BenchResult,
  collapseTensorLoadSpam,
  parseModelBufferSizes,
  parseOffloadLayers,
} from "../bench.js";
import { buildPromptTokens, fetchFillerBlocks, type FillerBlocks } from "../fillerPrompt.js";
import {
  generationRate,
  planConcurrentBatch,
  planCurvePoint,
  prefillRate,
  type RateReading,
  type RequestClass,
  type StreamSample,
  summarizeStreams,
} from "../loadDriver.js";
import { completeWithRetries, type CompletionFn, FALLBACK_GRAMMAR, streamedCompletion } from "./completion.js";

const DEFAULT_TIMEOUT_MS = 30 * 60 * 1000;

// --- N1: one curve point ----------------------------------------------------

// The configuration columns of a result row. The server refuses a row whose cache
// types are not real labels, so a choreographed point names what it ran with.
function configOfItem(item: SweepItem) {
  return {
    n_threads: item.threads,
    n_gpu_layers: item.n_gpu_layers,
    batch_size: item.batch_size,
    ubatch_size: item.ubatch_size,
    cache_type_k: item.cache_type_k,
    cache_type_v: item.cache_type_v,
    flash_attn: item.flash_attn,
    mtp: "off",
    n_gpu_layers_draft: 0,
    n_cpu_moe: item.n_cpu_moe,
  };
}

export interface CurvePointExecutionInput {
  effectiveCtx: number;
  nGen: number;
  repeats: number;
  port: number;
  /** The configuration the server runs -- stamped onto every row. */
  item: SweepItem;
  promptOffset?: number;
  completion?: CompletionFn;
  /**
   * Tokenized filler blocks (see fillerPrompt.ts). Omit and they are fetched
   * from the running server, which is the only way to get ids valid in this
   * model's vocabulary; supplied explicitly only by tests.
   */
  fillerBlocks?: FillerBlocks;
  log?: BenchLogger;
}

export interface CurvePointExecution {
  results: IngestResultInput[];
  samples: (StreamSample & { requestClass: RequestClass })[];
  warning?: string;
}

// The point itself. planCurvePoint owns the sequencing (v7: `repeats`
// cache-free requests, each with its own nonce); this owns the arithmetic
// that turns them into rows. Every repeat contributes to BOTH rows, because
// every repeat prefills the whole prompt and then generates from it:
//   * pp  <- each request's own timings.prompt_ms / prompt_n
//   * tg  <- each request's own timings.predicted_ms / predicted_n
//   * ttft/e2e <- this side's clock, one sample per repeat
// Readings that fail a cross-check are kept and flagged (suspect_count and
// suspect_samples), never silently averaged in and never silently erased --
// the same contract executeFillCurve already applies to a slice whose cache
// did not hold.
export async function executeCurvePoint(input: CurvePointExecutionInput): Promise<CurvePointExecution> {
  const completion = input.completion ?? streamedCompletion;
  const fillerBlocks = input.fillerBlocks ?? (await fetchFillerBlocks(input.port));
  const plan = planCurvePoint({
    promptTokens: input.effectiveCtx,
    nGen: input.nGen,
    repeats: input.repeats,
  });

  const samples: (StreamSample & { requestClass: RequestClass })[] = [];
  for (const step of plan) {
    const outcome = await completeWithRetries({
      completion,
      port: input.port,
      tokenCount: step.promptTokens,
      offset: input.promptOffset ?? 0,
      nonce: step.nonce,
      blocks: fillerBlocks,
      nPredict: step.nPredict,
      cachePrompt: step.cachePrompt,
      log: input.log,
    });
    samples.push({ ...outcome.sample, requestClass: step.requestClass });
  }

  const pp = samples.map(prefillRate);
  const tg = samples.map(generationRate);
  const summary = summarizeStreams(samples);

  const results: IngestResultInput[] = [];
  const shared = {
    n_depth: 0,
    ...configOfItem(input.item),
    // Choreographed points stamp their own vintage. Bumped to 7 when
    // every repeat became cache-free and tg moved to the server's own decode
    // timer; v5's tg readings were measured over a window that held no
    // generation whenever the prefix cache did not hold, so the two vintages
    // must never be averaged.
    method_version: CURVE_METHOD_VERSION,
    prompt_offset: input.promptOffset ?? 0,
    concurrency: 1,
  };

  const reasons: string[] = [];
  const row = (
    testType: "pp" | "tg",
    readings: (RateReading | null)[],
    extra: Partial<IngestResultInput>
  ): void => {
    const usable = readings.filter((r): r is RateReading => r != null);
    if (usable.length === 0) return;
    const clean = usable.filter((r) => !r.suspect).map((r) => r.value);
    const suspect = usable.filter((r) => r.suspect).map((r) => r.value);
    // Grouped by cause, with one example's own numbers: five repeats failing
    // the same cross-check are one counted sentence, not five near-identical
    // ones stacked into an unreadable warning.
    for (const kind of new Set(usable.filter((r) => r.suspect).map((r) => r.kind))) {
      const hits = usable.filter((r) => r.suspect && r.kind === kind);
      reasons.push(
        `${testType}: ${hits.length} of ${readings.length} repeat(s) flagged -- ${hits[0].reason}` +
          (hits.length > 1 ? " (and others)" : "")
      );
    }
    // An all-suspect row still reports a number rather than a silent gap, and
    // says so through suspect_count -- see serverBench/summary.ts's buildPhaseSummary
    // for the same decision and the incident that drove it.
    const basis = clean.length > 0 ? clean : suspect;
    const { mean, stddev } = meanAndSampleStddev(basis);
    results.push({
      ...shared,
      test_type: testType,
      n_prompt: input.effectiveCtx,
      avg_tps: mean,
      stddev_tps: stddev,
      // ResultRow's contract (shared/types.ts): every computable reading,
      // clean + suspect, and repeat_samples in repeat order. This path used
      // to send the averaged basis and the clean subset instead, so an
      // all-clean row read the same but a mixed one under-counted its
      // readings -- and the twin join's "suspect-only" test then misfired.
      sample_count: usable.length,
      suspect_count: suspect.length,
      repeat_samples: usable.map((r) => r.value),
      suspect_samples: suspect,
      clean_samples: clean,
      repeats_requested: input.repeats,
      ...extra,
    } as IngestResultInput);
  };

  row("pp", pp, {
    n_gen: 0,
    ttft_ms_p50: summary.ttftP50Ms ?? undefined,
    ttft_ms_p95: summary.ttftP95Ms ?? undefined,
    ttft_n: summary.ttftN,
    e2e_ms_mean: summary.e2eMeanMs ?? undefined,
  });
  // e2e is the WHOLE request on both rows -- prefill and generation together,
  // since that is what a cache-free repeat actually costs. Under v5 the tg
  // row's e2e was meant to be decode-only (a warm repeat skipping prefill),
  // which is another reason v5 and v7 rows must not be compared.
  row("tg", tg, { n_gen: input.nGen, e2e_ms_mean: summary.e2eMeanMs ?? undefined });

  // A repeat that reported no decode timing at all yields no tg reading --
  // distinct from one that yielded a flagged reading, and worth saying so
  // rather than quietly shrinking sample_count.
  const untimed = tg.filter((r) => r == null).length;
  if (untimed > 0) {
    reasons.push(`${untimed} of ${samples.length} repeat(s) reported no generation timing at all`);
  }
  const unprefilled = pp.filter((r) => r == null).length;
  if (unprefilled > 0) {
    reasons.push(`${unprefilled} of ${samples.length} repeat(s) reported no prefill timing at all`);
  }

  return {
    results,
    samples,
    warning: reasons.length > 0 ? reasons.join("; ") : undefined,
  };
}

// --- Fill curve: prefill speed along one context's fill ---------------------

export interface FillCurveExecutionInput {
  /** The server's -c; the prompt stops at fillTarget(ctx). */
  ctx: number;
  steps: number;
  repeats: number;
  port: number;
  /** The sweep item this curve belongs to -- stamped onto every row. */
  item: SweepItem;
  completion?: CompletionFn;
  fillerBlocks?: FillerBlocks;
  log?: BenchLogger;
  /** Checked before every request; a true return ends the curve early. */
  shouldStop?: () => boolean;
  onProgress?: (progress: { repeat: number; filled: number; fill: number }) => void;
  /** Awaited between requests (outside every timed window), with the tokens already in the context. */
  beforeSlice?: (info: { repeat: number; filled: number }) => Promise<void>;
}

export interface FillCurveExecution {
  results: IngestResultInput[];
  warning?: string;
  stopped: boolean;
}

// A slice reading counts only when the server prefilled (about) the slice
// itself. Far more means the prompt cache did not hold and the request
// re-prefilled from an earlier point, so its rate belongs to a different span
// of the context. The slack absorbs a token or two of BOS/prefix-match
// boundary handling.
function sliceHeld(promptN: number, expected: number): boolean {
  return Math.abs(promptN - expected) <= Math.max(2, Math.ceil(expected * 0.01));
}

// Each repeat walks the whole fill once with its own prompt (a different
// nonce), so the first slice of repeat 2 cannot reuse repeat 1's cache. Within
// a repeat, request i sends the first boundaries[i] tokens with the prompt
// cache on -- only the newly appended slice is prefilled, and that request's
// own prompt timings are the slice's rate. Every request asks for one token
// under a plain-ASCII grammar: the output is thrown away, and the grammar
// keeps llama-server's output validator (see LlamaServerOutputError) from
// failing a request over a single generated byte.
export async function executeFillCurve(input: FillCurveExecutionInput): Promise<FillCurveExecution> {
  const completion = input.completion ?? streamedCompletion;
  const blocks = input.fillerBlocks ?? (await fetchFillerBlocks(input.port));
  const fill = fillTarget(input.ctx);
  const boundaries = fillBoundaries(fill, input.steps);
  const repeats = Math.max(1, input.repeats);

  // rates[step] -> per-repeat { rate, held }
  const rates: { rate: number; held: boolean }[][] = boundaries.map(() => []);
  let stopped = false;

  outer: for (let r = 0; r < repeats; r++) {
    const tokens = buildPromptTokens(fill, 0, r + 1, blocks);
    let prev = 0;
    for (let s = 0; s < boundaries.length; s++) {
      if (input.shouldStop?.()) {
        stopped = true;
        break outer;
      }
      const end = boundaries[s];
      await input.beforeSlice?.({ repeat: r, filled: prev });
      input.onProgress?.({ repeat: r, filled: end, fill });
      const sample = await completion({
        port: input.port,
        promptTokens: tokens.slice(0, end),
        nPredict: 1,
        cachePrompt: true,
        grammar: FALLBACK_GRAMMAR,
      });
      const expected = end - prev;
      if (sample.promptMs != null && sample.promptMs > 0 && sample.promptN > 0) {
        rates[s].push({
          rate: (sample.promptN / sample.promptMs) * 1000,
          held: sliceHeld(sample.promptN, expected),
        });
      } else {
        rates[s].push({ rate: 0, held: false });
      }
      if (!sliceHeld(sample.promptN, expected)) {
        input.log?.warn(
          `fill curve: slice ${prev}..${end} prefilled ${sample.promptN} tokens (expected ${expected}) -- excluded`
        );
      }
      prev = end;
    }
    await input.beforeSlice?.({ repeat: r, filled: prev });
  }

  const { item } = input;
  const results: IngestResultInput[] = [];
  let excluded = 0;
  let prev = 0;
  for (let s = 0; s < boundaries.length; s++) {
    const end = boundaries[s];
    const all = rates[s];
    if (all.length === 0) break; // stopped before this slice was ever measured
    const clean = all.filter((x) => x.held).map((x) => x.rate);
    const suspect = all.filter((x) => !x.held).map((x) => x.rate);
    excluded += suspect.length;
    // All-suspect slices report 0, not the flagged rates: a slice whose
    // cache did not hold measured a different, larger prefill.
    const { mean, stddev } = meanAndSampleStddev(clean);
    results.push({
      test_type: "pp",
      n_prompt: end - prev,
      n_gen: 0,
      n_depth: prev,
      n_threads: item.threads,
      n_gpu_layers: item.n_gpu_layers,
      batch_size: item.batch_size,
      ubatch_size: item.ubatch_size,
      cache_type_k: item.cache_type_k,
      cache_type_v: item.cache_type_v,
      flash_attn: item.flash_attn,
      mtp: "off",
      n_gpu_layers_draft: 0,
      n_cpu_moe: item.n_cpu_moe,
      avg_tps: mean,
      stddev_tps: stddev,
      sample_count: all.length,
      suspect_count: suspect.length,
      suspect_samples: suspect,
      repeat_samples: clean,
      clean_samples: clean,
      repeats_requested: repeats,
      method_version: FILL_CURVE_METHOD_VERSION,
      prompt_offset: 0,
      concurrency: 1,
    } as IngestResultInput);
    prev = end;
  }

  return {
    results,
    stopped,
    warning:
      excluded > 0
        ? `${excluded} slice reading(s) re-prefilled more than their own slice -- the prompt cache did not hold ` +
          `(common on sliding-window models), so those readings were excluded from the curve`
        : undefined,
  };
}

// --- N5: the concurrency ladder --------------------------------------------

export interface KneeExecutionInput {
  nPrompt: number;
  nGen: number;
  repeats: number;
  slots: number[];
  port: number;
  /** The configuration the servers run -- stamped onto every row. */
  item: SweepItem;
  promptOffset?: number;
  completion?: CompletionFn;
  /** See CurvePointExecutionInput.fillerBlocks. */
  fillerBlocks?: FillerBlocks;
  log?: BenchLogger;
  /** Called before each slot count so the caller can restart the server with the right --parallel. */
  beforeSlotCount?: (slots: number) => Promise<number>;
}

// Rows land as ordinary results with `concurrency` set -- the knee itself is
// a derived read (shared/curves.ts's deriveKnee), never a stored verdict.
export async function executeKneeLadder(input: KneeExecutionInput): Promise<IngestResultInput[]> {
  const completion = input.completion ?? streamedCompletion;
  const rows: IngestResultInput[] = [];
  for (const slots of input.slots) {
    const port = (await input.beforeSlotCount?.(slots)) ?? input.port;
    // Re-fetched per slot count because beforeSlotCount restarts the server
    // (same model, so the same blocks -- but this never assumes that).
    const fillerBlocks = input.fillerBlocks ?? (await fetchFillerBlocks(port));
    const batchSamples: StreamSample[] = [];
    for (let repeat = 0; repeat < Math.max(1, input.repeats); repeat++) {
      const plan = planConcurrentBatch({ slots, promptTokens: input.nPrompt, nGen: input.nGen });
      // Simultaneous, not sequential -- that is the whole measurement.
      const batch = await Promise.all(
        plan.map((step) =>
          completeWithRetries({
            completion,
            port,
            tokenCount: step.promptTokens,
            offset: input.promptOffset ?? 0,
            nonce: step.nonce + repeat * 1000,
            blocks: fillerBlocks,
            nPredict: step.nPredict,
            cachePrompt: false,
            slot: step.slot,
            log: input.log,
          })
        )
      );
      batchSamples.push(...batch.map((b) => b.sample));
    }
    const summary = summarizeStreams(batchSamples);
    const shared = {
      n_depth: 0,
      ...configOfItem(input.item),
      method_version: KNEE_METHOD_VERSION,
      concurrency: slots,
      ttft_ms_p50: summary.ttftP50Ms,
      ttft_ms_p95: summary.ttftP95Ms,
      ttft_n: summary.ttftN,
      e2e_ms_mean: summary.e2eMeanMs,
    };
    rows.push({
      ...shared,
      test_type: "tg",
      n_prompt: input.nPrompt,
      n_gen: input.nGen,
      // Aggregate throughput across every slot: past the knee this keeps
      // rising while per-user latency collapses, and the chart shows both.
      avg_tps: summary.aggregateTps ?? 0,
      stddev_tps: 0,
      sample_count: batchSamples.length,
      suspect_count: 0,
    } as IngestResultInput);
  }
  return rows;
}

// Shared BenchResult shaping so both runtime paths report through
// app/worker/src/jobs/sweepItem.ts's existing finalization unchanged.
export function toBenchResult(input: {
  results: IngestResultInput[];
  stderr: string;
  code: number | null;
  signal: NodeJS.Signals | null;
  timedOut?: boolean;
  warning?: string;
}): BenchResult {
  const stderr = collapseTensorLoadSpam(input.stderr);
  return {
    stdout: "",
    stderr,
    code: input.code,
    signal: input.signal,
    timedOut: input.timedOut ?? false,
    results: input.results,
    warning: input.warning,
    // No MTP draft on this path at all: speculation is a different engine
    // pair, so there is never a second model's offload line to
    // disambiguate.
    offload: parseOffloadLayers(input.stderr, false),
    modelBufferSizes: parseModelBufferSizes(input.stderr) ?? undefined,
  };
}

export const RUNTIME_DEFAULT_TIMEOUT_MS = DEFAULT_TIMEOUT_MS;
