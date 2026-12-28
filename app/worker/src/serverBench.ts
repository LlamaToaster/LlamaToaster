// Drives llama-server over HTTP to benchmark MTP (multi-token-prediction)
// speculative decoding -- llama-bench itself has no --spec-type/--model-draft
// support at all (confirmed against its actual upstream source), so an
// "mtp: on" sweep item can't go through app/worker/src/bench.ts's normal path.
// Returns the same BenchResult shape runBench does so the caller
// (app/worker/src/jobs/sweepItem.ts) can reuse its existing OOM classification and
// results-reporting logic unchanged regardless of which path ran.
//
// This file runs the test; its parts live in ./serverBench/.

import { type ChildProcess, spawn } from "node:child_process";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { type IngestResultInput, MTP_METHOD_VERSION } from "../../../shared/types.js";
import {
  appendBoundedOutput,
  type BenchResult,
  collapseTensorLoadSpam,
  MAX_CAPTURED_PROCESS_OUTPUT_CHARS,
  type ModelBufferSizes,
  type ModelBufferSizesByModel,
  type OffloadInfo,
  type OffloadResult,
  parseModelBufferSizes,
  parseOffloadLayers,
} from "./bench.js";
import { estimateResidentGpuLayersFromBufferSizes } from "../../../shared/vramEstimate.js";
import { fetchFillerBlocks } from "./fillerPrompt.js";
import { MAX_PLAUSIBLE_PP_TOKENS_PER_SECOND, MAX_PLAUSIBLE_TG_TOKENS_PER_SECOND } from "./loadDriver.js";
import { buildArgs, type ServerBenchRunInput } from "./serverBench/args.js";
import { buildOffsetCandidates, getWorkingOffset, offsetStoreKey, saveWorkingOffset } from "./serverBench/offsets.js";
import { READY_TIMEOUT_MS, STOP_GRACE_MS, stopServer, waitForReady } from "./serverBench/process.js";
import {
  type CompletionOutcome,
  computeWallClockTgFallback,
  evaluateRate,
  runCompletion,
} from "./serverBench/request.js";
import { checkSpecDecodeMetrics } from "./serverBench/specDecode.js";
import { buildPhaseSummary } from "./serverBench/summary.js";

export type { ServerBenchRunInput } from "./serverBench/args.js";

const DEFAULT_TIMEOUT_MS = 30 * 60 * 1000;

// The synthetic filler prompt itself lives in fillerPrompt.ts -- including
// the long-form explanation of the invalid-UTF-8 parser failure below, and
// why the prompt is built from server-tokenized real text rather than a raw
// range of token ids (the old scheme's ids landed in the vocabulary's raw
// single-byte region and provoked exactly this failure).

// A single /completion call, retried this many times total before the repeat
// is allowed to fail the whole item -- see isRetryableServerParseFailure.
const MAX_COMPLETION_ATTEMPTS = 3;
// Matches llama-server's PEG chat-output-parser failure ("The model produced
// output that does not match the expected Content-only format" and sibling
// messages like "...peg-gemma4 format"): a confirmed, still-open upstream bug
// (ggml-org/llama.cpp#25072), root-caused by reading llama.cpp's actual
// common/peg-parser.cpp: the "any codepoint" primitive underlying rest()/
// content() (what even the trivial always-succeed Content-only grammar is
// built from -- p.content(p.rest()) + p.end()) returns a hard, unconditional
// FAIL the instant it hits one byte sequence classified INVALID UTF-8 --
// unlike the INCOMPLETE case, this path does not check the parser's lenient
// flag at all. So there is no request field or server flag that makes this
// tolerant: ONE invalid byte anywhere in a generation fails the entire
// response, even under the simplest possible chat format. The dominant source
// of such a byte was our own filler prompt (raw single-byte token ids -- now
// fixed at the source, see fillerPrompt.ts); what remains is MTP/speculative
// decoding occasionally emitting one (observed live: a short run of
// invalid-UTF-8 characters, followed by otherwise-clean, coherent generated
// text -- consistent with the accept/reject boundary landing mid-way through
// what should have been an atomic multi-byte token sequence). Bounded retry
// is therefore a black-box mitigation, not a fix -- and per
// isRetryableServerParseFailure's caller below, only useful at all because
// each retry perturbs the prompt (a byte-for-byte identical retry request
// under the temperature:0 greedy decoding below is provably pointless --
// confirmed live: 3 consecutive identical attempts against the same prompt
// produced the exact same failure every time, since nothing left in the
// pipeline is random). Deliberately narrow (matches this exact message
// shape) so a genuinely different server error still fails fast.
const RETRYABLE_SERVER_PARSE_FAILURE = /does not match the expected .*format/i;

function isRetryableServerParseFailure(err: unknown): boolean {
  return err instanceof Error && RETRYABLE_SERVER_PARSE_FAILURE.test(err.message);
}

function formatOffloadForLog(
  offload: OffloadResult,
  modelBufferSizes: ModelBufferSizesByModel | null | undefined
): string {
  if (!offload.main) return "unknown (no offload line seen)";
  // Exact per-layer count when the build printed its assignment lines, byte-
  // ratio estimate otherwise -- mirrors benchOutput.ts's computeResidentLayers.
  const residentSuffix = (
    info: OffloadInfo | null | undefined,
    buffers: ModelBufferSizes | null | undefined
  ): string => {
    if (!info || info.gpu_layers_loaded <= 0 || !buffers) return "";
    const resident =
      buffers.gpu_layers_exact != null
        ? { layers: Math.min(buffers.gpu_layers_exact, info.gpu_layers_loaded), exact: true }
        : {
            layers: estimateResidentGpuLayersFromBufferSizes(
              info.gpu_layers_loaded,
              info.total_model_layers,
              buffers.gpuMib,
              buffers.cpuMib
            ),
            exact: false,
          };
    if (resident.layers == null || resident.layers === info.gpu_layers_loaded) return "";
    return resident.exact
      ? `[${resident.layers}/${info.total_model_layers} layers on GPU]`
      : `[~${resident.layers}/${info.total_model_layers} resident]`;
  };
  const main = `main=${offload.main.gpu_layers_loaded}/${offload.main.total_model_layers}${residentSuffix(offload.main, modelBufferSizes?.main ?? null)}`;
  const draft = offload.draft
    ? ` draft=${offload.draft.gpu_layers_loaded}/${offload.draft.total_model_layers}${residentSuffix(offload.draft, modelBufferSizes?.draft ?? null)}`
    : "";
  return `${main}${draft}`;
}

// Per-(model, draft-model) "working" prompt offset, persisted across items,
// runs, and worker restarts -- observed live that offset 0 deterministically
// hits the upstream parser bug for some models under greedy sampling, so
// every repeat/item/run was re-paying the full retry ladder from scratch
// even though the *same* later offset (e.g. 274) had already been proven to
// work moments earlier. Once any offset succeeds for a given model, it's
// tried first from then on; the 0/137/274/... ladder is only used as a
// fallback if that remembered offset itself stops working (e.g. a different
// prompt length or a different model reusing this worker). The path is worked
// out here, not in ./serverBench/offsets.ts: it is relative to this file.
const DEFAULT_OFFSET_STORE_PATH = join(dirname(fileURLToPath(import.meta.url)), "..", "mtp-offsets.json");

export async function runServerBench(input: ServerBenchRunInput): Promise<BenchResult> {
  const item = input.item;
  const timeoutMs = input.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  const args = await buildArgs(input);
  const log = input.log;
  const label = `mtp item ${item.idx}`;

  log?.info(
    `spawning llama-server for MTP bench: ${input.llamaServerPath} (port=${input.port}` +
      (input.mtpModelPath ? `, draft=${input.mtpModelPath}` : "") +
      ")"
  );
  log?.debug(`llama-server args: ${args.join(" ")}`);

  let stdout = "";
  let stderr = "";
  let timedOut = false;
  const proc: ChildProcess = spawn(input.llamaServerPath, args, { windowsHide: true });
  input.onSpawn?.(proc);
  proc.stdout?.on("data", (d) => {
    stdout = appendBoundedOutput(stdout, d.toString(), MAX_CAPTURED_PROCESS_OUTPUT_CHARS);
  });
  proc.stderr?.on("data", (d) => {
    stderr = appendBoundedOutput(stderr, d.toString(), MAX_CAPTURED_PROCESS_OUTPUT_CHARS);
  });
  proc.on("error", (err) => {
    log?.warn(`llama-server spawn error: ${err.message}`);
    stderr += `\nspawn error: ${err.message}`;
  });

  const closed = new Promise<{ code: number | null; signal: NodeJS.Signals | null }>((resolvePromise) => {
    proc.on("close", (code, signal) => resolvePromise({ code, signal }));
  });

  // Idle watchdog, not a total-runtime cap -- same reasoning and rearm
  // pattern as bench.ts's runBench (see that module's own comment):
  // killing this process after timeoutMs regardless of how many repeats
  // (input.repeats) were left, or how long each legitimately takes, has the
  // exact same failure mode confirmed live on the llama-bench-CLI path (a
  // healthy multi-repeat item dying on its own last repeat just for being
  // slow). Initially armed here to cover model load + the /health wait
  // before the first repeat; rearmed once per repeat after that (see the
  // `for (rep...)` loop below) instead of left running from spawn to exit.
  // Definite-assignment: armTimer() below assigns it synchronously before
  // any of this function's other code (including the try block, well past
  // an await) can run.
  let timer!: NodeJS.Timeout;
  const armTimer = () => {
    timer = setTimeout(() => {
      timedOut = true;
      log?.warn(`llama-server (pid ${proc.pid}) had no progress for ${timeoutMs}ms, sending SIGKILL`);
      stderr += `\nno progress for ${timeoutMs}ms, killing process`;
      proc.kill("SIGKILL");
    }, timeoutMs);
  };
  armTimer();

  try {
    input.onProgress?.("loading", "starting llama-server");
    await waitForReady(input.port, Date.now() + READY_TIMEOUT_MS, closed);

    // Both the base model and (when present) its --model-draft companion
    // have finished loading by the time /health reports ready -- so this is
    // the earliest point their "load_tensors: offloaded X/Y layers to GPU"
    // lines (see parseOffloadLayers) can possibly have been printed, same
    // timing bench.ts's llama-bench path gets its own offload detail at.
    // Parsed once here rather than re-parsed from the (larger, still-growing)
    // final stderr at the end -- offload lines only ever appear during model
    // load, so nothing later in this run could add or change a match.
    const offload = parseOffloadLayers(stderr, Boolean(input.mtpModelPath));
    // Same early-stderr-snapshot timing as offload above -- see
    // bench.ts's parseModelBufferSizes doc comment for why this is the
    // preferred ground truth for the VRAM-discrepancy check.
    const modelBufferSizes = parseModelBufferSizes(stderr) ?? undefined;
    // "(claimed)" -- same honesty rule as the llama-bench path's live line
    // (app/worker/src/jobs/sweepItem.ts's matchOffloadLine handler): llama.cpp's own
    // "offloaded X/Y" reflects buffer assignment only, never actual VRAM
    // residency. The post-allocation buffer report (modelBufferSizes) is
    // already in hand here, so each model's actual-resident estimate is
    // shown right next to the claim; the item's TEST SUMMARY annotates it
    // further once the sampler's telemetry is in.
    log?.info(`${label}: offload: ${formatOffloadForLog(offload, modelBufferSizes)} (claimed)`);

    // Fetched here (not earlier) because it needs a server that has finished
    // loading the model -- /tokenize answers in that model's own vocabulary.
    // Throws rather than degrading: see fetchFillerBlocks.
    const fillerBlocks = await fetchFillerBlocks(input.port);

    const offsetStorePath = input.offsetStorePath ?? DEFAULT_OFFSET_STORE_PATH;
    const offsetKey = offsetStoreKey(input.modelPath, input.mtpModelPath);
    // Updated in place whenever a non-preferred offset succeeds, so later
    // repeats in *this same* item also start from it, not just future items/
    // runs (see saveWorkingOffset's persistence for those).
    let preferredOffset = getWorkingOffset(offsetStorePath, offsetKey);

    // One discarded request of the item's own shape before the timed repeats
    // (MTP_METHOD_VERSION). A freshly started llama-server pays one-time costs
    // on its first request -- shader compilation, buffer allocation, first
    // touch of the weights -- which landed in repeat 1 and nowhere else:
    // observed live 2026-11-08 on an RX 6600 XT, pp 111 then ~707 tok/s
    // (Qwen3.5-4B, built-in MTP) and 279 then ~968 (Gemma 4 E4B + draft),
    // inflating stddev ~200x and failing the stability gate on an otherwise
    // flat measurement. llama-bench warms up the same way on its own path.
    // A failure here is not fatal: the timed repeats have their own retry
    // ladder, and an unwarmed repeat 1 is what every earlier vintage measured.
    clearTimeout(timer);
    armTimer();
    input.onProgress?.("processing", "warm-up");
    try {
      await runCompletion(input.port, item.n_prompt, item.n_gen, timeoutMs, preferredOffset, fillerBlocks);
    } catch (err) {
      log?.warn(
        `${label}: warm-up request failed (${err instanceof Error ? err.message : String(err)}) -- continuing with the timed repeats`
      );
    }

    const ppSamples: number[] = [];
    const tgSamples: number[] = [];
    // Readings that came back computable but outside plausible bounds --
    // kept separately (not just dropped) so buildPhaseSummary can still
    // report an actual number, and so the raw values themselves are visible
    // for diagnosing whether this is the known llama-server MTP timer bug.
    const ppSuspectSamples: number[] = [];
    const tgSuspectSamples: number[] = [];
    // Every computable reading (clean + suspect) in original repeat order --
    // unlike ppSamples/ppSuspectSamples above (partitioned by plausibility,
    // order within a partition only), this is what actually answers "what
    // did each individual run measure," so it's kept and exported alongside
    // the avg_tps summary instead of only existing transiently in this loop.
    // A repeat that produced no computable reading at all has no entry here
    // (nothing to record), so this can be shorter than input.repeats.
    const ppRepeatSamples: number[] = [];
    const tgRepeatSamples: number[] = [];
    // Carried across repeats so a phase's live reading stays populated (one
    // repeat lag) instead of going blank the moment the *other* phase's tick
    // fires -- same "last known value" idea as bench.ts's own gap-based
    // liveTps, just seeded from this module's actual per-repeat /completion
    // timings instead of a stderr marker gap.
    let lastPpLive: number | undefined;
    let lastTgLive: number | undefined;
    // Which phase gets the tick fired *before* this repeat's /completion
    // call -- the one that's actually observable, since it's shown for the
    // whole request's wall-clock duration (tens of seconds), unlike the
    // "after" tick below (fired once the result is known, immediately
    // clobbered by the *next* repeat's "before" tick with no real gap in
    // between -- effectively a single network-RTT-wide window a client
    // polling every few seconds will almost never land on). A single
    // /completion call measures pp and tg together, so there's no genuine
    // sub-request signal to report live either way; earlier this always
    // gave the long observable slot to "processing" (whenever n_prompt>0),
    // which is why live PP tok/s reliably showed in the UI but live TG
    // tok/s never did -- confirmed live (production log showed real pp/tg
    // numbers being computed and sent every repeat, but the UI only ever
    // rendered PP). Alternating it every repeat instead means each phase
    // gets a full repeat's worth of observable time in turn, which also
    // reproduces the "1 processing, then 1 generation" per-run cadence
    // this item's phase-labeling fix originally asked for.
    let waitPhase: "processing" | "generating" = item.n_prompt > 0 ? "processing" : "generating";
    const bothPhasesPresent = item.n_prompt > 0 && item.n_gen > 0;
    for (let rep = 1; rep <= input.repeats; rep++) {
      // Reached the top of another repeat -- real progress, so the idle
      // watchdog above gets a fresh timeoutMs to let this one finish.
      clearTimeout(timer);
      armTimer();
      input.onProgress?.(
        waitPhase,
        `run ${rep}/${input.repeats}`,
        waitPhase === "processing" ? lastPpLive : lastTgLive
      );
      let outcome: CompletionOutcome | undefined;
      const candidates = buildOffsetCandidates(preferredOffset, MAX_COMPLETION_ATTEMPTS);
      for (let attempt = 1; ; attempt++) {
        const promptOffset = candidates[attempt - 1];
        try {
          outcome = await runCompletion(input.port, item.n_prompt, item.n_gen, timeoutMs, promptOffset, fillerBlocks);
          if (promptOffset !== preferredOffset) {
            preferredOffset = promptOffset;
            saveWorkingOffset(offsetStorePath, offsetKey, preferredOffset, log);
          }
          break;
        } catch (err) {
          if (attempt >= candidates.length || !isRetryableServerParseFailure(err)) throw err;
          const message = err instanceof Error ? err.message : String(err);
          log?.warn(
            `run ${rep}/${input.repeats} attempt ${attempt} (offset ${promptOffset}) hit the known llama-server ` +
              `MTP output-parsing bug (upstream ggml-org/llama.cpp#25072), retrying with offset ` +
              `${candidates[attempt]}: ${message}`
          );
        }
      }
      const { timings, tokensPredicted, wallClockMs } = outcome;
      // Logged unconditionally (not just when something looks wrong) so a
      // run's logs always have enough raw material to judge whether MTP is
      // actually accelerating decode -- not just whether the reported number
      // happens to look plausible.
      log?.debug(
        `${label}: run ${rep}/${input.repeats} raw timings: ` +
          `prompt(n=${timings.prompt_n ?? "?"} ms=${timings.prompt_ms ?? "?"} per_second=${timings.prompt_per_second ?? "?"}) ` +
          `predicted(n=${timings.predicted_n ?? "?"} ms=${timings.predicted_ms ?? "?"} per_second=${timings.predicted_per_second ?? "?"}) ` +
          `wall_clock_ms=${wallClockMs.toFixed(1)} tokens_predicted=${tokensPredicted ?? "?"}`
      );
      let ppSuspectThisRep = false;
      if (item.n_prompt > 0) {
        const pp = evaluateRate(
          timings.prompt_n,
          timings.prompt_ms,
          timings.prompt_per_second,
          MAX_PLAUSIBLE_PP_TOKENS_PER_SECOND
        );
        if (pp == null) {
          // Not computable at all -- prompt_ms itself can't be trusted for
          // the wall-clock fallback's subtraction below either (see
          // ppSuspectThisRep's use in computeWallClockTgFallback), same as
          // the explicitly-flagged-suspect case just below.
          ppSuspectThisRep = true;
          log?.warn(
            `${label}: run ${rep}/${input.repeats} produced no computable pp reading at all (raw: n=${timings.prompt_n ?? "?"} ` +
              `ms=${timings.prompt_ms ?? "?"} per_second=${timings.prompt_per_second ?? "?"})`
          );
        } else if (pp.suspect) {
          ppSuspectThisRep = true;
          ppSuspectSamples.push(pp.value);
          ppRepeatSamples.push(pp.value);
          log?.warn(
            `${label}: run ${rep}/${input.repeats} pp reading flagged implausible (${pp.value.toFixed(2)} tok/s, ` +
              `ceiling ${MAX_PLAUSIBLE_PP_TOKENS_PER_SECOND}) -- kept for visibility, excluded from the clean average ` +
              `(raw: n=${timings.prompt_n ?? "?"} ms=${timings.prompt_ms ?? "?"} per_second=${timings.prompt_per_second ?? "?"})`
          );
        } else {
          ppSamples.push(pp.value);
          ppRepeatSamples.push(pp.value);
          lastPpLive = pp.value;
        }
      }
      if (item.n_gen > 0) {
        const tg = evaluateRate(
          timings.predicted_n,
          timings.predicted_ms,
          timings.predicted_per_second,
          MAX_PLAUSIBLE_TG_TOKENS_PER_SECOND
        );
        // Server-side reading missing or caught by the known timer bug --
        // try the wall-clock cross-check before falling back to reporting
        // the suspect/absent value as-is. Only ever *replaces* a bad
        // reading with a better one; never overrides an already-clean tg.
        const fallback =
          tg == null || tg.suspect
            ? computeWallClockTgFallback(timings, tokensPredicted, wallClockMs, ppSuspectThisRep)
            : undefined;
        const effective = fallback && !fallback.suspect ? fallback : tg;
        if (fallback && !fallback.suspect) {
          log?.info(
            `${label}: run ${rep}/${input.repeats} tg reading recovered via wall-clock fallback (${fallback.value.toFixed(2)} tok/s -- ` +
              `tokens_predicted=${tokensPredicted}, wall_clock_ms=${wallClockMs.toFixed(1)}` +
              `${ppSuspectThisRep ? "" : `, minus trusted prompt_ms=${(timings.prompt_ms ?? 0).toFixed(1)}`}) ` +
              `-- server's own reading was: n=${timings.predicted_n ?? "?"} ms=${timings.predicted_ms ?? "?"} per_second=${timings.predicted_per_second ?? "?"}`
          );
        }
        if (effective == null) {
          log?.warn(
            `${label}: run ${rep}/${input.repeats} produced no computable tg reading at all (raw: n=${timings.predicted_n ?? "?"} ` +
              `ms=${timings.predicted_ms ?? "?"} per_second=${timings.predicted_per_second ?? "?"})`
          );
        } else if (effective.suspect) {
          tgSuspectSamples.push(effective.value);
          tgRepeatSamples.push(effective.value);
          log?.warn(
            `${label}: run ${rep}/${input.repeats} tg reading flagged implausible (${effective.value.toFixed(2)} tok/s, ` +
              `ceiling ${MAX_PLAUSIBLE_TG_TOKENS_PER_SECOND}) -- kept for visibility, excluded from the clean average, ` +
              `likely the known llama-server MTP timing bug (raw: n=${timings.predicted_n ?? "?"} ` +
              `ms=${timings.predicted_ms ?? "?"} per_second=${timings.predicted_per_second ?? "?"})`
          );
        } else {
          tgSamples.push(effective.value);
          tgRepeatSamples.push(effective.value);
          lastTgLive = effective.value;
        }
      }
      // Fires right after this repeat's own result is known, so the phase
      // shown/live_tps reported reflect what actually just happened (the
      // generation half, for a combined item) instead of only ever updating
      // at the top of the next repeat. Almost always clobbered within
      // milliseconds by the *next* repeat's "before" tick above -- the one
      // case it actually persists is the very last repeat, where it's the
      // last live reading shown until the item's terminal result arrives.
      const endPhase: "processing" | "generating" = item.n_gen > 0 ? "generating" : "processing";
      input.onProgress?.(endPhase, `run ${rep}/${input.repeats}`, endPhase === "generating" ? lastTgLive : lastPpLive);
      if (bothPhasesPresent) waitPhase = waitPhase === "processing" ? "generating" : "processing";
    }
    if (item.n_prompt > 0 && ppSamples.length === 0 && ppSuspectSamples.length === 0) {
      log?.warn(
        `${label}: every pp repeat across ${input.repeats} repeat(s) produced no computable reading at all -- pp speed unknown for this item`
      );
    }
    if (item.n_gen > 0 && tgSamples.length === 0 && tgSuspectSamples.length === 0) {
      log?.warn(
        `${label}: every tg repeat across ${input.repeats} repeat(s) produced no computable reading at all -- tg speed unknown for this item`
      );
    }

    // Queried before stopServer below tears the process down -- /metrics is
    // only reachable while llama-server is still up.
    const specDecode = await checkSpecDecodeMetrics(input.port, label, input.repeats, log);
    await input.beforeStop?.();

    const commonFields = {
      // Measured through llama-server, so it carries the server vintage rather
      // than the shared one -- the mixed-register filler prompt changed what
      // this path measures, and llama-bench rows must not be invalidated with it.
      method_version: MTP_METHOD_VERSION,
      n_prompt: item.n_prompt,
      n_gen: item.n_gen,
      n_threads: item.threads,
      n_gpu_layers: item.n_gpu_layers,
      batch_size: item.batch_size,
      ubatch_size: item.ubatch_size,
      cache_type_k: item.cache_type_k,
      cache_type_v: item.cache_type_v,
      flash_attn: item.flash_attn,
      mtp: item.mtp,
      n_gpu_layers_draft: item.n_gpu_layers_draft,
      n_cpu_moe: item.n_cpu_moe,
      ram_peak_mib: 0,
      vram_peak_mib: 0,
      ram_avg_mib: 0,
      vram_avg_mib: null,
      ram_free_before_mib: null,
      vram_free_before_mib: null,
      // Memory/offload fields are filled in by the caller
      // (app/worker/src/jobs/sweepItemResult.ts's finalizeSweepItemResult), same as the ram/
      // vram placeholders above -- see app/worker/src/bench.ts's parseLlamaBench
      // for the identical pattern on the non-MTP path.
      system_memory_total_mb: null,
      gpu_memory_total_mb: null,
      gpu_memory_total_accuracy: "unavailable" as const,
      gpu_memory_total_source: null,
      gpu_memory_free_start_accuracy: "unavailable" as const,
      gpu_memory_free_start_source: null,
      gpu_memory_model_avg_accuracy: "unavailable" as const,
      gpu_memory_model_avg_source: null,
      gpu_memory_model_peak_accuracy: "unavailable" as const,
      gpu_memory_model_peak_source: null,
      gpu_layers_loaded: null,
      total_model_layers: null,
    };
    const results: IngestResultInput[] = [];
    const warnings: string[] = [];
    const ppSummary = buildPhaseSummary("pp", ppSamples, ppSuspectSamples, MAX_PLAUSIBLE_PP_TOKENS_PER_SECOND);
    if (ppSummary) {
      results.push({
        ...commonFields,
        test_type: "pp",
        avg_tps: ppSummary.avg,
        stddev_tps: ppSummary.stddev,
        sample_count: ppSummary.sampleCount,
        suspect_count: ppSummary.suspectCount,
        suspect_samples: ppSummary.suspectValues.length > 0 ? ppSummary.suspectValues : undefined,
        repeat_samples: ppRepeatSamples.length > 0 ? ppRepeatSamples : undefined,
        clean_samples: ppSamples,
        repeats_requested: input.repeats,
      });
      if (ppSummary.warning) warnings.push(ppSummary.warning);
    }
    const tgSummary = buildPhaseSummary("tg", tgSamples, tgSuspectSamples, MAX_PLAUSIBLE_TG_TOKENS_PER_SECOND);
    if (tgSummary) {
      results.push({
        ...commonFields,
        test_type: "tg",
        avg_tps: tgSummary.avg,
        stddev_tps: tgSummary.stddev,
        sample_count: tgSummary.sampleCount,
        suspect_count: tgSummary.suspectCount,
        suspect_samples: tgSummary.suspectValues.length > 0 ? tgSummary.suspectValues : undefined,
        repeat_samples: tgRepeatSamples.length > 0 ? tgRepeatSamples : undefined,
        clean_samples: tgSamples,
        repeats_requested: input.repeats,
        // Attached to the tg row specifically -- spec decode only happens
        // during generation, and undefined (vs. 0) here means /metrics never
        // confirmed anything at all rather than confirming zero activity.
        spec_drafted: specDecode.metrics?.drafted,
        spec_accepted: specDecode.metrics?.accepted,
      });
      if (tgSummary.warning) warnings.push(tgSummary.warning);
    }
    if (item.n_prompt > 0 && !ppSummary) {
      warnings.push(`pp: no computable reading in any of ${input.repeats} repeat(s) -- pp speed unknown for this item`);
    }
    if (item.n_gen > 0 && !tgSummary) {
      warnings.push(`tg: no computable reading in any of ${input.repeats} repeat(s) -- tg speed unknown for this item`);
    }
    // Surfaced regardless of whether a tg row exists at all (e.g. a
    // pp-only item still ran with --spec-type draft-mtp) so a silently
    // no-op'd draft model is visible on the item itself (TestDetail.tsx
    // renders bench.warning in red via item.error), not just in this
    // worker's own console/log file.
    if (specDecode.warning) warnings.push(specDecode.warning);
    const warning = warnings.length > 0 ? warnings.join(" | ") : undefined;

    // Cleared *before* the graceful-shutdown wait below, not after -- results
    // are already collected at this point, so the timeout guard has nothing
    // left to protect. Clearing it late left a window where, if the whole
    // operation happened to land right at the timeoutMs boundary, the timer
    // could still fire during this wait and mark an otherwise-successful run
    // timedOut: true after the fact.
    clearTimeout(timer);
    const exitResult = await stopServer(proc, closed);
    // See bench.ts's collapseTensorLoadSpam -- --verbosity 5 (buildArgs
    // above) prints the same one-line-per-tensor load/repack spam
    // llama-bench's -v does, and this stderr becomes a failed item's
    // stored `error` verbatim just the same.
    stderr = collapseTensorLoadSpam(stderr);
    return {
      stdout,
      stderr,
      code: results.length > 0 ? 0 : (exitResult.code ?? 1),
      signal: exitResult.signal,
      timedOut,
      results,
      warning,
      offload,
      modelBufferSizes,
    };
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    log?.warn(`llama-server MTP bench failed: ${message}`);
    stderr += `\n${message}`;
    // Same reasoning as above: clear before the wait, not after, so the
    // timer can't fire a second time (redundant, but would otherwise
    // overwrite an already-correct failure reason) during cleanup.
    clearTimeout(timer);
    // Checked *before* our own kill below -- distinguishes "the process
    // already died on its own" (a real signal worth trusting, e.g. genuine
    // OOM) from "it was still alive and we're just tearing it down as
    // routine cleanup after an ordinary application-level failure" (an
    // unhealthy-but-still-responding llama-server returning a 500, a
    // malformed /completion response, a readiness-poll timeout, ...).
    // Unlike bench.ts's llama-bench path -- which never manually kills its
    // process except via the shared timeout above -- this module kills the
    // server on *every* caught error as normal cleanup, so blindly
    // reporting SIGKILL here would make app/worker/src/jobs/sweepItem.ts's
    // classifyFailure (signal === SIGKILL => "failed_oom") misfire on every
    // single MTP failure regardless of actual cause. Confirmed live: a
    // llama-server 500 ("model produced output that does not match the
    // expected Content-only format" -- nothing to do with memory) was
    // reported as failed_oom before this fix.
    const diedOnItsOwn = proc.exitCode !== null || proc.signalCode !== null;
    proc.kill("SIGKILL");
    const exitResult = await Promise.race([
      closed,
      new Promise<{ code: null; signal: null }>((r) =>
        setTimeout(() => r({ code: null, signal: null }), STOP_GRACE_MS)
      ),
    ]);
    stderr = collapseTensorLoadSpam(stderr);
    return {
      stdout,
      stderr,
      code: exitResult.code,
      signal: diedOnItsOwn ? exitResult.signal : null,
      timedOut,
      results: [],
    };
  }
}
