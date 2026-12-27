// Runs one llama-bench item: its arguments, the process and its watchdog. Reading what the process printed lives in
// ./bench/; import those functions from here.

import { type ChildProcess, spawn } from "node:child_process";
import type { IngestResultInput } from "../../../shared/types.js";
import type { SweepItem } from "../../../shared/sweep.js";
import { modelLoadArgs } from "./binary-probe.js";
import {
  type ModelBufferSizesByModel,
  type OffloadResult,
  parseModelBufferSizes,
  parseOffloadLayers,
} from "./bench/loadReport.js";
import { collapseTensorLoadSpam } from "./bench/output.js";
import { parseLlamaBench } from "./bench/results.js";

export {
  classifyFailure,
  OOM_STDERR_PATTERN,
  stripSurvivedPinnedRefusals,
  type FailureClassificationInput,
} from "./bench/failure.js";
export {
  isPinnedRefusalLine,
  matchOffloadLine,
  parseGpuBufferReport,
  parseModelBufferSizes,
  parseOffloadLayers,
  type ModelBufferSizes,
  type ModelBufferSizesByModel,
  type OffloadInfo,
  type OffloadResult,
} from "./bench/loadReport.js";
export {
  appendBoundedOutput,
  collapseTensorLoadSpam,
  extractCudaDiagnosticLines,
  MAX_CAPTURED_PROCESS_OUTPUT_CHARS,
  MAX_CUDA_DIAGNOSTIC_LINES,
} from "./bench/output.js";
export { parseLlamaBench, type ParsedLlamaBench } from "./bench/results.js";

export interface BenchLogger {
  debug: (...parts: unknown[]) => void;
  info: (...parts: unknown[]) => void;
  warn: (...parts: unknown[]) => void;
}

// Injectable in tests (see runtimeBench.ts's identically-shaped SpawnFn,
// used the same way there) so the idle-watchdog timing below can be
// exercised against a trivial, script-based child process instead of
// needing a real llama-bench binary on disk. Declared locally rather than
// imported from runtimeBench.ts to avoid a circular import (that module
// already imports from this one).
export type SpawnFn = (path: string, args: string[]) => ChildProcess;

function defaultSpawn(path: string, args: string[]): ChildProcess {
  return spawn(path, args, { windowsHide: true });
}

export interface BenchRunInput {
  modelPath: string;
  // One sweep combination -- see shared/sweep.ts's expandSweep. A whole
  // sweep is now one runBench call per item rather than one CSV-args call
  // for the entire sweep, so a crash on one combo can't take the rest down
  // with it (see app/worker/src/jobs/sweep.ts's per-item loop).
  item: SweepItem;
  repeats: number;
  llamaBenchPath: string;
  backend: string;
  // Index into the worker's detected GPU list (see shared/types.ts's
  // TestConfig.main_gpu) -- restricts this run to one GPU on a multi-GPU
  // worker. Applied as `-sm none -mg <index>` in buildArgs below: split-mode
  // "none" is required alongside --main-gpu, since llama.cpp's default split
  // mode ("layer") still spreads the model across every visible GPU
  // regardless of --main-gpu, which only picks the KV-cache/small-tensor
  // device in that mode. Undefined means "don't pass either flag," same as
  // every run before this field existed.
  mainGpu?: number;
  timeoutMs?: number;
  spawnFn?: SpawnFn;
  onSpawn?: (proc: ChildProcess) => void;
  // Fired per stderr line as it streams in -- lets the caller drive live
  // phase/detail reporting without this module knowing anything about
  // phases itself.
  onStderrLine?: (line: string) => void;
  log?: BenchLogger;
  /** Appended verbatim: -ot, -C, --cpu-strict (optimization flow). */
  extraArgs?: string[];
}

// Idle-activity budget, not a total-runtime cap -- see runBench's timer
// below for why. Same 30-minute number as before this distinction existed,
// just reinterpreted: previously the whole spawn-to-exit lifetime had to fit
// inside it (so a sweep item with enough repeats, or slow enough ones, was
// always eventually killed regardless of whether it was still making
// progress -- confirmed live: a batch of otherwise-healthy 10-repeat items
// died on their final repeat, every time, right at this many ms after
// spawn). Now it's the longest gap allowed between two progress markers.
const DEFAULT_TIMEOUT_MS = 30 * 60 * 1000;

// Common prefix of every progress line llama-bench's --progress flag prints
// (see buildArgs/supportsProgressFlag above and jobs/sweepItem.ts's PP_RUN_RE/
// TG_RUN_RE/WARMUP_RE/STARTING_RE, which parse the same lines for their own,
// more specific purposes): "benchmark 1/1: starting", "benchmark 1/1: warmup
// prompt run", "benchmark 1/1: prompt run 3/10", "benchmark 1/1: generation
// run 3/10". Matching just this shared prefix is enough to know the process
// is still alive and progressing -- the idle timer below doesn't need to
// know which specific phase/repeat it's on, only that llama-bench itself
// last said something recently.
const PROGRESS_LINE_RE = /^benchmark\s+\d+\/\d+:/i;

// Whether a given llama-bench build understands --progress (added upstream
// well after some older installed builds were released -- see
// app/worker/src/jobs/sweepItem.ts's marker-line parsing for what it unlocks). Probed
// once per path and cached for the worker process's lifetime: if a build
// doesn't support it, passing it anyway would fail argument parsing and
// break every run on that build, so this is checked rather than assumed.
const progressFlagSupport = new Map<string, boolean>();

export async function supportsProgressFlag(llamaBenchPath: string): Promise<boolean> {
  const cached = progressFlagSupport.get(llamaBenchPath);
  if (cached !== undefined) return cached;
  const supported = await new Promise<boolean>((resolvePromise) => {
    try {
      const proc = spawn(llamaBenchPath, ["-h"], { windowsHide: true });
      let out = "";
      proc.stdout?.on("data", (d) => (out += d.toString()));
      proc.stderr?.on("data", (d) => (out += d.toString()));
      proc.on("error", () => resolvePromise(false));
      proc.on("close", () => resolvePromise(out.includes("--progress")));
      // Guard against a build whose -h somehow hangs -- don't let a probe
      // stall the sweep.
      setTimeout(() => resolvePromise(false), 10_000).unref();
    } catch {
      resolvePromise(false);
    }
  });
  progressFlagSupport.set(llamaBenchPath, supported);
  return supported;
}

// Whether -v/--verbose is understood, probed the same way as --progress
// above and for the same reason: passing an unrecognized flag would fail
// argument parsing and break every run on that build. -v is what unlocks
// the "load_tensors: offloaded X/Y layers to GPU" line this app now reads
// for gpu_layers_loaded/total_model_layers (see
// parseOffloadLayers) -- confirmed live that llama-bench prints none of
// that detail at default verbosity at all.
const verboseFlagSupport = new Map<string, boolean>();

export async function supportsVerboseFlag(llamaBenchPath: string): Promise<boolean> {
  const cached = verboseFlagSupport.get(llamaBenchPath);
  if (cached !== undefined) return cached;
  const supported = await new Promise<boolean>((resolvePromise) => {
    try {
      const proc = spawn(llamaBenchPath, ["-h"], { windowsHide: true });
      let out = "";
      proc.stdout?.on("data", (d) => (out += d.toString()));
      proc.stderr?.on("data", (d) => (out += d.toString()));
      proc.on("error", () => resolvePromise(false));
      proc.on("close", () => resolvePromise(/-v,\s*--verbose/.test(out)));
      setTimeout(() => resolvePromise(false), 10_000).unref();
    } catch {
      resolvePromise(false);
    }
  });
  verboseFlagSupport.set(llamaBenchPath, supported);
  return supported;
}

export async function buildArgs(input: BenchRunInput): Promise<string[]> {
  const item = input.item;
  const args = [
    "-m",
    input.modelPath,
    "-p",
    String(item.n_prompt),
    "-n",
    String(item.n_gen),
    ...(item.n_depth > 0 ? ["-d", String(item.n_depth)] : []),
    "-t",
    String(item.threads),
    "-ngl",
    String(item.n_gpu_layers),
    "-b",
    String(item.batch_size),
    "-ub",
    String(item.ubatch_size),
    "-ctk",
    item.cache_type_k,
    "-ctv",
    item.cache_type_v,
    "-fa",
    item.flash_attn,
    "-r",
    String(input.repeats),
    "-o",
    "json",
  ];
  if (input.mainGpu != null) {
    args.push("-sm", "none", "-mg", String(input.mainGpu));
  }
  // Keeps this many of the model's MoE (Mixture-of-Experts) layers' expert
  // weights on CPU RAM instead of GPU VRAM -- see shared/sweep.ts's
  // SweepItem.n_cpu_moe. 0 omits the flag entirely, same as every run before
  // this axis existed.
  if (item.n_cpu_moe > 0) {
    args.push("--n-cpu-moe", String(item.n_cpu_moe));
  }
  if (await supportsProgressFlag(input.llamaBenchPath)) {
    args.push("--progress");
  }
  // Stderr-only (confirmed live against the real binary: doesn't affect the
  // -o json stdout this module parses) -- required for gpu_info/cpu_info's
  // sibling offload-layer detail, see supportsVerboseFlag above.
  if (await supportsVerboseFlag(input.llamaBenchPath)) {
    args.push("-v");
  }
  // Keeps the model locked in RAM for the run's duration so the OS can't
  // swap/compress it out from under a benchmark, and forces mmap off: a
  // page-cache-backed mapping lets a repeat's read latency depend on
  // whatever an earlier load already faulted in, which is exactly the kind
  // of run-to-run variance a tok/s reading can't afford. Context tests
  // (loadDriver.ts's buildServerArgs) deliberately leave mmap at its default
  // ON instead -- see that function's own comment. Probed rather than
  // assumed: `--load-mode mlock` on current builds, --mlock /
  // --mmap 0 on older ones (see binary-probe.ts's modelLoadArgsFromHelp).
  args.push(...(await modelLoadArgs(input.llamaBenchPath)));
  if (input.extraArgs?.length) args.push(...input.extraArgs);
  return args;
}

export interface BenchResult {
  stdout: string;
  stderr: string;
  code: number | null;
  signal: NodeJS.Signals | null;
  // True when this worker's own bench_timeout_ms fired and killed the
  // process -- distinct from an OS-level OOM kill, which also shows up as a
  // SIGKILL but with timedOut left false. See app/worker/src/jobs/sweepItem.ts's OOM
  // classification.
  timedOut: boolean;
  results: IngestResultInput[];
  // Only ever set by the llama-server/MTP path (serverBench.ts) -- a
  // human-readable summary of any readings that were computable but flagged
  // implausible (see MAX_PLAUSIBLE_*_TOKENS_PER_SECOND) or entirely missing
  // for a requested test_type, even though the item still completed. Left
  // undefined by the llama-bench-CLI path, which has no equivalent concept.
  warning?: string;
  // llama-bench's own JSON output's exact device-name strings (e.g. "AMD
  // Radeon RX 6600 XT", "AMD Ryzen 5 5600X 6-Core Processor") -- confirmed
  // live these are always present in that JSON, no flags needed. Used by
  // app/worker/src/jobs/sweepItem.ts's runSweepItem for the Tier-2 backend_device_name
  // upgrade (see shared/types.ts's Test.backend_device_name). Undefined on
  // the llama-server/MTP path, which has no JSON output at all, and
  // undefined here too if stdout failed to parse.
  gpu_info?: string;
  cpu_info?: string;
  // Read from llama.cpp's own runtime output (see ./bench/loadReport.ts's parseOffloadLayers)
  // -- undefined when the line was never seen at all (item failed before
  // model load finished, or a build too old to support the required
  // verbosity flag). Populated here (rather than left to the caller) so both
  // the llama-bench path (this file) and the llama-server/MTP path
  // (serverBench.ts) share one parser and one BenchResult shape.
  offload?: OffloadResult;
  // Read from llama.cpp's own runtime output (see parseModelBufferSizes
  // below) -- undefined for the exact same reasons offload above can be:
  // never populated on a build too old for the required verbosity flag, or
  // an item that failed before tensor loading finished. Ground truth for
  // app/worker/src/jobs/sweepItem.ts's VRAM-discrepancy check and its always-on
  // claimed-vs-actual offload figures, preferred over the
  // external-VRAM-sample-based estimate whenever present. Split per model
  // (main vs MTP draft companion) so each model's own residency is
  // attributable independently.
  modelBufferSizes?: ModelBufferSizesByModel;
}

export async function runBench(input: BenchRunInput): Promise<BenchResult> {
  const args = await buildArgs(input);
  const timeoutMs = input.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  const log = input.log;
  return new Promise((resolve) => {
    log?.info(
      `spawning llama-bench: ${input.llamaBenchPath} (backend=${input.backend}, idleTimeoutMs=${timeoutMs})`
    );
    log?.debug(`llama-bench args: ${args.join(" ")}`);
    const startedAt = Date.now();
    // Spawn the executable directly (no manual `cmd /c` wrapping): Node's own
    // child_process already knows how to invoke .bat/.cmd targets safely on
    // Windows, with proper argument escaping. Re-implementing that by hand
    // here previously meant cmd.exe re-parsed the full command line itself,
    // letting shell metacharacters in any sweep value break out of argv.
    const proc: ChildProcess = (input.spawnFn ?? defaultSpawn)(input.llamaBenchPath, args);
    input.onSpawn?.(proc);
    let stdout = "";
    let stderr = "";
    let stderrLineBuf = "";
    let timedOut = false;
    // Idle watchdog, not a total-runtime cap: rearmed on every progress
    // marker (see PROGRESS_LINE_RE) rather than left running from spawn to
    // exit, so a sweep item whose repeats legitimately take longer than this
    // budget to all sum to is never killed for merely being slow -- only for
    // going quiet. A build too old to support --progress (see
    // supportsProgressFlag) never prints a matching line at all, so no
    // marker ever rearms this for those builds -- the timer just runs out at
    // timeoutMs after spawn like it always did, the best available fallback
    // without progress markers to key off.
    let timer: NodeJS.Timeout;
    const armTimer = () => {
      timer = setTimeout(() => {
        timedOut = true;
        const elapsedMs = Date.now() - startedAt;
        log?.warn(
          `llama-bench (pid ${proc.pid}) had no progress for ${timeoutMs}ms (elapsed ${elapsedMs}ms total), sending SIGKILL`
        );
        stderr += `\nno progress for ${timeoutMs}ms, killing process`;
        proc.kill("SIGKILL");
      }, timeoutMs);
    };
    armTimer();
    proc.stdout?.on("data", (d) => (stdout += d.toString()));
    proc.stderr?.on("data", (d) => {
      const text: string = d.toString();
      stderr += text;
      // Always split into lines now (not just when a caller wants them) --
      // the idle-timer rearm below needs every line checked against
      // PROGRESS_LINE_RE regardless of whether onStderrLine is wired up.
      stderrLineBuf += text;
      let nl = stderrLineBuf.indexOf("\n");
      while (nl !== -1) {
        const line = stderrLineBuf.slice(0, nl);
        stderrLineBuf = stderrLineBuf.slice(nl + 1);
        if (line.trim()) {
          if (PROGRESS_LINE_RE.test(line)) {
            clearTimeout(timer);
            armTimer();
          }
          input.onStderrLine?.(line);
        }
        nl = stderrLineBuf.indexOf("\n");
      }
    });
    proc.on("error", (err) => {
      log?.warn(`llama-bench spawn error: ${err.message}`);
      stderr += `\nspawn error: ${err.message}`;
    });
    proc.on("close", (code, signal) => {
      clearTimeout(timer);
      const elapsedMs = Date.now() - startedAt;
      log?.info(
        `llama-bench (pid ${proc.pid}) exited with code ${code}${signal ? ` signal ${signal}` : ""} ` +
          `after ${elapsedMs}ms${timedOut ? " (killed on idle timeout)" : ""}, stdout=${stdout.length}B stderr=${stderr.length}B`
      );
      let results: IngestResultInput[] = [];
      let gpu_info: string | undefined;
      let cpu_info: string | undefined;
      try {
        const parsed = parseLlamaBench(stdout, input.item.n_cpu_moe, input.repeats);
        results = parsed.results;
        gpu_info = parsed.gpu_info;
        cpu_info = parsed.cpu_info;
        log?.debug(`parsed ${results.length} result row(s) from llama-bench JSON output`);
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        log?.warn(`failed to parse llama-bench output: ${message}`);
        stderr += `\n${message} (raw stdout: ${stdout.slice(0, 500)})`;
      }
      // false: llama-bench has no --model-draft/MTP support at all, so this
      // path only ever loads one model.
      const offload = parseOffloadLayers(stderr, false);
      // Same raw, pre-collapse stderr offload parsing needs -- see
      // parseModelBufferSizes's own doc comment.
      const modelBufferSizes = parseModelBufferSizes(stderr) ?? undefined;
      // After offload/buffer-size parsing (which needs the real line-by-line
      // stderr, unaffected by this anyway) but before returning -- this is
      // the stderr a failed item's `error` field is built from verbatim.
      stderr = collapseTensorLoadSpam(stderr);
      resolve({ stdout, stderr, code, signal, timedOut, results, gpu_info, cpu_info, offload, modelBufferSizes });
    });
  });
}
