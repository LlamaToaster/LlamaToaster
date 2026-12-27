// What an MTP run needs, and the llama-server arguments it becomes.

import type { ChildProcess } from "node:child_process";
import type { SweepItem } from "../../../../shared/sweep.js";
import type { BenchLogger } from "../bench.js";
import { modelLoadArgs, supportsFlag } from "../binary-probe.js";

export interface ServerBenchRunInput {
  // Timed work is over and the process is still up: the caller's last chance to
  // read its memory.
  beforeStop?: () => Promise<void>;
  modelPath: string;
  // --model-draft target, only for a Gemma-4-style base model whose MTP head
  // ships as a separate companion file -- omitted for Qwen-style models
  // where the head is already baked into modelPath itself.
  mtpModelPath?: string;
  item: SweepItem;
  repeats: number;
  llamaServerPath: string;
  port: number;
  // See bench.ts's BenchRunInput.mainGpu -- same meaning, same
  // `-sm none -mg <index>` flags, applied in buildArgs below.
  mainGpu?: number;
  /** Appended to the model-loading flags (loadPlan.ts). */
  extraArgs?: string[];
  timeoutMs?: number;
  onSpawn?: (proc: ChildProcess) => void;
  // Called twice per repeat (once right before its /completion request goes
  // out, once right after its result is known) -- runServerBench drives its own
  // repeat loop directly, so (unlike bench.ts's llama-bench path) there's no
  // subprocess stderr to regex-scrape for progress markers. liveTps is the
  // most recently measured reading for whichever phase is being reported,
  // carried forward from the prior repeat when this repeat hasn't produced
  // a fresh one yet (see runServerBench's lastPpLive/lastTgLive).
  onProgress?: (phase: "loading" | "processing" | "generating", detail: string, liveTps?: number) => void;
  log?: BenchLogger;
  // Overrides where the per-model "working" prompt offset (see
  // ./offsets.ts) is persisted -- only ever set by tests; real
  // callers rely on the default (a file next to this worker's install).
  offsetStorePath?: string;
}

// Padding above n_prompt+n_gen so llama-server's own context accounting
// (special tokens, its internal bookkeeping) never rejects a request that's
// exactly at the context-size edge.
const CONTEXT_MARGIN = 256;

export async function buildArgs(input: ServerBenchRunInput): Promise<string[]> {
  const item = input.item;
  const args = [
    "-m",
    input.modelPath,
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
    "-c",
    String(item.n_prompt + item.n_gen + CONTEXT_MARGIN),
    "--port",
    String(input.port),
    "--host",
    "127.0.0.1",
    "--spec-type",
    "draft-mtp",
    // Only ever one /completion request in flight at a time (the repeat loop
    // below is strictly sequential), but llama-server's own default spins up
    // multiple slots (observed live: n_slots=4) and sizes its unified KV
    // cache for all of them combined even though 3 sit idle the entire run.
    // Pinning to 1 slot removes that unused allocation/bookkeeping from the
    // pp comparison against llama-bench (which has no slot concept at all)
    // -- confirmed via real b10516 stderr logs that pp under MTP measured
    // ~285-300 tok/s against llama-bench's ~1500-1700 tok/s for the same
    // model/layers/batch on the same run, well before this flag existed.
    "--parallel",
    "1",
    // Exposes /metrics, the only way to confirm the draft model is actually
    // contributing accepted tokens rather than --spec-type draft-mtp above
    // silently no-opping (bad/incompatible --model-draft file, draft model
    // failing to load while the base model still starts fine, etc) -- see
    // ./specDecode.ts.
    "--metrics",
    // Unconditional, not probed like bench.ts's supportsVerboseFlag: default
    // verbosity (3, "info") prints none of the "load_tensors: offloaded
    // X/Y layers to GPU" detail app/worker/src/bench.ts's parseOffloadLayers
    // needs. --help documents the scale as 0=generic, 1=error, 2=warning,
    // 3=info (default), 4=trace, 5=debug. Level 4 was used for a while
    // (confirmed live against b10405 that it surfaces the offload line plus
    // every other diagnostic worth keeping while skipping level 5's
    // per-token/per-draft-candidate trace) but that same trace is the ONLY
    // level that also prints bench/loadReport.ts's LAYER_DEVICE_LINE_RE lines ("layer N
    // assigned to device ..."), llama.cpp's own ground truth for how many
    // layers actually landed on the GPU -- at level 4 that number was always
    // a byte-ratio guess. 5 trades a bounded amount of extra per-token noise
    // (see bench.ts's appendBoundedOutput, which now caps the live capture
    // regardless of level) for an exact count instead of an estimate. See
    // logDiagnosticOutput in app/worker/src/benchOutput.ts for how the mirrored worker
    // log stays uncluttered either way.
    "--verbosity",
    "5",
  ];
  if (input.mainGpu != null) {
    args.push("-sm", "none", "-mg", String(input.mainGpu));
  }
  // See bench.ts's identical block -- applies regardless of MTP (unlike
  // -ngld just below, which only makes sense alongside an actual
  // --model-draft), so this is its own condition, not nested inside the
  // mtpModelPath branch.
  if (item.n_cpu_moe > 0) {
    args.push("--n-cpu-moe", String(item.n_cpu_moe));
  }
  // Probe, same pattern as loadDriver.ts's buildServerArgs (see its own
  // comment for the full rationale): --fit (default "on" on builds that have
  // it) auto-adjusts whichever of -ngl/-c/-ts/-ot were left unset to fit free
  // device memory. -ngl and -c are always explicit above, but -ot (what
  // --n-cpu-moe just above is a friendlier alias for) is only ever set when
  // n_cpu_moe>0 -- at 0, an MTP item's MoE placement is genuinely unset, so
  // --fit could silently push experts to CPU on a model that doesn't fully
  // fit at the requested -ngl. Forcing it off closes that gap unconditionally
  // rather than depending on whether --n-cpu-moe would otherwise have
  // shielded -ot from the fitter on its own.
  if (await supportsFlag(input.llamaServerPath, "--fit").catch(() => false)) {
    args.push("--fit", "off");
  }
  // Same probe pattern and rationale as bench.ts: keeps the model (and
  // draft model, if any) locked in RAM, and -- this being a speed benchmark
  // (MTP tok/s) -- forces mmap off so a run's timing doesn't depend on the OS
  // page cache an earlier load left behind. `--load-mode mlock` on current
  // builds, --mlock / --no-mmap on older ones.
  args.push(...(await modelLoadArgs(input.llamaServerPath)));
  if (input.extraArgs?.length) args.push(...input.extraArgs);
  if (input.mtpModelPath) {
    args.push("--model-draft", input.mtpModelPath);
    // Confirmed live against the installed build's own --help: llama-server
    // exposes -ngld/--n-gpu-layers-draft as an independent offload count for
    // the draft model (default "auto" when omitted, which is what every run
    // before this field existed effectively got). Only meaningful alongside
    // an actual --model-draft -- pushing it with no draft model loaded has
    // nothing to apply to.
    args.push("-ngld", String(item.n_gpu_layers_draft));
  }
  return args;
}
