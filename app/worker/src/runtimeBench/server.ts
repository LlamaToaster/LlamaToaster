// Starts llama-server for a test, waits until it is ready, and stops it.

import { type ChildProcess, spawn } from "node:child_process";
import { appendFileSync } from "node:fs";
import type { SweepItem } from "../../../../shared/sweep.js";
import { appendBoundedOutput, type BenchLogger, MAX_CAPTURED_PROCESS_OUTPUT_CHARS } from "../bench.js";
import { buildServerArgs } from "../loadDriver.js";
import { modelLoadArgs, supportsFlag } from "../binary-probe.js";

const READY_POLL_INTERVAL_MS = 500;
const READY_TIMEOUT_MS = 120_000;
const STOP_GRACE_MS = 5_000;

export interface RuntimeServerHandle {
  proc: ChildProcess;
  port: number;
  stderr: () => string;
  stop: () => Promise<{ code: number | null; signal: NodeJS.Signals | null }>;
  /**
   * Set when the first load failed the way diedAfterPinnedRefusal describes and this server is the second load, with
   * --no-host: the weights kept in RAM sit in an ordinary buffer instead of pinned (shared) memory, which costs prefill
   * speed on any layer the GPU works on from RAM. Says why, for the test's own log/warning.
   */
  hostBuffersOff?: string;
}

/**
 * A load that did not come up after llama.cpp was refused pinned host memory. On Windows pinned memory counts against
 * the GPU's shared-memory limit (half of RAM); once the RAM-side weights outgrow it a chunk is refused and llama.cpp
 * carries on with an ordinary buffer -- often fine, but near the limit loads then fail in ways that look unrelated.
 * Measured 2026-12-03 on flint-UD-Q4_K_XL (25 GB), RX 6600 XT, 32 GB RAM, all with --no-host as the fix:
 * - ROCm: "unspecified launch failure" 4 loads of 4 for one placement; 4 of 4 loaded with --no-host;
 * - Vulkan: "vk::Queue::submit: ErrorOutOfDeviceMemory" with 4 GB of weights on the 8 GB card; loaded with --no-host;
 * - Vulkan: a load holding ~2 GB more dedicated VRAM than it claimed, which stalled or failed its compute buffer;
 *   with --no-host it held 5502 MiB for a 5470 MiB claim.
 * So the refusal is the sign, not the error text: a real shortage costs one extra load. The crash's own 1 MiB
 * "...pinned memory: unspecified launch failure" trace is not a refusal.
 */
export function diedAfterPinnedRefusal(stderr: string): boolean {
  return /failed to allocate [\d.]+ MiB of pinned memory: out of memory|ggml_vulkan: Failed to allocate pinned memory/i.test(
    stderr
  );
}

/** Pause before the --no-host load: a dead load's locked host memory is not returned at once (a second 19 GB load
 * straight after the first failed in the same study). */
const NO_HOST_RETRY_PAUSE_MS = 45_000;

// Thrown by spawnRuntimeServer when the child dies, or never opens its
// health port, before waitForReady is satisfied. A plain Error would lose
// the process's captured output the instant it's thrown -- spawnRuntimeServer
// never gets to construct/return a RuntimeServerHandle in this path, so
// without this the caller has no way to reach stderr()/exit info at all (see
// jobs/probe/load.ts's runOneProbeLoad, which used to see `server` stuck at
// null for exactly this reason and so could never classify OOM here).
export class RuntimeServerStartupError extends Error {
  readonly stderr: string;
  readonly code: number | null;
  readonly signal: NodeJS.Signals | null;

  constructor(message: string, info: { stderr: string; code: number | null; signal: NodeJS.Signals | null }) {
    super(message);
    this.name = "RuntimeServerStartupError";
    this.stderr = info.stderr;
    this.code = info.code;
    this.signal = info.signal;
  }
}

// Test seam, same spirit as ./completion.ts's CompletionFn: lets a test drive a real
// (but trivial, script-based) child process instead of needing a real
// llama-server binary on disk just to exercise the readiness-failure path.
export type SpawnFn = (path: string, args: string[]) => ChildProcess;

export interface SpawnRuntimeServerInput {
  llamaServerPath: string;
  modelPath: string;
  port: number;
  item: SweepItem;
  slots: number;
  mainGpu?: number;
  contextSizeOverride?: number;
  /** See ServerArgsInput.extraArgs. */
  extraArgs?: string[];
  log?: BenchLogger;
  onSpawn?: (proc: ChildProcess) => void;
  spawnFn?: SpawnFn;
  /** Test seams for the --no-host second load (see diedAfterPinnedRefusal): whether the binary takes the flag
   * (probed from its --help otherwise) and how long to wait first. */
  noHostSupported?: boolean;
  noHostRetryPauseMs?: number;
}

function defaultSpawn(path: string, args: string[]): ChildProcess {
  return spawn(path, args, { stdio: ["ignore", "pipe", "pipe"], windowsHide: true });
}

export async function spawnRuntimeServer(input: SpawnRuntimeServerInput): Promise<RuntimeServerHandle> {
  try {
    return await spawnRuntimeServerOnce(input, input.extraArgs);
  } catch (err) {
    if (!(err instanceof RuntimeServerStartupError) || !diedAfterPinnedRefusal(err.stderr)) throw err;
    if (input.extraArgs?.includes("--no-host")) throw err;
    const supported =
      input.noHostSupported ?? (await supportsFlag(input.llamaServerPath, "--no-host").catch(() => false));
    if (!supported) throw err;
    const why =
      "the first load did not come up after pinned host memory was refused (the weights kept in RAM outgrew the " +
      "GPU's shared-memory limit), so it was loaded again with --no-host; prefill from RAM-side layers is slower this way";
    input.log?.info(`llama-server: ${why}`);
    await new Promise((r) => setTimeout(r, input.noHostRetryPauseMs ?? NO_HOST_RETRY_PAUSE_MS));
    const handle = await spawnRuntimeServerOnce(input, [...(input.extraArgs ?? []), "--no-host"]);
    return { ...handle, hostBuffersOff: why };
  }
}

async function spawnRuntimeServerOnce(
  input: SpawnRuntimeServerInput,
  extraArgs: string[] | undefined
): Promise<RuntimeServerHandle> {
  // Probed once per binary identity. An unsupported flag disables its
  // behavior rather than failing the item.
  const supportsNoContextShift = await supportsFlag(input.llamaServerPath, "--no-context-shift").catch(() => false);
  // Same probe pattern for --fit -- see buildServerArgs's own comment
  // for why this is forced off rather than left at llama-server's default.
  const supportsFit = await supportsFlag(input.llamaServerPath, "--fit").catch(() => false);
  // Same probe pattern for the model-loading flags -- reads the model into
  // RAM and keeps it locked for the run's duration instead of left swappable.
  const modelLoad = await modelLoadArgs(input.llamaServerPath);
  const args = buildServerArgs({
    modelPath: input.modelPath,
    port: input.port,
    item: input.item,
    slots: input.slots,
    mainGpu: input.mainGpu,
    supportsNoContextShift,
    supportsFit,
    modelLoadArgs: modelLoad,
    contextSizeOverride: input.contextSizeOverride,
    extraArgs,
  });
  input.log?.info(`llama-server ${args.join(" ")}`);
  const proc = (input.spawnFn ?? defaultSpawn)(input.llamaServerPath, args);
  input.onSpawn?.(proc);

  let stderr = "";
  const dumpPath = process.env.LLAMATOASTER_DUMP_SERVER_OUTPUT;
  if (dumpPath) {
    const dump = (chunk: Buffer) => appendFileSync(dumpPath, chunk);
    proc.stderr?.on("data", dump);
    proc.stdout?.on("data", dump);
  }
  proc.stderr?.on("data", (chunk: Buffer) => {
    stderr = appendBoundedOutput(stderr, chunk.toString(), MAX_CAPTURED_PROCESS_OUTPUT_CHARS);
  });
  proc.stdout?.on("data", (chunk: Buffer) => {
    stderr = appendBoundedOutput(stderr, chunk.toString(), MAX_CAPTURED_PROCESS_OUTPUT_CHARS);
  });

  const closed = new Promise<{ code: number | null; signal: NodeJS.Signals | null }>((resolve) => {
    proc.on("close", (code, signal) => resolve({ code, signal }));
  });

  try {
    await waitForReady(input.port, Date.now() + READY_TIMEOUT_MS, closed);
  } catch (err) {
    // Still alive means this was a readiness TIMEOUT, not a death -- and
    // since this throw means the caller never gets a handle to stop() it,
    // leaving it running here would leak the process.
    if (proc.exitCode == null && proc.signalCode == null) {
      proc.kill("SIGKILL");
    }
    const exitInfo = await closed;
    const message = err instanceof Error ? err.message : String(err);
    throw new RuntimeServerStartupError(message, { stderr, ...exitInfo });
  }

  return {
    proc,
    port: input.port,
    stderr: () => stderr,
    stop: async () => {
      if (proc.exitCode == null && proc.signalCode == null) {
        proc.kill("SIGTERM");
        const timer = setTimeout(() => proc.kill("SIGKILL"), STOP_GRACE_MS);
        const result = await closed;
        clearTimeout(timer);
        return result;
      }
      return closed;
    },
  };
}

export async function waitForReady(
  port: number,
  deadlineAt: number,
  exited: Promise<{ code: number | null; signal: NodeJS.Signals | null }>
): Promise<void> {
  let dead = false;
  void exited.then(() => {
    dead = true;
  });
  while (Date.now() < deadlineAt) {
    if (dead) throw new Error("llama-server exited before it became ready");
    try {
      // Per-request limit, as serverBench/process.ts and daemon/manager.ts
      // have: a server that accepts and never answers would otherwise hold
      // this loop past the deadline until undici's 300 s header timeout.
      const res = await fetch(`http://127.0.0.1:${port}/health`, {
        signal: AbortSignal.timeout(Math.max(1, Math.min(2_000, deadlineAt - Date.now()))),
      });
      if (res.ok) return;
    } catch {
      /* not listening yet */
    }
    await new Promise((r) => setTimeout(r, READY_POLL_INTERVAL_MS));
  }
  throw new Error(`llama-server did not become ready within ${READY_TIMEOUT_MS}ms`);
}
