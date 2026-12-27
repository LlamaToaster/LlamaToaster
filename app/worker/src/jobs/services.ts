import type { SpillBaseline } from "../../../../shared/gpuSpill.js";
import type {
  ActiveJobReport,
  Backend,
  FitCheckSource,
  HardwareInfo,
  Model,
  ProbeAttemptReport,
  TestItemTerminalInput,
  TestItemTickInput,
  VramDiscrepancyPolicy,
} from "../../../../shared/types.js";

/** How often a running item's live progress tick (phase + ram/vram) is sent. */
export const TICK_INTERVAL_MS = 2000;

export function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

export interface ActiveBuild {
  tag: string;
  path: string;
  serverPath?: string;
}

/** A model llama-fit-params can size: its file, or a stand-in holding its real header. */
export interface PreparedModel {
  path: string;
  source: FitCheckSource;
  fetchedBytes: number;
  cleanup: () => Promise<void>;
}

/**
 * What a job executor needs from the worker process around it: its settings,
 * and its line to the server. Built once in index.ts; tests pass their own.
 */
export interface WorkerServices {
  /** The server every report goes to. */
  readonly url: string;
  /** The key this machine is known by there. */
  readonly machineId: string;
  readonly workerName: string;
  readonly hardware: HardwareInfo;
  readonly buildsDir: string;
  readonly modelDir: string;
  /** Where each item's full llama.cpp output is kept. */
  readonly rawJsonDir: string;
  readonly benchTimeoutMs: number | undefined;
  /** Local port llama-server is bound to. One job runs at a time, so one is enough. */
  readonly serverPort: number;
  /** Most real loads one probe may make. Read on every use: the operator can change it mid-run. */
  probeMaxLoads(): number;
  /** What to do with an item whose offload never landed in VRAM. Read on every use, like the cap above. */
  vramDiscrepancyPolicy(): VramDiscrepancyPolicy;
  /** A served model is loaded, so free memory reads low. */
  daemonHoldsGpu(): boolean;
  /** The instruction set this build runs with; the heartbeat reports the last one read. Null when it cannot tell. */
  readCpuIsa(benchPath: string): Promise<string | null>;
  resolveModelPath(model: Model): Promise<string>;
  /** The model file when it is here, else a stand-in holding its header from Hugging Face. */
  modelPathOrHeader(model: Model, slot: string, opts?: { exactOnly?: boolean }): Promise<PreparedModel>;
  runLogFilePath(runId: string): string;
  /** Runs a server call with the worker's token, refreshing it once if it has expired. */
  withAuth<T>(call: (token: string) => Promise<T>): Promise<T>;
  /** Fire-and-forget progress; a lost tick is caught up by the next one. */
  sendTick(runId: string, idx: number, tick: TestItemTickInput): void;
  sendProbeAttemptTick(runId: string, seq: number, attempt: ProbeAttemptReport): void;
  /** An item's final outcome, retried until it lands. */
  safeItemTerminal(runId: string, idx: number, outcome: TestItemTerminalInput): Promise<void>;
  /** Keeps what a context test's anchor measured, for the Serve page's spill check. */
  keepSpillBaseline(measured: { modelPath: string; backend: Backend; buildTag: string }, baseline: SpillBaseline): void;
  updateJobReport(patch: Partial<Omit<ActiveJobReport, "job_id">>): void;
  pushTestLogIfPresent(runId: string): Promise<void>;
}
