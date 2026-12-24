import type { ActiveJobReport, Model, ProbeAttemptReport, TestItemTerminalInput, TestItemTickInput } from "../../../shared/types.js";

/** How often a running item's live progress tick (phase + ram/vram) is sent. */
export const TICK_INTERVAL_MS = 2000;

/**
 * What a job executor needs from the worker process around it: its settings,
 * and its line to the server. Built once in index.ts; tests pass their own.
 */
export interface WorkerServices {
  /** The server every report goes to. */
  readonly url: string;
  readonly buildsDir: string;
  /** Local port llama-server is bound to. One job runs at a time, so one is enough. */
  readonly serverPort: number;
  /** Most real loads one probe may make. Read on every use: the operator can change it mid-run. */
  probeMaxLoads(): number;
  resolveModelPath(model: Model): Promise<string>;
  runLogFilePath(runId: string): string;
  /** Runs a server call with the worker's token, refreshing it once if it has expired. */
  withAuth<T>(call: (token: string) => Promise<T>): Promise<T>;
  /** Fire-and-forget progress; a lost tick is caught up by the next one. */
  sendTick(runId: string, idx: number, tick: TestItemTickInput): void;
  sendProbeAttemptTick(runId: string, seq: number, attempt: ProbeAttemptReport): void;
  /** An item's final outcome, retried until it lands. */
  safeItemTerminal(runId: string, idx: number, outcome: TestItemTerminalInput): Promise<void>;
  updateJobReport(patch: Partial<Omit<ActiveJobReport, "job_id">>): void;
  pushTestLogIfPresent(runId: string): Promise<void>;
}
