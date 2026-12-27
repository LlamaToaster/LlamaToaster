import type { ChildProcess } from "node:child_process";
import type { TerminalTestItemStatus } from "../../../shared/types.js";

const PAUSE_POLL_MS = 500;

/**
 * Stop and pause for one job. The worker loop makes a new one for every job it
 * claims and hands it to the job's executor, so nothing here can outlive its
 * job, and an executor has no flag of its own to reset.
 *
 * Stop is final and kills the job's process at once. Pause only holds between
 * items: llama-bench runs every repeat of an item in one process, and pausing
 * inside it would corrupt that repeat's timing.
 */
export class JobControl {
  /**
   * A retry reproduced the VRAM fallback, so its cause is not a passing one:
   * later items of this job fail at once instead of each paying for a retry.
   */
  vramFallbackPersistent = false;

  private proc: ChildProcess | null = null;
  private stopRequested = false;
  private pauseRequested = false;

  constructor(readonly jobId: string) {}

  get stopped(): boolean {
    return this.stopRequested;
  }

  requestStop(): void {
    this.stopRequested = true;
    this.kill();
  }

  /** An executor that has more to do after a pause than go on (the probe) asks before waiting. */
  get paused(): boolean {
    return this.pauseRequested;
  }

  setPaused(paused: boolean): void {
    this.pauseRequested = paused;
  }

  /** The process a stop has to kill. One started after the stop is killed right away. */
  attach(proc: ChildProcess): void {
    this.proc = proc;
    if (this.stopRequested) this.kill();
  }

  detach(): void {
    this.proc = null;
  }

  /** Ends the running process without marking the job stopped (the worker is exiting). */
  kill(): void {
    this.proc?.kill("SIGKILL");
  }

  /** Returns at once when the job is not paused, else when it is resumed or stopped. */
  async waitWhilePaused(): Promise<void> {
    while (this.pauseRequested && !this.stopRequested) {
      await new Promise((resolve) => setTimeout(resolve, PAUSE_POLL_MS));
    }
  }

  /** How an item that did not finish ends: as cancelled when the user stopped the job, else as it failed. */
  unfinished(status: TerminalTestItemStatus, error: string): { status: TerminalTestItemStatus; error: string } {
    return this.stopRequested ? { status: "cancelled", error: "cancelled by user" } : { status, error };
  }
}
