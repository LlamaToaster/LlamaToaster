// Waits for llama-server to answer, and stops it.

import type { ChildProcess } from "node:child_process";

const READY_POLL_INTERVAL_MS = 500;
export const READY_TIMEOUT_MS = 120_000;
export const STOP_GRACE_MS = 5000;

// `exited` is the same `closed` promise runServerBench already builds from
// proc's own "close" event -- raced against each poll wait so a server that
// dies almost immediately (e.g. a context-creation error at startup) is
// reported within a poll interval instead of only after the full
// READY_TIMEOUT_MS. Previously this looped on a plain timer with no way to
// notice the process was already gone, so a near-instant crash still burned
// the whole 120s before failing with a misleading "did not become ready"
// message -- confirmed live: a quantized-V-cache-without-flash-attn context
// error killed llama-server in ~3s, but the item still took 2 minutes to
// report failure.
export async function waitForReady(
  port: number,
  deadlineAt: number,
  exited: Promise<{ code: number | null; signal: NodeJS.Signals | null }>
): Promise<void> {
  const STILL_WAITING = Symbol("still-waiting");
  while (Date.now() < deadlineAt) {
    try {
      const res = await fetch(`http://127.0.0.1:${port}/health`, { signal: AbortSignal.timeout(2000) });
      if (res.ok) return;
    } catch {
      /* not up yet -- keep polling, unless the process itself already died */
    }
    const raced = await Promise.race([
      exited,
      new Promise<typeof STILL_WAITING>((r) => setTimeout(() => r(STILL_WAITING), READY_POLL_INTERVAL_MS)),
    ]);
    if (raced !== STILL_WAITING) {
      throw new Error(
        `llama-server exited before becoming ready (code ${raced.code}, signal ${raced.signal ?? "none"})`
      );
    }
  }
  throw new Error(`llama-server did not become ready on port ${port} within ${READY_TIMEOUT_MS}ms`);
}

// Sends SIGTERM and gives llama-server a grace period to shut down cleanly
// before escalating to SIGKILL -- unlike llama-bench (which just runs to
// completion and exits on its own), llama-server is a persistent process
// runServerBench has to explicitly stop once it has what it needs.
export async function stopServer(
  proc: ChildProcess,
  closed: Promise<{ code: number | null; signal: NodeJS.Signals | null }>
): Promise<{ code: number | null; signal: NodeJS.Signals | null }> {
  if (proc.exitCode !== null || proc.signalCode !== null) {
    return { code: proc.exitCode, signal: proc.signalCode };
  }
  proc.kill("SIGTERM");
  const timedOut = Symbol("stop-timeout");
  const result = await Promise.race([
    closed,
    new Promise<typeof timedOut>((r) => setTimeout(() => r(timedOut), STOP_GRACE_MS)),
  ]);
  if (result === timedOut) {
    proc.kill("SIGKILL");
    return closed;
  }
  return result;
}
