// Runs tasks that share a key one at a time, in the order they arrive. Two
// download jobs for one file used to run side by side over the same .part and
// the same set-aside copy (audit 2026-11-15 F5): the second now waits for the
// first. A paused or cancelled job stops waiting at once, and one that leaves
// early never lets a later one skip ahead of a task still running.
export class KeyedLock {
  private readonly tails = new Map<string, Promise<void>>();

  /** Whether a task holds or waits for `key`. */
  busy(key: string): boolean {
    return this.tails.has(key);
  }

  /**
   * Runs `task` once every earlier task for `key` has finished. `onWait` is
   * called first when it has to wait. Rejects with the signal's reason, without
   * running `task`, if `signal` aborts while waiting.
   */
  async run<T>(key: string, task: () => Promise<T>, opts: { signal?: AbortSignal; onWait?: () => void } = {}): Promise<T> {
    const previous = this.tails.get(key);
    let release!: () => void;
    const mine = new Promise<void>((resolve) => (release = resolve));
    // Never rejects: `previous` is one of these, and `mine` only resolves.
    const tail = (previous ?? Promise.resolve()).then(() => mine);
    this.tails.set(key, tail);
    try {
      if (previous) {
        opts.onWait?.();
        await untilAborted(previous, opts.signal);
      }
      opts.signal?.throwIfAborted();
      return await task();
    } finally {
      release();
      if (this.tails.get(key) === tail) this.tails.delete(key);
    }
  }
}

function untilAborted(wait: Promise<void>, signal: AbortSignal | undefined): Promise<void> {
  if (!signal) return wait;
  if (signal.aborted) return Promise.reject(abortReason(signal));
  return new Promise<void>((resolve, reject) => {
    const onAbort = () => reject(abortReason(signal));
    signal.addEventListener("abort", onAbort, { once: true });
    wait.then(() => {
      signal.removeEventListener("abort", onAbort);
      resolve();
    });
  });
}

function abortReason(signal: AbortSignal): unknown {
  return signal.reason ?? new Error("aborted");
}
