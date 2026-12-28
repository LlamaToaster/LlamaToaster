import { describe, expect, it } from "vitest";
import { KeyedLock } from "./keyedLock.js";

function gate() {
  let open!: () => void;
  const opened = new Promise<void>((resolve) => (open = resolve));
  return { open, opened };
}

const tick = () => new Promise((resolve) => setTimeout(resolve, 0));

describe("KeyedLock", () => {
  it("runs tasks for one key one after another, in arrival order", async () => {
    const lock = new KeyedLock();
    const order: string[] = [];
    const first = gate();
    const a = lock.run("f", async () => {
      order.push("a start");
      await first.opened;
      order.push("a end");
    });
    let waited = false;
    const b = lock.run(
      "f",
      async () => {
        order.push("b");
      },
      { onWait: () => (waited = true) }
    );
    await tick();
    expect(order).toEqual(["a start"]);
    expect(waited).toBe(true);
    first.open();
    await Promise.all([a, b]);
    expect(order).toEqual(["a start", "a end", "b"]);
    expect(lock.busy("f")).toBe(false);
  });

  it("lets different keys run at once", async () => {
    const lock = new KeyedLock();
    const hold = gate();
    const running: string[] = [];
    const a = lock.run("x", async () => {
      running.push("x");
      await hold.opened;
    });
    const b = lock.run("y", async () => {
      running.push("y");
    });
    await b;
    expect(running).toEqual(["x", "y"]);
    hold.open();
    await a;
  });

  it("frees the key when a task throws", async () => {
    const lock = new KeyedLock();
    await expect(lock.run("f", async () => Promise.reject(new Error("boom")))).rejects.toThrow("boom");
    expect(lock.busy("f")).toBe(false);
    await expect(lock.run("f", async () => 7)).resolves.toBe(7);
  });

  it("stops a waiter that is aborted, without running it, and keeps the queue behind the running task", async () => {
    const lock = new KeyedLock();
    const hold = gate();
    const order: string[] = [];
    const a = lock.run("f", async () => {
      await hold.opened;
      order.push("a");
    });
    const controller = new AbortController();
    const b = lock.run("f", async () => void order.push("b"), { signal: controller.signal });
    const c = lock.run("f", async () => void order.push("c"));
    controller.abort(new Error("paused"));
    await expect(b).rejects.toThrow("paused");
    await tick();
    // c still waits for a: b leaving early doesn't let it skip ahead.
    expect(order).toEqual([]);
    hold.open();
    await Promise.all([a, c]);
    expect(order).toEqual(["a", "c"]);
  });

  it("doesn't start a task whose signal is already aborted", async () => {
    const lock = new KeyedLock();
    let ran = false;
    await expect(
      lock.run("f", async () => void (ran = true), { signal: AbortSignal.abort(new Error("gone")) })
    ).rejects.toThrow("gone");
    expect(ran).toBe(false);
    expect(lock.busy("f")).toBe(false);
  });
});
