import type { ChildProcess } from "node:child_process";
import { afterEach, describe, expect, it, vi } from "vitest";
import { JobControl } from "./jobControl.js";

const fakeProc = () => {
  const kill = vi.fn();
  return { proc: { kill } as unknown as ChildProcess, kill };
};

afterEach(() => vi.useRealTimers());

describe("JobControl", () => {
  it("a stop kills the running process and marks the job stopped", () => {
    const job = new JobControl("j");
    const { proc, kill } = fakeProc();
    job.attach(proc);
    expect(job.stopped).toBe(false);
    job.requestStop();
    expect(job.stopped).toBe(true);
    expect(kill).toHaveBeenCalledWith("SIGKILL");
  });

  it("a stop that arrives between processes kills the next one as it starts", () => {
    const job = new JobControl("j");
    job.requestStop();
    const { proc, kill } = fakeProc();
    job.attach(proc);
    expect(kill).toHaveBeenCalledTimes(1);
  });

  it("a process that was let go is out of a later stop's reach", () => {
    const job = new JobControl("j");
    const { proc, kill } = fakeProc();
    job.attach(proc);
    job.detach();
    job.requestStop();
    expect(kill).not.toHaveBeenCalled();
  });

  it("killing the process for a worker exit does not read as a user stop", () => {
    const job = new JobControl("j");
    const { proc, kill } = fakeProc();
    job.attach(proc);
    job.kill();
    expect(kill).toHaveBeenCalledTimes(1);
    expect(job.stopped).toBe(false);
  });

  it("holds while paused, and a stop ends the wait", async () => {
    vi.useFakeTimers();
    const job = new JobControl("j");
    let released = 0;
    job.setPaused(true);
    void job.waitWhilePaused().then(() => released++);
    await vi.advanceTimersByTimeAsync(5_000);
    expect(released).toBe(0);
    job.setPaused(false);
    await vi.advanceTimersByTimeAsync(500);
    expect(released).toBe(1);

    job.setPaused(true);
    void job.waitWhilePaused().then(() => released++);
    job.requestStop();
    await vi.advanceTimersByTimeAsync(500);
    expect(released).toBe(2);
  });

  it("does not wait at all when nothing is paused", async () => {
    vi.useFakeTimers();
    await new JobControl("j").waitWhilePaused();
  });

  it("an unfinished item is cancelled after a stop, and keeps its own failure otherwise", () => {
    const job = new JobControl("j");
    expect(job.unfinished("failed_oom", "out of memory")).toEqual({ status: "failed_oom", error: "out of memory" });
    job.requestStop();
    expect(job.unfinished("failed_oom", "out of memory")).toEqual({ status: "cancelled", error: "cancelled by user" });
  });

  it("nothing carries over to the next job", () => {
    const first = new JobControl("a");
    first.requestStop();
    first.setPaused(true);
    first.vramFallbackPersistent = true;
    const second = new JobControl("b");
    expect([second.stopped, second.vramFallbackPersistent]).toEqual([false, false]);
  });
});
