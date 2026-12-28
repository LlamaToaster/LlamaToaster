import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { QueueJob, WorkerStatePush } from "../../../../shared/types.js";
import type { DaemonManager } from "../daemon/manager.js";
import { type Activity, createActivity } from "./activity.js";
import type { WorkerConfig } from "./config.js";

vi.mock("../log.js", async () => (await import("../jobs/testWorker.js")).fakeLog);
const server = vi.hoisted(() => ({ pollQueue: vi.fn(), postHeartbeat: vi.fn() }));
vi.mock("../vps-client.js", async (original) => ({ ...(await original<object>()), ...server }));
import { createHeartbeat } from "./heartbeat.js";
import { runQueueLoop } from "./queueLoop.js";

const config = { worker_name: "test", url: "http://server", machine_id: "machine" } as WorkerConfig;
const withAuth = <T>(call: (token: string) => Promise<T>) => call("token");
const collectState = async () => ({}) as WorkerStatePush;
const job = (type: string, id: string = type) => ({ type, job_id: id, payload: {} }) as unknown as QueueJob;

let activity: Activity;
let events: string[];
let queue: (QueueJob | null)[];
let execute: (type: string) => Promise<void>;
let exit: boolean;

beforeEach(() => {
  activity = createActivity();
  events = [];
  queue = [];
  exit = false;
  execute = async () => {};
  // An empty list is a poll the server holds open.
  server.pollQueue.mockImplementation(async () => (queue.length ? queue.shift()! : new Promise(() => {})));
});
afterEach(() => void vi.useRealTimers());

const settle = async () => {
  for (let i = 0; i < 50; i++) await Promise.resolve();
};
function run(slots = 2) {
  const activeDownloadJobs = new Map<string, Promise<void>>();
  void runQueueLoop({
    config,
    activity,
    daemon: {
      restoreIfPending: async () => void events.push("restore"),
      suspendForJob: async (type: string) => void events.push(`suspend for ${type}`),
    } as unknown as DaemonManager,
    collectState,
    withAuth,
    downloads: {
      activeDownloadJobs,
      maxConcurrentDownloads: () => slots,
      runDownloadJob: async (d) => {
        events.push(`download ${d.job_id}`);
        await execute(d.job_id);
      },
    },
    jobs: {
      executeJob: async (control, j) => {
        events.push(
          `run ${j.type} busy=${activity.busy} phase=${activity.currentJobReport?.phase} own=${activity.currentJob === control}`
        );
        await execute(j.type);
      },
      exitAfterJob: () => exit,
    },
    reportJobOutcome: async (id, outcome) => void events.push(`${id} ${outcome.ok ? "ok" : outcome.error}`),
    kickHeartbeatSoon: () => {},
    shutdown: async (reason) => void events.push(`exit: ${reason}`),
  });
  return settle();
}

describe("the queue loop", () => {
  it("runs jobs one by one, and clears the machine's GPU only for those that need it", async () => {
    queue = [job("benchmark"), job("delete_build"), null];
    await run();
    expect(events).toEqual([
      "suspend for benchmark",
      "run benchmark busy=true phase=loading own=true",
      "benchmark ok",
      "run delete_build busy=true phase=loading own=true",
      "delete_build ok",
      "restore",
    ]);
    expect([activity.busy, activity.currentJob, activity.currentJobReport]).toEqual([false, null, null]);
  });

  it("reports a failed job and goes on", async () => {
    execute = async (type) => {
      if (type === "fit_map") throw new Error("broken");
    };
    queue = [job("fit_map"), job("delete_build")];
    await run();
    expect(events).toContain("fit_map broken");
    expect(events).toContain("delete_build ok");
  });

  it("downloads beside a job, up to the number of slots", async () => {
    const finish: Record<string, () => void> = {};
    execute = (id) => (id.startsWith("d") ? new Promise((done) => (finish[id] = done)) : Promise.resolve());
    queue = [job("download_model", "d1"), job("benchmark"), job("download_model", "d2"), job("download_model", "d3")];
    await run();
    expect(events).toContain("benchmark ok");
    expect(events).toContain("download d2");
    expect(events).not.toContain("download d3");
    finish.d1();
    await settle();
    expect(events).toContain("download d3");
  });

  it("exits only after the shutdown job is reported", async () => {
    execute = async () => void (exit = true);
    queue = [job("shutdown_worker")];
    await run();
    expect(events.slice(-2)).toEqual(["shutdown_worker ok", "exit: shutdown_worker job"]);
  });
});

describe("the heartbeat", () => {
  const answer = (over: object = {}) => ({
    control: { cancel_job_ids: [], discard_job_ids: [], pause: false },
    ...over,
  });
  const beat = async (heartbeat: ReturnType<typeof createHeartbeat>) => {
    heartbeat.startHeartbeatLoop();
    await vi.advanceTimersByTimeAsync(10_000);
  };

  it("stops the named job and the named download, and marks a cancelled download first", async () => {
    vi.useFakeTimers();
    const control = { jobId: "j", requestStop: vi.fn(), setPaused: vi.fn() };
    activity.currentJob = control as unknown as Activity["currentJob"];
    const download = new AbortController();
    let marked: boolean | undefined;
    download.signal.addEventListener("abort", () => (marked = activity.discardRequestedJobIds.has("d")));
    activity.activeDownloadControllers.set("d", download);
    server.postHeartbeat.mockResolvedValue({
      control: { cancel_job_ids: ["j", "d", "gone"], discard_job_ids: ["d"], pause: true },
    });
    await beat(createHeartbeat({ config, activity, collectState, withAuth }));
    expect(control.requestStop).toHaveBeenCalledTimes(1);
    expect(control.setPaused).toHaveBeenCalledWith(true);
    expect(marked).toBe(true);
  });

  it("takes the operator's settings and keeps them when an answer has none", async () => {
    vi.useFakeTimers();
    const heartbeat = createHeartbeat({ config, activity, collectState, withAuth });
    expect(heartbeat.vramDiscrepancyPolicy()).toBe("warn");
    server.postHeartbeat.mockResolvedValue(
      answer({ app_settings: { workerVramDiscrepancyPolicy: "fail", probeMaxLoads: 12 } })
    );
    await beat(heartbeat);
    server.postHeartbeat.mockResolvedValue(
      answer({ app_settings: { workerVramDiscrepancyPolicy: "odd", probeMaxLoads: -1 } })
    );
    await vi.advanceTimersByTimeAsync(10_000);
    expect([heartbeat.vramDiscrepancyPolicy(), heartbeat.probeMaxLoads()]).toEqual(["fail", 12]);
  });

  it("beats every 2 seconds while something downloads, and keeps going after a failure", async () => {
    vi.useFakeTimers();
    server.postHeartbeat.mockReset().mockRejectedValue(new Error("offline"));
    activity.activeDownloadReports.set("d", { job_id: "d", phase: "downloading" });
    await beat(createHeartbeat({ config, activity, collectState, withAuth }));
    await vi.advanceTimersByTimeAsync(6_000);
    expect(server.postHeartbeat).toHaveBeenCalledTimes(4);
    activity.activeDownloadReports.clear();
    await vi.advanceTimersByTimeAsync(2_000);
    await vi.advanceTimersByTimeAsync(9_000);
    expect(server.postHeartbeat).toHaveBeenCalledTimes(5);
  });
});
