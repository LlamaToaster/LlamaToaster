import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { SPEED_RUN_METHOD_VERSION } from "../../../../shared/types.js";
import { JobControl } from "../jobControl.js";
import {
  LlamaServerOutputError,
  RuntimeServerStartupError,
  type CurvePointExecutionInput,
  type SpawnRuntimeServerInput,
} from "../runtimeBench.js";
import { executeBenchmarkJob } from "./sweep.js";
import { benchmarkJob, row, testWorker } from "./testWorker.js";

// The jobs that measure through llama-server (context curve, slot ladder, fill
// curve, speed run) with the server and its requests replaced: which servers
// they start, whether each one is stopped, and what they report.
const servers: SpawnRuntimeServerInput[] = [];
const requests: CurvePointExecutionInput[] = [];
let running = 0;
let killed: string[] = [];
let onStart: (input: SpawnRuntimeServerInput) => void;
let onRequest: (input: CurvePointExecutionInput) => { results: ReturnType<typeof row>[]; warning?: string } | void;
let onFill: () => { stopped: boolean } | void;
vi.mock("../runtimeBench.js", async (original) => ({
  ...(await original<typeof import("../runtimeBench.js")>()),
  spawnRuntimeServer: async (input: SpawnRuntimeServerInput) => {
    servers.push(input);
    const name = `server ${servers.length}`;
    const proc = { pid: servers.length, kill: () => killed.push(name) };
    input.onSpawn?.(proc as never);
    onStart(input);
    running++;
    let up = true;
    return {
      port: 1,
      proc,
      stderr: () => "",
      stop: async () => {
        if (up) running--;
        up = false;
      },
    };
  },
  executeCurvePoint: async (input: CurvePointExecutionInput) => {
    requests.push(input);
    return onRequest(input) ?? { results: [row("pp"), row("tg")] };
  },
  executeFillCurve: async () => ({ results: [row("pp")], stopped: false, ...onFill() }),
  executeKneeLadder: async (input: { slots: number[]; beforeSlotCount: (slots: number) => Promise<number> }) => {
    for (const slots of input.slots) await input.beforeSlotCount(slots);
    return input.slots.map((concurrency) => ({ ...row("tg"), concurrency }));
  },
}));
vi.mock("../sampler.js", async () => (await import("./testWorker.js")).fakeSampler);
vi.mock("../llama-builds.js", async () => (await import("./testWorker.js")).fakeBuilds);
vi.mock("../local-header.js", async () => (await import("./testWorker.js")).fakeLocalHeader);
vi.mock("../log.js", async () => (await import("./testWorker.js")).fakeLog);

let t: ReturnType<typeof testWorker>;
let job: JobControl;
beforeEach(() => {
  t = testWorker();
  job = new JobControl("job");
  servers.length = requests.length = running = 0;
  killed = [];
  onStart = () => {};
  onRequest = () => {};
  onFill = () => {};
});
afterEach(() => {
  t.remove();
  // Whatever happened, no llama-server is left holding the GPU and the log went out.
  expect(running).toBe(0);
});

const outOfMemory = () => {
  throw new RuntimeServerStartupError("llama-server exited", {
    stderr: "ggml_vulkan: failed to allocate",
    code: 1,
    signal: null,
  });
};
const stopAndFail = () => {
  job.requestStop();
  throw new Error("terminated");
};

describe("a context curve", () => {
  const curve = (over = {}) =>
    benchmarkJob({
      mode: "context_curve",
      curve_point: { effective_ctx: [1024, 2048, 4096], n_gen: 64, repeats: 2, ...over },
    });

  it("gives every context a server of its own and reports it as its own item", async () => {
    await executeBenchmarkJob(t.worker, job, curve({ placement: { ngl: 7 }, kv_pair: ["f16", "f16"] }));
    expect(servers.map((s) => s.item.n_prompt)).toEqual([1024, 2048, 4096]);
    // The rows take their configuration from the item the requests were given.
    expect(requests.every((r) => r.item.n_gpu_layers === 7 && r.item.cache_type_k === "f16" && r.nGen === 64)).toBe(
      true
    );
    expect(t.statuses()).toEqual(["0:done", "1:done", "2:done"]);
    expect(t.pushed).toEqual(["run"]);
  });

  it("a stop kills the running server and starts no other", async () => {
    onRequest = stopAndFail;
    await executeBenchmarkJob(t.worker, job, curve());
    expect(killed).toEqual(["server 1"]);
    expect(servers).toHaveLength(1);
    expect(t.statuses()).toEqual(["0:cancelled", "1:cancelled", "2:cancelled"]);
  });

  it("a pause holds the next context until it is lifted", async () => {
    onRequest = () => job.setPaused(true);
    const done = executeBenchmarkJob(t.worker, job, curve({ effective_ctx: [1024, 2048] }));
    await vi.waitFor(() => expect(t.statuses()).toEqual(["0:done"]));
    await new Promise((r) => setTimeout(r, 50));
    expect(servers).toHaveLength(1);
    onRequest = () => {};
    job.setPaused(false);
    await done;
    expect(t.statuses()).toEqual(["0:done", "1:done"]);
  });

  it("a context that fails does not cost the others", async () => {
    onRequest = ({ effectiveCtx }) => {
      if (effectiveCtx === 2048) throw new Error("socket hang up");
    };
    await executeBenchmarkJob(t.worker, job, curve());
    expect(t.statuses()).toEqual(["0:done", "1:failed", "2:done"]);
  });

  it("a failure of the model itself skips the contexts after it", async () => {
    onRequest = () => {
      throw new LlamaServerOutputError("unreadable output", "raw");
    };
    await executeBenchmarkJob(t.worker, job, curve());
    expect(servers).toHaveLength(1);
    expect(t.statuses()).toEqual(["0:failed", "1:skipped", "2:skipped"]);
  });

  it("no usable timing is a failure that says which one was missing", async () => {
    onRequest = () => ({ results: [], warning: "no prompt timing" });
    await executeBenchmarkJob(t.worker, job, curve({ effective_ctx: 1024 }));
    expect(t.ended).toMatchObject([{ status: "failed", error: expect.stringContaining("no prompt timing") }]);
  });

  it("refuses to generate nothing, and resumes after finished contexts", async () => {
    await expect(executeBenchmarkJob(t.worker, job, curve({ n_gen: 0 }))).rejects.toThrow("n_gen >= 1");
    expect(servers).toHaveLength(0);
    await executeBenchmarkJob(t.worker, job, { ...curve(), completed_idx: [0, 1] });
    expect(t.statuses()).toEqual(["2:done"]);
  });
});

describe("a slot ladder", () => {
  const ladder = () => benchmarkJob({ mode: "knee", knee_spec: { n_prompt: 256, n_gen: 32, slots: [1, 2, 4] } });

  it("restarts the server for every slot count and stops the last one", async () => {
    await executeBenchmarkJob(t.worker, job, ladder());
    expect(servers.map((s) => s.slots)).toEqual([1, 2, 4]);
    expect(t.statuses()).toEqual(["0:done"]);
    expect(t.ended[0].results!.map((r) => r.concurrency)).toEqual([1, 2, 4]);
  });

  it("a stop between slot counts starts no further server", async () => {
    onStart = ({ slots }) => {
      if (slots === 2) job.requestStop();
    };
    await executeBenchmarkJob(t.worker, job, ladder());
    expect(servers.map((s) => s.slots)).toEqual([1, 2]);
    expect(t.statuses()).toEqual(["0:cancelled"]);
  });
});

describe("a fill curve", () => {
  const fill = () =>
    benchmarkJob({ mode: "fill_curve", fill_curve: { ctx: 8192, steps: 4 } }, { n_gpu_layers: [10, 29] });

  it("starts each curve's server at the context it names", async () => {
    await executeBenchmarkJob(t.worker, job, fill());
    expect(servers.map((s) => [s.contextSizeOverride, s.item.n_gpu_layers])).toEqual([
      [8192, 10],
      [8192, 29],
    ]);
    expect(t.statuses()).toEqual(["0:done", "1:done"]);
  });

  it("a curve that does not fit reads as out of memory, and the next still runs", async () => {
    onStart = ({ item }) => {
      if (item.n_gpu_layers === 10) outOfMemory();
    };
    await executeBenchmarkJob(t.worker, job, fill());
    expect(t.statuses()).toEqual(["0:failed_oom", "1:done"]);
  });

  it("a curve cut short by a stop is cancelled, not stored", async () => {
    onFill = () => {
      job.requestStop();
      return { stopped: true };
    };
    await executeBenchmarkJob(t.worker, job, fill());
    expect(servers).toHaveLength(1);
    expect(t.statuses()).toEqual(["0:cancelled", "1:cancelled"]);
    expect(t.ended[0].results).toBeUndefined();
  });
});

describe("a speed run", () => {
  const candidate = {
    label: "c",
    source: "baseline",
    ot: null,
    ctk: "f16",
    ctv: "f16",
    fa: "on",
    threads: null,
  } as const;
  const speed = () =>
    benchmarkJob({
      mode: "speed_run",
      speed_run: {
        target_ctx: 16384,
        prompt_tokens: 1280,
        n_gen: 512,
        repeats: 3,
        candidates: [{ ...candidate, ngl: 5 } as never, { ...candidate, ngl: 29, ub: 1024 } as never],
      },
    });

  it("warms each server up, measures at the target context, and stamps its own method", async () => {
    await executeBenchmarkJob(t.worker, job, speed());
    expect(servers.map((s) => [s.contextSizeOverride, s.item.n_gpu_layers, s.item.ubatch_size])).toEqual([
      [16384, 5, 512],
      [16384, 29, 1024],
    ]);
    expect(requests.map((r) => [r.effectiveCtx, r.repeats])).toEqual([
      [256, 1],
      [1280, 3],
      [256, 1],
      [1280, 3],
    ]);
    expect(t.statuses()).toEqual(["0:done", "1:done"]);
    expect(t.ended.flatMap((e) => e.results!).every((r) => r.method_version === SPEED_RUN_METHOD_VERSION)).toBe(true);
  });

  it("a failed warm-up does not cost the measurement", async () => {
    onRequest = ({ effectiveCtx }) => {
      if (effectiveCtx === 256) throw new Error("cold");
    };
    await executeBenchmarkJob(t.worker, job, speed());
    expect(t.statuses()).toEqual(["0:done", "1:done"]);
  });

  it("tells a candidate that does not fit from one the user stopped", async () => {
    onStart = ({ item }) => {
      if (item.n_gpu_layers === 5) outOfMemory();
      job.requestStop();
      outOfMemory();
    };
    await executeBenchmarkJob(t.worker, job, speed());
    expect(t.statuses()).toEqual(["0:failed_oom", "1:cancelled"]);
  });
});
