import { readdirSync } from "node:fs";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { BenchResult, BenchRunInput } from "../bench.js";
import { JobControl } from "../jobControl.js";
import { executeBenchmarkJob } from "./sweep.js";
import { benchmarkJob, row, testWorker } from "./testWorker.js";

// A sweep and a thread sweep with llama-bench replaced: what is left is which
// items run, in what order, and what the server hears about each.
let bench: (input: BenchRunInput, call: number) => Partial<BenchResult> | void;
const calls: BenchRunInput[] = [];
vi.mock("../bench.js", async (original) => ({
  ...(await original<typeof import("../bench.js")>()),
  runBench: async (input: BenchRunInput): Promise<BenchResult> => {
    calls.push(input);
    const over = bench(input, calls.length);
    return { stdout: "", stderr: "", code: 0, signal: null, timedOut: false, results: [row("pp"), row("tg")], ...over };
  },
}));
vi.mock("../sampler.js", async () => (await import("./testWorker.js")).fakeSampler);
vi.mock("../llama-builds.js", async () => (await import("./testWorker.js")).fakeBuilds);
vi.mock("../local-header.js", async () => (await import("./testWorker.js")).fakeLocalHeader);
vi.mock("../log.js", async () => (await import("./testWorker.js")).fakeLog);

// llama.cpp says every layer went to the GPU, and its own buffer report says none did.
const NEVER_LANDED: Partial<BenchResult> = {
  offload: { main: { gpu_layers_loaded: 29, total_model_layers: 29 }, draft: null },
  modelBufferSizes: { main: { gpuMib: 0, cpuMib: 4_096, gpu_layers_exact: 0 }, draft: null },
};

let t: ReturnType<typeof testWorker>;
let job: JobControl;
beforeEach(() => {
  t = testWorker();
  job = new JobControl("job");
  calls.length = 0;
  bench = () => {};
});
afterEach(() => t.remove());

describe("a sweep", () => {
  it("runs every item in order and sends each one's rows", async () => {
    await executeBenchmarkJob(t.worker, job, benchmarkJob({}, { n_gpu_layers: [10, 29] }));

    expect(calls.map((c) => c.item.n_gpu_layers)).toEqual([10, 29]);
    expect(t.statuses()).toEqual(["0:done", "1:done"]);
    expect(t.ended[0].results).toHaveLength(2);
    expect(t.ended[0].results![0]).toMatchObject({ cpu_isa: "AVX2", ram_peak_mib: 1_000, vram_free_before_mib: 8_000 });
    expect(t.pushed).toEqual(["run"]);
    // Each item's full llama.cpp output stays on disk.
    expect(readdirSync(join(t.dir, "raw", "ok")).length).toBe(2);
  });

  it("one item failing leaves the rest to run", async () => {
    bench = (_input, call) =>
      call === 1 ? { code: 1, results: [], stderr: "ggml: failed to allocate buffer" } : undefined;
    await executeBenchmarkJob(t.worker, job, benchmarkJob({}, { n_gpu_layers: [10, 29] }));
    expect(t.statuses()).toEqual(["0:failed_oom", "1:done"]);
  });

  it("a stop ends the running item and starts none of the rest", async () => {
    bench = () => {
      job.requestStop();
      return { code: null, signal: "SIGKILL", results: [] };
    };
    await executeBenchmarkJob(t.worker, job, benchmarkJob({}, { n_gpu_layers: [10, 20, 29] }));
    expect(calls).toHaveLength(1);
    expect(t.statuses()).toEqual(["0:cancelled", "1:cancelled", "2:cancelled"]);
    expect(t.pushed).toEqual(["run"]);
  });

  it("a requeued job skips what an earlier attempt finished", async () => {
    await executeBenchmarkJob(t.worker, job, benchmarkJob({ completed_idx: [0] }, { n_gpu_layers: [10, 29] }));
    expect(t.statuses()).toEqual(["1:done"]);
  });

  it("refuses a build or a model file it does not have", async () => {
    await expect(executeBenchmarkJob(t.worker, job, benchmarkJob({ llama_cpp_build: "b2" }))).rejects.toThrow(
      "not installed"
    );
    t.worker.resolveModelPath = async () => join(t.dir, "gone.gguf");
    await expect(executeBenchmarkJob(t.worker, job, benchmarkJob())).rejects.toThrow("model file not found");
    expect(t.ended).toEqual([]);
  });

  it.each(["speed_run", "thread_sweep", "fill_curve"] as const)(
    "refuses a %s job that carries no spec",
    async (mode) => {
      await expect(executeBenchmarkJob(t.worker, job, benchmarkJob({ mode }))).rejects.toThrow("missing its");
    }
  );
});

describe("an offload that never reached the GPU", () => {
  it("is recorded with a warning by default", async () => {
    bench = () => NEVER_LANDED;
    await executeBenchmarkJob(t.worker, job, benchmarkJob());
    expect(calls).toHaveLength(1);
    expect(t.ended[0]).toMatchObject({ status: "done", error: expect.stringContaining("claimed offload 29/29") });
    expect(t.ended[0].results![0]).toMatchObject({ gpu_layers_loaded: 29, gpu_layers_resident_est: 0 });
  });

  // Qwen2.5-1.5B Q2_K, -ngl 10, Vulkan b13412: ten layers asked for, ten on the GPU.
  it("is not suspected of a small model whose layers all landed", async () => {
    bench = () => ({
      offload: { main: { gpu_layers_loaded: 10, total_model_layers: 29 }, draft: null },
      modelBufferSizes: { main: { gpuMib: 329.38, cpuMib: 382.95, gpu_layers_exact: 10 }, draft: null },
    });
    const small = benchmarkJob({}, { n_gpu_layers: [10] });
    await executeBenchmarkJob(t.worker, job, { ...small, model: { ...small.model, size_bytes: 752880160 } });
    expect(t.statuses()).toEqual(["0:done"]);
    expect(t.ended[0].error).toBeUndefined();
    expect(t.ended[0].results![0]).toMatchObject({ gpu_layers_loaded: 10, gpu_layers_resident_est: 10 });
  });

  it("is retried once, and a clean retry is all the server hears about", async () => {
    t.worker.vramDiscrepancyPolicy = () => "retry_once_then_fail";
    bench = (_input, call) => (call === 1 ? NEVER_LANDED : undefined);
    await executeBenchmarkJob(t.worker, job, benchmarkJob());
    expect(calls).toHaveLength(2);
    expect(t.statuses()).toEqual(["0:done"]);
    expect(t.ended[0].error).toBeUndefined();
  });

  it("once a retry reproduced it, later items of this job fail without a retry", async () => {
    t.worker.vramDiscrepancyPolicy = () => "retry_once_then_fail";
    bench = () => NEVER_LANDED;
    await executeBenchmarkJob(t.worker, job, benchmarkJob({}, { n_gpu_layers: [10, 29] }));
    expect(calls).toHaveLength(3);
    expect(t.statuses()).toEqual(["0:failed", "1:failed"]);

    // The next job starts without that verdict.
    calls.length = 0;
    await executeBenchmarkJob(t.worker, new JobControl("next"), benchmarkJob());
    expect(calls).toHaveLength(2);
  });

  it("follows a policy changed while the job runs", async () => {
    let policy: "warn" | "fail" = "warn";
    t.worker.vramDiscrepancyPolicy = () => policy;
    bench = () => NEVER_LANDED;
    const terminal = t.worker.safeItemTerminal;
    t.worker.safeItemTerminal = async (...args) => {
      await terminal(...args);
      policy = "fail";
    };
    await executeBenchmarkJob(t.worker, job, benchmarkJob({}, { n_gpu_layers: [10, 29] }));
    expect(t.statuses()).toEqual(["0:done", "1:failed"]);
  });
});

describe("a thread sweep", () => {
  const threads = (): Parameters<typeof benchmarkJob>[0] => ({
    mode: "thread_sweep",
    thread_sweep: {
      placement: { ngl: 12, ot: "blk\\.1\\.=CPU,blk\\.2\\.=CPU", ctk: "f16", ctv: "f16", fa: "on" },
      repeats: 2,
      items: [
        { role: "t", kind: "physical", label: "a", threads: 6, mask: null, strict: false },
        { role: "tb", kind: "physical", label: "b", threads: 12, mask: null, strict: false },
      ] as never,
    },
  });

  it("measures generation for -t and prompt processing for -tb, at the chosen placement", async () => {
    await executeBenchmarkJob(t.worker, job, benchmarkJob(threads()));
    expect(calls.map(({ item }) => [item.idx, item.threads, item.n_prompt > 0, item.n_gen > 0])).toEqual([
      [0, 6, false, true],
      [1, 12, true, false],
    ]);
    expect(calls.every((c) => c.item.n_gpu_layers === 12 && c.item.cache_type_k === "f16" && c.repeats === 2)).toBe(
      true
    );
    expect(calls[0].extraArgs!.join(" ")).toContain("blk\\.1\\.=CPU;blk\\.2\\.=CPU");
    expect(t.statuses()).toEqual(["0:done", "1:done"]);
  });

  it("a stop leaves the remaining candidates cancelled", async () => {
    bench = () => {
      job.requestStop();
      return { code: null, signal: "SIGKILL", results: [] };
    };
    await executeBenchmarkJob(t.worker, job, benchmarkJob(threads()));
    expect(calls).toHaveLength(1);
    expect(t.statuses()).toEqual(["0:cancelled", "1:cancelled"]);
  });
});
