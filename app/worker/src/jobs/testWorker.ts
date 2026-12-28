import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type {
  ActiveJobReport,
  BenchmarkJob,
  IngestResultInput,
  TestItemTerminalInput,
} from "../../../../shared/types.js";
import type { FreeMemoryBaseline, SampleStats } from "../sampler.js";
import type { WorkerServices } from "./services.js";

/** For the job tests: a worker process that records what a job sends instead of sending it. */
export function testWorker(over: Partial<WorkerServices> = {}) {
  const dir = mkdtempSync(join(tmpdir(), "llamatoaster-job-test-"));
  const modelPath = join(dir, "model.gguf");
  writeFileSync(modelPath, "");
  const ended: (TestItemTerminalInput & { idx: number })[] = [];
  const jobReports: Partial<ActiveJobReport>[] = [];
  const pushed: string[] = [];
  const worker: WorkerServices = {
    url: "http://server",
    machineId: "machine",
    workerName: "test",
    hardware: {
      platform: "linux",
      arch: "x64",
      cpu: { manufacturer: "", brand: "" },
      gpu: [],
    } as unknown as WorkerServices["hardware"],
    buildsDir: dir,
    modelDir: dir,
    rawJsonDir: join(dir, "raw"),
    benchTimeoutMs: undefined,
    serverPort: 1,
    probeMaxLoads: () => 40,
    vramDiscrepancyPolicy: () => "warn",
    daemonHoldsGpu: () => false,
    readCpuIsa: async () => "AVX2",
    resolveModelPath: async () => modelPath,
    modelPathOrHeader: async () => ({ path: modelPath, source: "local", fetchedBytes: 0, cleanup: async () => {} }),
    runLogFilePath: (id) => join(dir, `${id}.log`),
    withAuth: (call) => call("token"),
    sendTick: () => {},
    sendProbeAttemptTick: () => {},
    safeItemTerminal: async (_run, idx, body) => void ended.push({ idx, ...body }),
    keepSpillBaseline: () => {},
    updateJobReport: (report) => void jobReports.push(report),
    pushTestLogIfPresent: async (id) => void pushed.push(id),
    ...over,
  };
  return {
    worker,
    dir,
    modelPath,
    /** Every item outcome reported, in order. */
    ended,
    jobReports,
    /** Runs whose log was sent. */
    pushed,
    statuses: () => ended.map((e) => `${e.idx}:${e.status}`),
    remove: () => rmSync(dir, { recursive: true, force: true }),
  };
}

export const MODEL = {
  id: "m",
  filename: "model.gguf",
  source: "local",
  size_bytes: 4 * 2 ** 30,
  metadata: { n_layer: 28 },
} as unknown as BenchmarkJob["model"];

export function benchmarkJob(
  over: Partial<BenchmarkJob> = {},
  sweep: Partial<BenchmarkJob["sweep"]> = {}
): BenchmarkJob {
  return {
    run_id: "run",
    model: MODEL,
    llama_cpp_build: "b1",
    llama_cpp_backend: "vulkan",
    sweep: {
      n_prompt: [512],
      n_gen: [128],
      threads: [6],
      n_gpu_layers: [29],
      batch_size: [2048],
      ubatch_size: [512],
      cache_type_k: ["q8_0"],
      cache_type_v: ["f16"],
      flash_attn: ["on"],
      mtp: ["off"],
      n_gpu_layers_draft: [0],
      n_cpu_moe: [0],
      repeats: 3,
      ...sweep,
    },
    ...over,
  };
}

export const row = (test_type: "pp" | "tg", avg_tps = 100) =>
  ({
    test_type,
    avg_tps,
    stddev_tps: 1,
    n_prompt: 512,
    n_gen: 128,
    cache_type_k: "q8_0",
    cache_type_v: "f16",
    flash_attn: "on",
  }) as IngestResultInput;

// --- module fakes, for vi.mock factories -------------------------------------

const NO_STATS = { ram_peak_mib: 1_000, vram_peak_mib: 5_000, ram_avg_mib: 900, vram_avg_mib: 4_000 } as SampleStats;
const BASELINE = { ram_free_before_mib: 16_000, vram_free_before_mib: 8_000 } as FreeMemoryBaseline;

export const fakeSampler = {
  MemorySampler: class {
    current = { ram_mib: 1, vram_mib: 1 };
    start() {}
    stop() {
      return NO_STATS;
    }
    async pauseVram() {}
    pauseVramNow() {}
    resumeVram() {}
    openSensorWindow() {}
    async readAfterTimedWork() {}
  },
  captureFreeMemoryBaseline: async () => BASELINE,
  readSystemRamMib: async () => ({ availableMib: 16_000, totalMib: 32_000 }),
};

export const fakeBuilds = {
  getInstalledBuild: (_dir: string, tag: string) =>
    tag === "b1"
      ? {
          tag,
          asset_name: "a",
          server_path: "llama-server",
          bench_path: "llama-bench",
          fit_params_path: "llama-fit-params",
        }
      : null,
};

export const fakeLocalHeader = { applyLocalHeader: async (model: unknown) => model };

export const fakeLog = { log: { info() {}, warn() {}, error() {}, debug() {} }, setRunLogFile() {} };
