import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, beforeEach, describe, expect, it, vi } from "vitest";
import type { ProbeDedupPoint } from "../../../shared/api-v8.js";
import type { SpillAnchor } from "../../../shared/gpuSpill.js";
import type { ProbeResultInput, TestProbeJobPayload } from "../../../shared/types.js";
import { JobControl } from "../jobControl.js";
import type { ProbeAttemptOutcome } from "../runtimeBench.js";
import { executeRunProbeJob } from "./probe.js";
import type { WorkerServices } from "./services.js";

// The search loop with no GPU and no server: everything it measures with is
// replaced, so what is left is which loads it asks for and what it reports.
const reports: ProbeResultInput[] = [];
let dedup: ProbeDedupPoint[] = [];
vi.mock("../vps-client.js", () => ({
  getProbeDedup: async () => dedup,
  postProbeResult: async (_url: string, _token: string, _runId: string, report: ProbeResultInput) => {
    reports.push(report);
  },
}));
vi.mock("../sampler.js", () => ({
  MemorySampler: class {},
  captureFreeMemoryBaseline: async () => ({ vram_free_before_mib: 8_000, ram_free_before_mib: 16_000 }),
}));
vi.mock("../binary-probe.js", () => ({ readListDevices: async () => [], usedListedDevices: () => [] }));
vi.mock("../llama-builds.js", () => ({
  getInstalledBuild: (_dir: string, tag: string) => ({ tag, server_path: "llama-server", bench_path: "llama-bench" }),
}));
vi.mock("../local-header.js", () => ({ applyLocalHeader: async (model: unknown) => model }));
vi.mock("../log.js", () => ({ log: { info() {}, warn() {}, error() {}, debug() {} }, setRunLogFile() {} }));

const dir = mkdtempSync(join(tmpdir(), "llamatoaster-probe-test-"));
const modelPath = join(dir, "model.gguf");
writeFileSync(modelPath, "");
afterAll(() => rmSync(dir, { recursive: true, force: true }));

let maxLoads = 40;
const ticks: number[] = [];
const pushed: string[] = [];
const worker: WorkerServices = {
  url: "http://server",
  buildsDir: dir,
  serverPort: 1,
  probeMaxLoads: () => maxLoads,
  resolveModelPath: async () => modelPath,
  runLogFilePath: (id) => join(dir, `${id}.log`),
  withAuth: (call) => call("token"),
  sendTick: () => {},
  sendProbeAttemptTick: (_run, seq) => void ticks.push(seq),
  safeItemTerminal: async () => {},
  updateJobReport: () => {},
  pushTestLogIfPresent: async (id) => void pushed.push(id),
};

beforeEach(() => {
  reports.length = 0;
  ticks.length = 0;
  pushed.length = 0;
  dedup = [];
  maxLoads = 40;
});

const payload = (over: Partial<TestProbeJobPayload> = {}): TestProbeJobPayload =>
  ({
    run_id: "run",
    model_id: "m",
    model: { id: "m", size_bytes: 4 * 2 ** 30, metadata: { n_layer: 28 } },
    candidateCtx: 8_192,
    placement: { ngl: 29, slots: 1 },
    kvPair: ["f16", "f16"],
    llama_cpp_build: "b1",
    llama_cpp_backend: "vulkan",
    mode: "keep_context",
    ...over,
  }) as TestProbeJobPayload;

const ANCHOR = { claimMib: 100, contextMib: 10, ready: null, work: null } as SpillAnchor;

type Load = NonNullable<Parameters<typeof executeRunProbeJob>[3]>;
/** A machine whose GPU holds `fits` layers: more than that spills. */
function machine(fits: number, onLoad: (n: number) => Partial<ProbeAttemptOutcome> | void = () => {}) {
  const loads: { ctx: number; ngl: number }[] = [];
  const load: Load = async (_worker, _job, input) => {
    loads.push({ ctx: input.candidateCtx, ngl: input.ngl });
    const ok = input.ngl <= fits;
    return {
      candidateCtx: input.candidateCtx,
      ngl: input.ngl,
      ok,
      oom: false,
      spill: !ok,
      vramPeakMib: 5_000,
      gpuInSystemRamMib: ok ? 0 : 500,
      gpuBuffersMib: input.ngl * 100,
      genTps: 20,
      generated: true,
      loadKind: "full",
      spillAnchor: input.anchorRole ? ANCHOR : undefined,
      error: ok ? undefined : "spilled",
      ...onLoad(loads.length),
    } as ProbeAttemptOutcome;
  };
  return { loads, load };
}

describe("executeRunProbeJob", () => {
  it("reports the most layers that load without spilling", async () => {
    const { loads, load } = machine(17);
    await executeRunProbeJob(worker, new JobControl("j"), payload(), load);
    expect(reports).toHaveLength(1);
    expect(reports[0]).toMatchObject({ status: "verified", verified_ctx_tokens: 8_192, verified_ngl: 17 });
    // Every load is reported live, in order, and again in the final report.
    expect(ticks).toEqual(loads.map((_, i) => i));
    expect(reports[0].attempts).toHaveLength(loads.length);
    expect(pushed).toEqual(["run"]);
  });

  it("a stop during a load discards it and ends the search as stopped", async () => {
    const job = new JobControl("j");
    const { loads, load } = machine(17, (n) => {
      if (n === 2) job.requestStop();
      return n === 2 ? { ok: false, oom: true, error: "killed" } : undefined;
    });
    await executeRunProbeJob(worker, job, payload(), load);
    expect(loads).toHaveLength(2);
    expect(reports[0].attempts).toHaveLength(1);
    expect(reports[0].status).toBe("stopped");
    expect(reports[0].attempts!.some((a) => a.oom)).toBe(false);
  });

  it("a job stopped before its first load loads nothing", async () => {
    const job = new JobControl("j");
    job.requestStop();
    const { loads, load } = machine(17);
    await executeRunProbeJob(worker, job, payload(), load);
    expect(loads).toHaveLength(0);
    expect(reports[0]).toMatchObject({ status: "stopped", verified_ctx_tokens: null });
  });

  it("a failure no placement can fix ends the search at once", async () => {
    const { loads, load } = machine(17, () => ({ ok: false, fatal: true, loadKind: "error", error: "bad output" }));
    await executeRunProbeJob(worker, new JobControl("j"), payload(), load);
    expect(loads).toHaveLength(1);
    expect(reports[0]).toMatchObject({ status: "failed_unsupported", error: "bad output" });
  });

  it("says out of memory when that is why nothing loaded", async () => {
    const { load } = machine(-1, () => ({ ok: false, oom: true, gpuInSystemRamMib: null, error: "out of memory" }));
    await executeRunProbeJob(worker, new JobControl("j"), payload(), load);
    expect(reports[0]).toMatchObject({ status: "failed_oom", verified_ctx_tokens: null });
  });

  it("stops at the operator's load cap, read live", async () => {
    maxLoads = 6;
    const { loads, load } = machine(17, (n) => {
      if (n === 2) maxLoads = 3;
    });
    await executeRunProbeJob(worker, new JobControl("j"), payload(), load);
    expect(loads).toHaveLength(3);
  });

  it("reuses a point a batch sibling measured instead of loading it again", async () => {
    const plain = machine(17);
    await executeRunProbeJob(worker, new JobControl("j"), payload(), plain.load);
    const repeats = (l: { ctx: number; ngl: number }) => plain.loads.filter((x) => x.ctx === l.ctx && x.ngl === l.ngl).length;
    const target = plain.loads.find((l) => l.ctx === 8_192 && l.ngl > 17 && repeats(l) === 1)!;
    reports.length = 0;
    dedup = [
      {
        source_run_id: "sibling",
        candidate_ctx: target.ctx,
        ngl: target.ngl,
        ok: false,
        oom: false,
        spill: true,
        gpu_in_system_ram_mib: 500,
        gpu_buffers_mib: target.ngl * 100,
        load_kind: "full",
        gen_tps: 20,
      } as ProbeDedupPoint,
    ];
    const again = machine(17);
    await executeRunProbeJob(worker, new JobControl("j"), payload(), again.load);
    expect(again.loads).not.toContainEqual(target);
    expect(again.loads.length).toBe(plain.loads.length - 1);
    expect(reports[0]).toMatchObject({ status: "verified", verified_ngl: 17 });
    expect(reports[0].attempts!.filter((a) => a.reused_from_run_id === "sibling")).toHaveLength(1);
  });

  it("refuses a mode this worker does not run", async () => {
    const { loads, load } = machine(17);
    const old = payload({ mode: "max_gpu" as TestProbeJobPayload["mode"] });
    await expect(executeRunProbeJob(worker, new JobControl("j"), old, load)).rejects.toThrow(/unsupported context test mode "max_gpu"/);
    expect(loads).toHaveLength(0);
  });

  it("fails before loading when the model file is gone", async () => {
    const gone = { ...worker, resolveModelPath: async () => join(dir, "gone.gguf") };
    await expect(executeRunProbeJob(gone, new JobControl("j"), payload(), machine(17).load)).rejects.toThrow(/model file not found/);
    expect(reports).toHaveLength(0);
  });
});
