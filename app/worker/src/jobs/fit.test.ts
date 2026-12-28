import { readFileSync } from "node:fs";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { FitCheckJobPayload, FitCheckResult, FitMapJobPayload, ModelFitReport } from "../../../../shared/types.js";
import type { FitCallResult } from "../fitMap.js";
import { JobControl } from "../jobControl.js";
import { HttpError } from "../vps-client.js";
import { executeFitCheckJob } from "./fitCheck.js";
import { executeFitMapJob } from "./fitMap.js";
import { MODEL, testWorker } from "./testWorker.js";

// The jobs that only ask llama-fit-params, answered here from its recorded
// output: which questions they ask, and that no answer is lost on the way.
const fixture = (name: string): FitCallResult => {
  const dir = join(__dirname, "..", "..", "..", "..", "shared", "__fixtures__", "fit");
  return {
    stdout: readFileSync(join(dir, `${name}.stdout`), "utf8"),
    log: readFileSync(join(dir, `${name}.log`), "utf8"),
    code: 0,
    timedOut: false,
    ms: 1,
  };
};
const NO_ANSWER: FitCallResult = { stdout: "", log: "", code: 1, timedOut: false, ms: 1 };

let answer: (args: string[], call: number) => FitCallResult;
const calls: string[][] = [];
vi.mock("../fitMap.js", async (original) => ({
  ...(await original<typeof import("../fitMap.js")>()),
  makeFitCaller: () => async (args: string[]) => {
    calls.push(args);
    return answer(args, calls.length);
  },
}));
let hasFitTarget = true;
vi.mock("../binary-probe.js", () => ({
  supportsFlag: async () => hasFitTarget,
  modelLoadArgs: async () => [],
  readListDevices: async () => [{ name: "Vulkan0", description: "GPU", totalMib: 8_192, freeMib: 8_000 }],
}));
const checks: FitCheckResult[] = [];
const fits: ModelFitReport[] = [];
/** Points the server took, and every attempt to send one. */
const points: string[] = [];
const sent: string[] = [];
let refusePoints: Error[] = [];
vi.mock("../vps-client.js", async (original) => ({
  ...(await original<typeof import("../vps-client.js")>()),
  postFitChecks: async (_u: string, _t: string, body: { results: FitCheckResult[] }) =>
    void checks.push(...body.results),
  postModelFit: async (_u: string, _t: string, body: { results: ModelFitReport[] }) => void fits.push(...body.results),
  postFitPoints: async (_u: string, _t: string, _r: string, body: { points: { ctx: number; fa: string }[] }) => {
    const batch = body.points.map((p) => `${p.ctx} fa ${p.fa}`);
    sent.push(...batch);
    const refusal = refusePoints.shift();
    if (refusal) throw refusal;
    points.push(...batch);
  },
  postKvSupport: async () => {},
}));
vi.mock("../sampler.js", async () => (await import("./testWorker.js")).fakeSampler);
vi.mock("../llama-builds.js", async () => (await import("./testWorker.js")).fakeBuilds);
vi.mock("../log.js", async () => (await import("./testWorker.js")).fakeLog);

let t: ReturnType<typeof testWorker>;
let job: JobControl;
let cleaned: number;
beforeEach(() => {
  cleaned = 0;
  t = testWorker({
    modelPathOrHeader: async () => ({
      path: "m.gguf",
      source: "header",
      fetchedBytes: 5,
      cleanup: async () => void cleaned++,
    }),
  });
  job = new JobControl("job");
  answer = () => fixture("hybrid27b-partial");
  hasFitTarget = true;
  refusePoints = [];
  calls.length = checks.length = fits.length = points.length = sent.length = 0;
});
afterEach(() => t.remove());

const ALL_POINTS = [4_096, 8_192, 16_384].flatMap((ctx) => [`${ctx} fa on`, `${ctx} fa off`]).sort();
const askedCtx = (args: string[]) => (args.includes("-c") ? Number(args[args.indexOf("-c") + 1]) : null);

describe("a fit map", () => {
  const map = (ctx_stops = [4_096, 8_192, 16_384]): FitMapJobPayload => ({
    run_id: "run",
    model: MODEL,
    llama_cpp_build: "b1",
    llama_cpp_backend: "vulkan",
    spec: { margin_mib: 1024, ctx_stops, machine: "dgpu", kv_detect: false, kv_fit: false },
  });

  it("sends every point, removes the header stand-in and pushes the log", async () => {
    await executeFitMapJob(t.worker, job, map());
    expect([...points].sort()).toEqual(ALL_POINTS);
    expect(t.statuses()).toEqual(["0:done"]);
    expect([cleaned, t.pushed]).toEqual([1, ["run"]]);
  });

  it("sends points again after an outage, and drops only what the server refuses for good", async () => {
    refusePoints = [new HttpError(503, "down")];
    await executeFitMapJob(t.worker, job, map());
    expect([...points].sort()).toEqual(ALL_POINTS);

    expect(sent.length).toBeGreaterThan(points.length);

    points.length = sent.length = 0;
    refusePoints = [new HttpError(409, "not this one")];
    await executeFitMapJob(t.worker, job, map());
    expect([...sent].sort()).toEqual(ALL_POINTS);
    expect(points.length).toBeLessThan(sent.length);
    expect(t.statuses()).toEqual(["0:done", "0:done"]);
  });

  it("no usable answer at all is a failure", async () => {
    answer = () => NO_ANSWER;
    await executeFitMapJob(t.worker, job, map());
    expect(t.ended).toMatchObject([{ idx: 0, status: "failed", error: expect.stringContaining("no usable answer") }]);
  });

  it("a stop ends it as cancelled", async () => {
    answer = () => {
      job.requestStop();
      return NO_ANSWER;
    };
    await executeFitMapJob(t.worker, job, map());
    expect(calls).toHaveLength(1);
    expect(t.statuses()).toEqual(["0:cancelled"]);
    expect(cleaned).toBe(1);
  });

  it("says so when the build is too old for it", async () => {
    hasFitTarget = false;
    await executeFitMapJob(t.worker, job, map());
    expect(t.statuses()).toEqual(["0:failed_unsupported"]);
    expect(calls).toEqual([]);
  });
});

describe("a fit check", () => {
  const check = (over: Partial<FitCheckJobPayload> = {}): FitCheckJobPayload => ({
    ctx: 32_768,
    margin_mib: 1024,
    llama_cpp_build: "b1",
    llama_cpp_backend: "vulkan",
    models: [
      { ...MODEL, id: "a" },
      { ...MODEL, id: "b" },
    ],
    ...over,
  });

  it("answers for every model, one that cannot be prepared included", async () => {
    const prepare = t.worker.modelPathOrHeader;
    t.worker.modelPathOrHeader = async (model, slot) => {
      if (model.id === "a") throw new Error("no header");
      return prepare(model, slot);
    };
    await executeFitCheckJob(t.worker, job, check());
    expect(checks).toMatchObject([
      { model_id: "a", point: null, error: "no header" },
      { model_id: "b", source: "header", error: null, fetched_bytes: 5, point: { ctx: 32_768 } },
    ]);
    expect(cleaned).toBe(1);
  });

  it("measures nothing while a served model holds the GPU", async () => {
    t.worker.daemonHoldsGpu = () => true;
    await executeFitCheckJob(t.worker, job, check());
    await executeFitCheckJob(t.worker, job, check({ target_keys: ["ka", "kb"] }));
    expect(calls).toEqual([]);
    expect([...checks, ...fits].map((r) => r.error)).toEqual(
      Array(4).fill(expect.stringContaining("Unload it on the Serve page"))
    );
  });

  it("a stop leaves the models after it unasked", async () => {
    answer = () => {
      job.requestStop();
      return fixture("hybrid27b-partial");
    };
    await executeFitCheckJob(t.worker, job, check());
    expect(calls).toHaveLength(1);
  });

  it("\"Will it fit?\" answers under each target's own key, with the machine's memory", async () => {
    await executeFitCheckJob(t.worker, job, check({ target_keys: ["ka", "kb"] }));
    expect(fits.map((f) => f.target_key)).toEqual(["ka", "kb"]);
    expect(fits[0].memory).toMatchObject({
      devices: [{ name: "Vulkan0", free_mib: 8_000 }],
      ram_available_mib: 16_000,
      unified: false,
    });
    expect(checks).toEqual([]);
  });

  it("asks again at the trained context when that is smaller than the one asked for", async () => {
    // The recorded answer names the model's trained context; ask for more than that.
    const { parseFitOutput } = await import("../../../../shared/fitParams.js");
    const recorded = fixture("hybrid27b-partial");
    const trained = parseFitOutput(recorded.stdout, recorded.log).nCtxTrain!;
    expect(trained).toBeGreaterThan(0);
    await executeFitCheckJob(t.worker, job, check({ models: [MODEL], target_keys: ["k"], ctx: trained * 2 }));
    expect(calls.slice(0, 2).map(askedCtx)).toEqual([trained * 2, trained]);
    expect(fits[0]).toMatchObject({ ctx: trained * 2, point: { ctx: trained } });
  });
});
