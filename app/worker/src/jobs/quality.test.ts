import { createHash } from "node:crypto";
import { EventEmitter } from "node:events";
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { MeasureQualityJobPayload, QualityResultInput } from "../../../../shared/types.js";
import { JobControl } from "../jobControl.js";
import { executeMeasureQualityJob, parsePerplexity } from "./quality.js";
import { MODEL, testWorker } from "./testWorker.js";

let run: (proc: EventEmitter & { stdout: EventEmitter }) => void;
const spawned: string[][] = [];
vi.mock("node:child_process", async (original) => ({
  ...(await original<typeof import("node:child_process")>()),
  spawn: (_path: string, args: string[]) => {
    spawned.push(args);
    const proc = Object.assign(new EventEmitter(), {
      stdout: new EventEmitter(),
      stderr: new EventEmitter(),
      kill: () => proc.emit("close", null),
    });
    setImmediate(() => run(proc));
    return proc;
  },
}));
const posted: QualityResultInput[] = [];
vi.mock("../vps-client.js", () => ({
  postQualityResult: async (_u: string, _t: string, _r: string, report: QualityResultInput) => void posted.push(report),
}));
vi.mock("../binary-probe.js", () => ({ modelLoadArgs: async () => [], supportsFlag: async () => false }));
let benchPath = "";
vi.mock("../llama-builds.js", () => ({ getInstalledBuild: () => ({ tag: "b1", bench_path: benchPath }) }));
vi.mock("../local-header.js", async () => (await import("./testWorker.js")).fakeLocalHeader);
vi.mock("../log.js", async () => (await import("./testWorker.js")).fakeLog);

const CORPUS = "some text\n";
const HASH = `sha256:${createHash("sha256").update(CORPUS).digest("hex")}`;
const payload = (over: Partial<MeasureQualityJobPayload> = {}): MeasureQualityJobPayload => ({
  run_id: "run",
  model_id: "m",
  model: MODEL,
  ctxTokens: 512,
  kvPair: ["q8_0", "f16"],
  datasetHash: HASH,
  llama_cpp_build: "b1",
  llama_cpp_backend: "vulkan",
  ...over,
});

let t: ReturnType<typeof testWorker>;
let job: JobControl;
beforeEach(() => {
  t = testWorker();
  job = new JobControl("job");
  benchPath = join(t.dir, "llama-bench");
  writeFileSync(join(t.dir, "llama-perplexity"), "");
  mkdirSync(join(t.dir, "corpora"));
  writeFileSync(join(t.dir, "corpora", "other.txt"), "not this one");
  writeFileSync(join(t.dir, "corpora", "corpus.txt"), CORPUS);
  posted.length = spawned.length = 0;
  run = (proc) => {
    proc.stdout.emit("data", Buffer.from("Final estimate: PPL = 6.1234 +/- 0.02\n"));
    proc.emit("close", 0);
  };
});
afterEach(() => t.remove());

describe("a quality measurement", () => {
  it("runs the corpus whose hash was asked for and reports that hash with the number", async () => {
    await executeMeasureQualityJob(t.worker, job, payload());
    expect(spawned[0]).toContain(join(t.dir, "corpora", "corpus.txt"));
    expect(posted).toMatchObject([
      { ppl: 6.1234, dataset_hash: HASH, ctx_tokens: 512, cache_type_k: "q8_0", cache_type_v: "f16" },
    ]);
    expect(t.pushed).toEqual(["run"]);
  });

  it("starts nothing without that corpus", async () => {
    await expect(executeMeasureQualityJob(t.worker, job, payload({ datasetHash: "sha256:0" }))).rejects.toThrow(
      "no corpus"
    );
    expect(spawned).toEqual([]);
  });

  it("a stop cancels the item; any other death fails the job", async () => {
    run = () => job.requestStop();
    await executeMeasureQualityJob(t.worker, job, payload());
    expect(t.statuses()).toEqual(["0:cancelled"]);

    run = (proc) => proc.emit("close", 1);
    await expect(executeMeasureQualityJob(t.worker, new JobControl("next"), payload())).rejects.toThrow("exited 1");
    expect(posted).toEqual([]);
    expect(t.pushed).toEqual(["run", "run"]);
  });

  it("reads only a real, positive perplexity", () => {
    expect(parsePerplexity("[1]4.2,[2]5.0\nFinal estimate: PPL = 5.01 +/- 0.1")).toBe(5.01);
    expect(parsePerplexity("Final estimate: PPL = nan")).toBeNull();
    expect(parsePerplexity("[1]4.2")).toBeNull();
  });
});
