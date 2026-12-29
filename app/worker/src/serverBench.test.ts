// runServerBench end to end against a stand-in for llama-server: spawn() is
// pointed at a small Node HTTP server that answers the endpoints the bench
// uses (/health, /tokenize, /completion, /metrics) and prints the load lines
// llama-server prints. FAKE_LLAMA_MODE picks how it behaves.
import type { SpawnOptions } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, afterEach, beforeAll, describe, expect, it, vi } from "vitest";
import type { SweepItem } from "../../../shared/sweep.js";
import type { BenchLogger } from "./bench.js";

const fake = vi.hoisted(() => ({ script: "" }));

vi.mock("node:child_process", async (importOriginal) => {
  const actual = await importOriginal<typeof import("node:child_process")>();
  return {
    ...actual,
    spawn: (_cmd: string, args: readonly string[], opts: SpawnOptions) =>
      actual.spawn(process.execPath, [fake.script, ...args], opts),
  };
});

const { runServerBench } = await import("./serverBench.js");

// Speeds the stand-in reports: 1,000 tok/s prompt processing, 50 tok/s generation.
const FAKE_SERVER = `
import { createServer } from "node:http";
const port = Number(process.argv[process.argv.indexOf("--port") + 1]);
const mode = process.env.FAKE_LLAMA_MODE ?? "ok";
process.stderr.write("load_tensors: offloaded 33/33 layers to GPU\\n");
if (mode === "die") process.exit(3);
let completions = 0;
const server = createServer((req, res) => {
  let body = "";
  req.on("data", (d) => (body += d));
  req.on("end", () => {
    const send = (status, data, type = "application/json") => {
      res.writeHead(status, { "content-type": type });
      res.end(type === "application/json" ? JSON.stringify(data) : data);
    };
    if (req.url === "/health") return send(200, { status: "ok" });
    if (req.url === "/tokenize") {
      const { content } = JSON.parse(body);
      return send(200, { tokens: Array.from({ length: Math.ceil(content.length / 4) }, (_, i) => 100 + i) });
    }
    if (req.url === "/metrics") {
      return send(200, "llamacpp:spec_decode_num_draft_tokens_total 100\\nllamacpp:spec_decode_num_accepted_tokens_total 60\\n", "text/plain");
    }
    if (req.url === "/completion") {
      completions++;
      if (mode === "parse-bug" && completions === 2) {
        return send(500, { error: { message: "The model produced output that does not match the expected Content-only format" } });
      }
      if (mode === "error" && completions >= 2) return send(500, { error: { message: "kv cache full" } });
      const { prompt, n_predict } = JSON.parse(body);
      const promptMs = (prompt.length / 1000) * 1000;
      const predictedMs = (n_predict / 50) * 1000;
      return send(200, {
        tokens_predicted: n_predict,
        timings: {
          prompt_n: prompt.length, prompt_ms: promptMs, prompt_per_second: 1000,
          predicted_n: n_predict, predicted_ms: predictedMs, predicted_per_second: 50,
        },
      });
    }
    send(404, { error: "not found" });
  });
});
server.listen(port, "127.0.0.1");
process.on("SIGTERM", () => process.exit(0));
`;

const item: SweepItem = {
  idx: 0,
  n_prompt: 512,
  n_gen: 64,
  n_depth: 0,
  concurrency: 1,
  threads: 4,
  n_gpu_layers: 99,
  batch_size: 512,
  ubatch_size: 512,
  cache_type_k: "f16",
  cache_type_v: "f16",
  flash_attn: "on",
  mtp: "on",
  n_gpu_layers_draft: 99,
  n_cpu_moe: 0,
};

let dir: string;

beforeAll(() => {
  dir = mkdtempSync(join(tmpdir(), "llamatoaster-serverbench-"));
  fake.script = join(dir, "fake-llama-server.mjs");
  writeFileSync(fake.script, FAKE_SERVER);
});

afterAll(() => rmSync(dir, { recursive: true, force: true }));

afterEach(() => vi.unstubAllEnvs());

async function freePort(): Promise<number> {
  const probe = createServer();
  await new Promise<void>((r) => probe.listen(0, "127.0.0.1", r));
  const { port } = probe.address() as { port: number };
  await new Promise<void>((r) => probe.close(() => r()));
  return port;
}

async function run(mode: string, store = join(dir, `offsets-${mode}.json`)) {
  vi.stubEnv("FAKE_LLAMA_MODE", mode);
  const phases: string[] = [];
  const warnings: string[] = [];
  const log: BenchLogger = { info: () => {}, debug: () => {}, warn: (m) => warnings.push(String(m)) };
  const result = await runServerBench({
    modelPath: "/models/main.gguf",
    mtpModelPath: "/models/draft.gguf",
    item,
    repeats: 2,
    llamaServerPath: "llama-server",
    port: await freePort(),
    offsetStorePath: store,
    onProgress: (phase) => phases.push(phase),
    log,
  });
  return { result, phases, warnings, store };
}

describe("runServerBench", () => {
  it("reports pp and tg from every repeat, with the draft model's counters", async () => {
    const { result, phases } = await run("ok");
    expect(result.code).toBe(0);
    expect(result.timedOut).toBe(false);
    const pp = result.results.find((r) => r.test_type === "pp")!;
    const tg = result.results.find((r) => r.test_type === "tg")!;
    expect(pp).toMatchObject({ n_prompt: 512, sample_count: 2, avg_tps: 1000, repeats_requested: 2 });
    expect(tg).toMatchObject({ n_gen: 64, sample_count: 2, avg_tps: 50, spec_drafted: 100, spec_accepted: 60 });
    expect(result.offload?.main).toEqual({ gpu_layers_loaded: 33, total_model_layers: 33 });
    expect(phases[0]).toBe("loading");
    expect(phases).toContain("processing");
    expect(phases).toContain("generating");
  }, 20_000);

  it("retries the upstream parser failure with the next prompt offset and remembers the one that worked", async () => {
    const { result, warnings, store } = await run("parse-bug");
    expect(result.code).toBe(0);
    expect(result.results.find((r) => r.test_type === "tg")).toMatchObject({ sample_count: 2 });
    expect(warnings.some((w) => w.includes("ggml-org/llama.cpp#25072"))).toBe(true);
    expect(JSON.parse(readFileSync(store, "utf8"))).toEqual({ "/models/main.gguf::/models/draft.gguf": 137 });
  }, 20_000);

  it("gives no results when the server exits before it is ready", async () => {
    const { result } = await run("die");
    expect(result.results).toEqual([]);
    expect(result.code).toBe(3);
    expect(result.stderr).toMatch(/exited before becoming ready/);
  }, 20_000);

  it("fails the item on any other server error, and stops the server", async () => {
    const { result } = await run("error");
    expect(result.results).toEqual([]);
    expect(result.stderr).toMatch(/\/completion failed: 500 .*kv cache full/);
  }, 20_000);
});
