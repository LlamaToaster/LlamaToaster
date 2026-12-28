import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, readFileSync, readdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { METHOD_VERSION, type MeasureQualityJobPayload, type QualityResultInput } from "../../../../shared/types.js";
import { modelLoadArgs } from "../binary-probe.js";
import { JobControl } from "../jobControl.js";
import { getInstalledBuild } from "../llama-builds.js";
import { testLoadArgs } from "../loadPlan.js";
import { applyLocalHeader } from "../local-header.js";
import { log, setRunLogFile } from "../log.js";
import { captureFreeMemoryBaseline } from "../sampler.js";
import { postQualityResult } from "../vps-client.js";
import type { WorkerServices } from "./services.js";

// Quality as a LABELED SYNTHETIC PROXY, never a
// score and never inside a ranking argmax. A perplexity number without its
// corpus hash is meaningless, so the hash rides the payload and the row.
export async function executeMeasureQualityJob(
  worker: WorkerServices,
  job: JobControl,
  payload: MeasureQualityJobPayload
): Promise<void> {
  const modelPath = await worker.resolveModelPath(payload.model);
  if (!existsSync(modelPath)) throw new Error(`model file not found at ${modelPath}`);
  // This machine's own read of the file beats the server's shared copy.
  payload.model = await applyLocalHeader(payload.model, modelPath);
  const resolvedBuild = getInstalledBuild(worker.buildsDir, payload.llama_cpp_build);
  if (!resolvedBuild) throw new Error(`build ${payload.llama_cpp_build} is not installed on this worker`);
  const perplexityPath = derivePerplexityPath(resolvedBuild.bench_path);
  if (!perplexityPath || !existsSync(perplexityPath)) {
    throw new Error("this build ships no llama-perplexity binary, so quality cannot be measured with it");
  }
  const datasetPath = resolveQualityDatasetPath(worker.modelDir, payload.datasetHash);
  if (!datasetPath) {
    throw new Error(`no corpus on this machine matches ${payload.datasetHash}`);
  }

  const label = `quality ${payload.run_id}`;
  setRunLogFile(worker.runLogFilePath(payload.run_id));
  try {
    const args = [
      "-m",
      modelPath,
      "-f",
      datasetPath,
      "-c",
      String(payload.ctxTokens),
      "-ctk",
      payload.kvPair[0],
      "-ctv",
      payload.kvPair[1],
    ];
    if (payload.main_gpu != null) args.push("-sm", "none", "-mg", String(payload.main_gpu));
    // Same probe pattern as the bench/server paths -- reads the model into
    // RAM and keeps it locked for the run's duration instead of left swappable.
    args.push(...(await modelLoadArgs(perplexityPath)));
    const load = await testLoadArgs({
      binaryPath: perplexityPath,
      modelPath,
      item: { n_gpu_layers: -1, n_cpu_moe: 0, cache_type_k: payload.kvPair[0], cache_type_v: payload.kvPair[1] },
      ctx: payload.ctxTokens,
      backend: payload.llama_cpp_backend,
      hardware: worker.hardware,
      before: () => captureFreeMemoryBaseline(payload.llama_cpp_backend),
    });
    args.push(...load.args);
    log.info(`${label}: llama-perplexity ${args.join(" ")}`);
    const output = await runPerplexity(job, perplexityPath, args);
    const ppl = parsePerplexity(output);
    if (ppl == null) {
      throw new Error("llama-perplexity produced no parseable PPL value");
    }
    const report: QualityResultInput = {
      ppl,
      dataset_hash: payload.datasetHash,
      ctx_tokens: payload.ctxTokens,
      cache_type_k: payload.kvPair[0],
      cache_type_v: payload.kvPair[1],
      method_version: METHOD_VERSION,
    };
    await worker.withAuth((token) => postQualityResult(worker.url, token, payload.run_id, report));
    log.info(`${label}: ppl=${ppl.toFixed(4)} against ${payload.datasetHash}`);
  } catch (err) {
    if (!job.stopped) throw err;
    log.info(`${label}: stopped by user`);
    await worker.safeItemTerminal(payload.run_id, 0, { status: "cancelled", error: "cancelled by user" });
  } finally {
    setRunLogFile(null);
    await worker.pushTestLogIfPresent(payload.run_id);
  }
}

// llama-perplexity lives beside llama-bench in every release layout, same
// derivation as process/activeBuild.ts's deriveServerPath.
function derivePerplexityPath(benchPath: string): string | null {
  const name = benchPath.endsWith(".exe") ? "llama-perplexity.exe" : "llama-perplexity";
  const dir = dirname(benchPath);
  return join(dir, name);
}

function resolveQualityDatasetPath(modelDir: string, datasetHash: string): string | null {
  const dir = join(modelDir, "corpora");
  if (!existsSync(dir)) return null;
  for (const entry of readdirSync(dir)) {
    const full = join(dir, entry);
    try {
      const digest = createHash("sha256").update(readFileSync(full)).digest("hex");
      if (`sha256:${digest}` === datasetHash) return full;
    } catch {
      continue;
    }
  }
  return null;
}

function runPerplexity(job: JobControl, path: string, args: string[]): Promise<string> {
  return new Promise((resolvePromise, rejectPromise) => {
    const proc = spawn(path, args, { stdio: ["ignore", "pipe", "pipe"], windowsHide: true });
    job.attach(proc);
    let output = "";
    proc.stdout?.on("data", (chunk: Buffer) => {
      output += chunk.toString();
    });
    proc.stderr?.on("data", (chunk: Buffer) => {
      output += chunk.toString();
    });
    proc.on("error", rejectPromise);
    proc.on("close", (code) => {
      job.detach();
      if (code === 0) resolvePromise(output);
      else rejectPromise(new Error(`llama-perplexity exited ${code}`));
    });
  });
}

// llama-perplexity prints "Final estimate: PPL = 6.1234 +/- 0.02".
export function parsePerplexity(output: string): number | null {
  const match = /Final estimate:\s*PPL\s*=\s*([0-9.]+)/i.exec(output);
  if (!match) return null;
  const value = Number(match[1]);
  return Number.isFinite(value) && value > 0 ? value : null;
}
