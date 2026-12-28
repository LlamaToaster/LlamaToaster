import { existsSync } from "node:fs";
import {
  threadSweepBenchArgs,
  THREAD_PP_TOKENS,
  THREAD_TG_TOKENS,
  type ThreadSweepSpec,
} from "../../../../shared/speedRun.js";
import { expandSweep, type SweepItem } from "../../../../shared/sweep.js";
import type { BenchmarkJob } from "../../../../shared/types.js";
import { JobControl } from "../jobControl.js";
import { getInstalledBuild } from "../llama-builds.js";
import { applyLocalHeader } from "../local-header.js";
import { log, setRunLogFile } from "../log.js";
import type { WorkerServices } from "./services.js";
import { runSweepItem } from "./sweepItem.js";

// Step T: the chosen placement measured with llama-bench per thread
// candidate -- "t" items are generation-only (-p 0 -n 128), "tb" items
// prompt-only (-p 512 -n 0), where llama-bench's -t is the batch thread count.
// One process per candidate with its own affinity mask.
export async function executeThreadSweepJob(
  worker: WorkerServices,
  job: JobControl,
  payload: BenchmarkJob,
  spec: ThreadSweepSpec
): Promise<void> {
  const modelPath = await worker.resolveModelPath(payload.model);
  if (!existsSync(modelPath)) throw new Error(`model file not found at ${modelPath}`);
  payload.model = await applyLocalHeader(payload.model, modelPath);
  const resolvedBuild = getInstalledBuild(worker.buildsDir, payload.llama_cpp_build);
  if (!resolvedBuild) throw new Error(`build ${payload.llama_cpp_build} is not installed on this worker`);

  const template = expandSweep(payload.sweep)[0];
  const rawDir = worker.rawJsonDir;
  setRunLogFile(worker.runLogFilePath(payload.run_id));
  const cpuIsa = await worker.readCpuIsa(resolvedBuild.bench_path);
  log.info(`run ${payload.run_id}: thread sweep -- ${spec.items.length} candidate(s), ${spec.repeats} repeat(s)`);
  try {
    const alreadyFinished = new Set(payload.completed_idx ?? []);
    for (let i = 0; i < spec.items.length; i++) {
      if (alreadyFinished.has(i)) continue;
      const t = spec.items[i];
      await job.waitWhilePaused();
      if (job.stopped) {
        await worker.safeItemTerminal(payload.run_id, i, { status: "cancelled", error: "cancelled by user" });
        continue;
      }
      const item: SweepItem = {
        ...template,
        idx: i,
        n_prompt: t.role === "tb" ? THREAD_PP_TOKENS : 0,
        n_gen: t.role === "t" ? THREAD_TG_TOKENS : 0,
        n_depth: 0,
        concurrency: 1,
        mtp: "off",
        n_cpu_moe: 0,
        threads: t.threads,
        n_gpu_layers: spec.placement.ngl,
        cache_type_k: spec.placement.ctk,
        cache_type_v: spec.placement.ctv,
        flash_attn: spec.placement.fa,
      };
      worker.updateJobReport({
        phase: "benchmarking",
        item_idx: i,
        items_total: spec.items.length,
        detail: `${t.role === "t" ? "-t" : "-tb"} ${t.threads} (${t.label})`,
      });
      const benchArgs = {
        runId: payload.run_id,
        item,
        repeats: spec.repeats,
        cpuIsa,
        modelPath,
        llamaBenchPath: resolvedBuild.bench_path,
        backend: payload.llama_cpp_backend,
        mainGpu: payload.main_gpu,
        timeoutMs: worker.benchTimeoutMs,
        url: worker.url,
        rawJsonDir: rawDir,
        modelSizeBytes: payload.model.size_bytes,
        tensorBreakdown: payload.model.metadata.tensor_layer_bytes ?? null,
        extraArgs: threadSweepBenchArgs(spec.placement.ot, t),
      };
      const outcome = await runSweepItem(worker, job, { ...benchArgs, attempt: 0 });
      if (outcome.retryForVramFallback) await runSweepItem(worker, job, { ...benchArgs, attempt: 1 });
    }
  } finally {
    setRunLogFile(null);
    worker.updateJobReport({ phase: "finalizing", detail: "pushing run log" });
    await worker.pushTestLogIfPresent(payload.run_id);
  }
}
