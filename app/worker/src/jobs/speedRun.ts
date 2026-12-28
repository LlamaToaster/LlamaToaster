import { existsSync } from "node:fs";
import {
  candidateExtraServerArgs,
  DEFAULT_BATCH,
  DEFAULT_UBATCH,
  type SpeedRunSpec,
} from "../../../../shared/speedRun.js";
import { expandSweep, type SweepItem } from "../../../../shared/sweep.js";
import { type BenchmarkJob, SPEED_RUN_METHOD_VERSION } from "../../../../shared/types.js";
import { classifyFailure } from "../bench.js";
import { JobControl } from "../jobControl.js";
import { getInstalledBuild } from "../llama-builds.js";
import { joinNotes, testLoadArgs } from "../loadPlan.js";
import { applyLocalHeader } from "../local-header.js";
import { log, setRunLogFile } from "../log.js";
import { spawnRuntimeServer, executeCurvePoint, toBenchResult, RuntimeServerStartupError } from "../runtimeBench.js";
import { MemorySampler, captureFreeMemoryBaseline } from "../sampler.js";
import { TICK_INTERVAL_MS, type WorkerServices } from "./services.js";
import { finalizeSweepItemResult } from "./sweepItemResult.js";

// --- Optimization flow ------------

// Steps 0 and 6: one llama-server per candidate, started at the user's target
// context, then `repeats` cache-free requests of prompt_tokens + n_gen. Every
// candidate -- the baseline included -- is measured by the same harness, so
// the numbers compare directly.
export async function executeSpeedRunJob(
  worker: WorkerServices,
  job: JobControl,
  payload: BenchmarkJob,
  spec: SpeedRunSpec
): Promise<void> {
  const modelPath = await worker.resolveModelPath(payload.model);
  if (!existsSync(modelPath)) throw new Error(`model file not found at ${modelPath}`);
  payload.model = await applyLocalHeader(payload.model, modelPath);
  const resolvedBuild = getInstalledBuild(worker.buildsDir, payload.llama_cpp_build);
  if (!resolvedBuild) throw new Error(`build ${payload.llama_cpp_build} is not installed on this worker`);
  if (!resolvedBuild.server_path)
    throw new Error("a speed run needs llama-server, and this build has no llama-server binary");
  const serverPath = resolvedBuild.server_path;

  const template = expandSweep(payload.sweep)[0];
  setRunLogFile(worker.runLogFilePath(payload.run_id));
  const cpuIsa = await worker.readCpuIsa(resolvedBuild.bench_path);
  log.info(
    `run ${payload.run_id}: speed run -- ${spec.candidates.length} candidate(s) at -c ${spec.target_ctx}, ` +
      `${spec.prompt_tokens}-token prompt + ${spec.n_gen} generated, ${spec.repeats} repeat(s)`
  );
  try {
    const alreadyFinished = new Set(payload.completed_idx ?? []);
    for (let i = 0; i < spec.candidates.length; i++) {
      if (alreadyFinished.has(i)) continue;
      const c = spec.candidates[i];
      const item: SweepItem = {
        ...template,
        idx: i,
        n_prompt: spec.prompt_tokens,
        n_gen: spec.n_gen,
        n_depth: 0,
        concurrency: 1,
        mtp: "off",
        n_cpu_moe: 0,
        n_gpu_layers: c.ngl,
        cache_type_k: c.ctk,
        cache_type_v: c.ctv,
        flash_attn: c.fa,
        threads: c.threads?.t ?? -1,
        batch_size: c.b ?? DEFAULT_BATCH,
        ubatch_size: c.ub ?? DEFAULT_UBATCH,
      };
      const label = `run ${payload.run_id} item ${i} (speed run: ${c.label})`;
      await job.waitWhilePaused();
      if (job.stopped) {
        await worker.safeItemTerminal(payload.run_id, i, { status: "cancelled", error: "cancelled by user" });
        continue;
      }
      worker.updateJobReport({
        phase: "benchmarking",
        item_idx: i,
        items_total: spec.candidates.length,
        detail: c.label,
      });
      const baseline = await captureFreeMemoryBaseline(payload.llama_cpp_backend);
      worker.sendTick(payload.run_id, i, {
        status: "loading",
        ram_free_before_mib: baseline.ram_free_before_mib,
        vram_free_before_mib: baseline.vram_free_before_mib,
      });
      const sampler = new MemorySampler();
      let server: Awaited<ReturnType<typeof spawnRuntimeServer>> | null = null;
      try {
        const load = await testLoadArgs({
          binaryPath: serverPath,
          modelPath,
          item: item,
          ctx: spec.target_ctx,
          backend: payload.llama_cpp_backend,
          hardware: worker.hardware,
          before: baseline,
        });
        server = await spawnRuntimeServer({
          llamaServerPath: serverPath,
          modelPath,
          port: worker.serverPort,
          item,
          slots: 1,
          mainGpu: payload.main_gpu,
          contextSizeOverride: spec.target_ctx,
          extraArgs: [...(candidateExtraServerArgs(c) ?? []), ...load.args],
          log,
          onSpawn: (proc) => {
            job.attach(proc);
            sampler.start(proc.pid, payload.llama_cpp_backend, TICK_INTERVAL_MS);
          },
        });
        await sampler.pauseVram();
        sampler.openSensorWindow();
        // One short request first, discarded: the first prompt a fresh server
        // processes runs cold (measured 1,701 +/- 343 pp tok/s vs 1,898 +/- 1
        // for the same config once warm), which would both widen the spread
        // and handicap whichever candidate happens to run first.
        worker.sendTick(payload.run_id, i, { status: "processing", detail: "warm-up request" });
        await executeCurvePoint({ effectiveCtx: 256, nGen: 16, repeats: 1, port: server.port, item, log }).catch(
          (err) =>
            log.warn(
              `${label}: warm-up request failed (measuring anyway): ${err instanceof Error ? err.message : String(err)}`
            )
        );
        worker.sendTick(payload.run_id, i, {
          status: "processing",
          detail: `${spec.prompt_tokens}-token prompt · ${spec.repeats} repeat(s)`,
        });
        const execution = await executeCurvePoint({
          effectiveCtx: spec.prompt_tokens,
          nGen: spec.n_gen,
          repeats: spec.repeats,
          port: server.port,
          item,
          log,
        });
        await sampler.readAfterTimedWork();
        const stderr = server.stderr();
        await server.stop();
        job.detach();
        const stats = sampler.stop();
        if (job.stopped) {
          await worker.safeItemTerminal(payload.run_id, i, { status: "cancelled", error: "cancelled by user" });
          continue;
        }
        if (execution.results.length === 0) {
          throw new Error(
            `the server answered every repeat but reported no usable timing: ${execution.warning ?? "no readings at all"}`
          );
        }
        const results = execution.results.map((r) => ({ ...r, method_version: SPEED_RUN_METHOD_VERSION }));
        const bench = toBenchResult({
          results,
          stderr,
          code: 0,
          signal: null,
          warning: joinNotes(execution.warning, load.note),
        });
        await finalizeSweepItemResult(
          worker,
          job,
          payload.run_id,
          item,
          label,
          "llama-server",
          bench,
          stats,
          baseline,
          payload.main_gpu,
          payload.model.size_bytes,
          payload.model.metadata.tensor_layer_bytes ?? null,
          0,
          spec.repeats,
          cpuIsa
        );
      } catch (err) {
        job.detach();
        const stats = sampler.stop();
        await server?.stop();
        const message = err instanceof Error ? err.message : String(err);
        const status =
          err instanceof RuntimeServerStartupError
            ? classifyFailure({ timedOut: false, signal: err.signal, stderr: err.stderr })
            : "failed";
        const end = job.unfinished(status, message);
        log.error(`${label}: TEST SUMMARY -- engine=llama-server status=${end.status}\n  error: ${message}`);
        await worker.safeItemTerminal(payload.run_id, i, {
          ...end,
          ram_peak_mib: stats.ram_peak_mib,
          vram_peak_mib: stats.vram_peak_mib,
          ram_avg_mib: stats.ram_avg_mib,
          vram_avg_mib: stats.vram_avg_mib,
        });
      }
    }
  } finally {
    setRunLogFile(null);
    worker.updateJobReport({ phase: "finalizing", detail: "pushing run log" });
    await worker.pushTestLogIfPresent(payload.run_id);
  }
}
