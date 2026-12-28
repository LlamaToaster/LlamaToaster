import { existsSync, appendFileSync } from "node:fs";
import si from "systeminformation";
import { fillCurveSteps, fillTarget } from "../../../../shared/fillCurve.js";
import { expandSweep } from "../../../../shared/sweep.js";
import type { BenchmarkJob, FillCurveSpec } from "../../../../shared/types.js";
import { classifyFailure } from "../bench.js";
import { formatItemParams } from "../benchOutput.js";
import { JobControl } from "../jobControl.js";
import { getInstalledBuild } from "../llama-builds.js";
import { joinNotes, testLoadArgs } from "../loadPlan.js";
import { applyLocalHeader } from "../local-header.js";
import { log, setRunLogFile } from "../log.js";
import { spawnRuntimeServer, executeFillCurve, toBenchResult, RuntimeServerStartupError } from "../runtimeBench.js";
import { MemorySampler, captureFreeMemoryBaseline } from "../sampler.js";
import { readGpuMemory } from "../vram.js";
import { TICK_INTERVAL_MS, type WorkerServices } from "./services.js";
import { finalizeSweepItemResult } from "./sweepItemResult.js";

// The Benchmark chain's sweep stage -- prefill speed along one context's fill
// (shared/fillCurve.ts). One llama-server per sweep item, started with
// -c = the spec's ctx at that item's placement/KV, so every curve is measured
// in exactly the configuration it names; the item's own n_prompt/n_gen are
// not used, the spec decides how far and in how many slices the prompt grows.
export async function executeFillCurveJob(
  worker: WorkerServices,
  job: JobControl,
  payload: BenchmarkJob,
  spec: FillCurveSpec
): Promise<void> {
  const modelPath = await worker.resolveModelPath(payload.model);
  if (!existsSync(modelPath)) throw new Error(`model file not found at ${modelPath}`);
  // This machine's own read of the file beats the server's shared copy.
  payload.model = await applyLocalHeader(payload.model, modelPath);
  const resolvedBuild = getInstalledBuild(worker.buildsDir, payload.llama_cpp_build);
  if (!resolvedBuild) throw new Error(`build ${payload.llama_cpp_build} is not installed on this worker`);
  if (!resolvedBuild.server_path) {
    throw new Error("a fill curve needs llama-server, and this build has no llama-server binary");
  }

  const items = expandSweep(payload.sweep);
  const fill = fillTarget(spec.ctx);
  const steps = fillCurveSteps(spec);
  setRunLogFile(worker.runLogFilePath(payload.run_id));
  const cpuIsa = await worker.readCpuIsa(resolvedBuild.bench_path);
  log.info(
    `run ${payload.run_id}: fill curve -- ${items.length} curve(s), -c ${spec.ctx}, prompt grown to ${fill} ` +
      `tokens in ${steps} slices, ${payload.sweep.repeats} repeat(s)`
  );

  try {
    const alreadyFinished = new Set(payload.completed_idx ?? []);
    for (const item of items) {
      if (alreadyFinished.has(item.idx)) continue;
      const label = `run ${payload.run_id} item ${item.idx} (fill_curve)`;
      await job.waitWhilePaused();
      if (job.stopped) {
        await worker.safeItemTerminal(payload.run_id, item.idx, { status: "cancelled", error: "cancelled by user" });
        continue;
      }
      worker.updateJobReport({
        phase: "benchmarking",
        item_idx: item.idx,
        items_total: items.length,
        detail: formatItemParams(item),
      });

      const baseline = await captureFreeMemoryBaseline(payload.llama_cpp_backend);
      worker.sendTick(payload.run_id, item.idx, {
        status: "loading",
        ram_free_before_mib: baseline.ram_free_before_mib,
        vram_free_before_mib: baseline.vram_free_before_mib,
      });

      const sampler = new MemorySampler();
      let server: Awaited<ReturnType<typeof spawnRuntimeServer>> | null = null;
      try {
        const load = await testLoadArgs({
          binaryPath: resolvedBuild.server_path,
          modelPath,
          item: item,
          ctx: spec.ctx,
          backend: payload.llama_cpp_backend,
          hardware: worker.hardware,
          before: baseline,
        });
        server = await spawnRuntimeServer({
          llamaServerPath: resolvedBuild.server_path,
          modelPath,
          port: worker.serverPort,
          item,
          slots: 1,
          mainGpu: payload.main_gpu,
          contextSizeOverride: spec.ctx,
          extraArgs: load.args,
          log,
          onSpawn: (proc) => {
            job.attach(proc);
            sampler.start(proc.pid, payload.llama_cpp_backend, TICK_INTERVAL_MS);
          },
        });
        await sampler.pauseVram();
        sampler.openSensorWindow();
        let lastTickAt = 0;
        const execution = await executeFillCurve({
          ctx: spec.ctx,
          steps,
          repeats: payload.sweep.repeats,
          port: server.port,
          item,
          log,
          shouldStop: () => job.stopped,
          beforeSlice: process.env.LLAMATOASTER_SLICE_MEM_DUMP
            ? async ({ repeat, filled }) => {
                // Experiments only: one memory reading between slices, never inside a timed request.
                try {
                  const pid = server!.proc.pid;
                  const gpu = await readGpuMemory(payload.llama_cpp_backend, pid);
                  const procs = await si.processes();
                  const rss = (procs.list.find((p) => p.pid === pid)?.memRss ?? 0) / 1024;
                  const mem = await si.mem();
                  appendFileSync(
                    process.env.LLAMATOASTER_SLICE_MEM_DUMP!,
                    JSON.stringify({
                      repeat,
                      filled,
                      ts: Date.now(),
                      ram_proc_mib: Math.round(rss),
                      ram_system_used_mib: Math.round(mem.active / 1048576),
                      vram_total_used_mib: gpu.used.mib,
                      vram_total_shared_mib: gpu.usedShared?.mib ?? null,
                      vram_proc_mib: gpu.process?.mib ?? null,
                      vram_proc_shared_mib: gpu.processShared?.mib ?? null,
                    }) + "\n"
                  );
                } catch {
                  /* experiment hook: never fatal */
                }
              }
            : undefined,
          onProgress: ({ repeat, filled }) => {
            const now = Date.now();
            if (now - lastTickAt < TICK_INTERVAL_MS) return;
            lastTickAt = now;
            worker.sendTick(payload.run_id, item.idx, {
              status: "processing",
              detail: `repeat ${repeat + 1}/${payload.sweep.repeats} · filled ${filled.toLocaleString()} / ${fill.toLocaleString()}`,
            });
          },
        });

        await sampler.readAfterTimedWork();
        const stderr = server.stderr();
        await server.stop();
        job.detach();
        const stats = sampler.stop();
        if (execution.stopped) {
          await worker.safeItemTerminal(payload.run_id, item.idx, { status: "cancelled", error: "cancelled by user" });
          continue;
        }
        const bench = toBenchResult({
          results: execution.results,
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
          payload.sweep.repeats,
          cpuIsa
        );
      } catch (err) {
        job.detach();
        const stats = sampler.stop();
        await server?.stop();
        const message = err instanceof Error ? err.message : String(err);
        // A context that does not fit dies at start-up -- keep that
        // distinguishable from any other failure, same classification the
        // llama-bench path uses.
        const status =
          err instanceof RuntimeServerStartupError
            ? classifyFailure({ timedOut: false, signal: err.signal, stderr: err.stderr })
            : "failed";
        const end = job.unfinished(status, message);
        log.error(`${label}: TEST SUMMARY -- engine=llama-server status=${end.status}\n  error: ${message}`);
        await worker.safeItemTerminal(payload.run_id, item.idx, {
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
