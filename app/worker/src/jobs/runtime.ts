import { existsSync } from "node:fs";
import { expandSweep } from "../../../../shared/sweep.js";
import type { BenchmarkJob, CurvePointSpec, KneeSpec } from "../../../../shared/types.js";
import { JobControl } from "../jobControl.js";
import { getInstalledBuild } from "../llama-builds.js";
import { joinNotes, testLoadArgs } from "../loadPlan.js";
import { DEFAULT_KNEE_SLOTS } from "../loadDriver.js";
import { applyLocalHeader } from "../local-header.js";
import { log, setRunLogFile } from "../log.js";
import {
  spawnRuntimeServer,
  executeCurvePoint,
  executeKneeLadder,
  toBenchResult,
  LlamaServerOutputError,
} from "../runtimeBench.js";
import { MemorySampler, captureFreeMemoryBaseline } from "../sampler.js";
import { TICK_INTERVAL_MS, type WorkerServices } from "./services.js";
import { finalizeSweepItemResult } from "./sweepItemResult.js";

// N1/N5 -- a runtime-kind job whose items execute the curve choreography or
// the concurrency ladder instead of the ordinary sweep. Kept as its own
// entry point (rather than a branch inside the sweep loop) because the
// warm-cache repeats N1 needs MUST NOT silently change ordinary runtime runs'
// reuse semantics.
export async function executeRuntimeBenchmarkJob(
  worker: WorkerServices,
  job: JobControl,
  payload: BenchmarkJob,
  mode: "context_curve" | "knee"
): Promise<void> {
  const modelPath = await worker.resolveModelPath(payload.model);
  if (!existsSync(modelPath)) throw new Error(`model file not found at ${modelPath}`);
  // This machine's own read of the file beats the server's shared copy.
  payload.model = await applyLocalHeader(payload.model, modelPath);
  const resolvedBuild = getInstalledBuild(worker.buildsDir, payload.llama_cpp_build);
  if (!resolvedBuild) throw new Error(`build ${payload.llama_cpp_build} is not installed on this worker`);
  if (!resolvedBuild.server_path) {
    throw new Error(
      `${mode === "knee" ? "a concurrency ladder" : "a context curve"} needs llama-server, and this build has no llama-server binary`
    );
  }

  const items = expandSweep(payload.sweep);
  const template = items[0];
  setRunLogFile(worker.runLogFilePath(payload.run_id));
  const cpuIsa = await worker.readCpuIsa(resolvedBuild.bench_path);

  const curvePoint: CurvePointSpec | undefined = payload.curve_point;
  const kneeSpec: KneeSpec | undefined = payload.knee_spec;

  if (mode === "context_curve") {
    // N1 -- "Measure missing points" prices every uncovered ladder cell and
    // enqueues them as ONE run (the duplicate guard would otherwise 409
    // every context after the first), one run_item per context in the same
    // order the server created them. Each point restarts the server: -c is a
    // start-up flag sized off n_prompt, so one process cannot honestly serve
    // two different context sizes (same reason the knee ladder below
    // restarts per slot count).
    const raw = curvePoint?.effective_ctx;
    const contexts = raw == null ? [template.n_prompt] : Array.isArray(raw) ? raw : [raw];
    const repeats = curvePoint?.repeats ?? payload.sweep.repeats;
    const nGen = curvePoint?.n_gen ?? template.n_gen;
    // The server refuses this at trigger time, but an older server (or a
    // stored config replayed through one) can still hand a curve job an
    // n_gen of 0 inherited from a prompt-only grid. Failing the job here
    // costs seconds; running it costs hours and stores generation rows for a
    // generation that never happened.
    if (!Number.isInteger(nGen) || nGen < 1) {
      throw new Error(
        `a context curve measures generation, so it needs n_gen >= 1 -- this job carries n_gen ${nGen} ` +
          `(inherited from a prompt-only grid). Re-trigger the points from an updated server.`
      );
    }

    // A requeued job resumes after what it already finished, in every executor
    // with more than one item.
    const alreadyFinished = new Set(payload.completed_idx ?? []);
    for (let i = 0; i < contexts.length; i++) {
      if (alreadyFinished.has(i)) continue;
      await job.waitWhilePaused();
      if (job.stopped) {
        await worker.safeItemTerminal(payload.run_id, i, { status: "cancelled", error: "cancelled by user" });
        continue;
      }
      const nPrompt = contexts[i];
      const item = { ...template, idx: i };
      const label = `run ${payload.run_id} item ${item.idx} (context_curve)`;
      const runtimeItem = {
        ...item,
        n_prompt: nPrompt,
        n_gen: nGen,
        cache_type_k: curvePoint?.kv_pair?.[0] ?? item.cache_type_k,
        cache_type_v: curvePoint?.kv_pair?.[1] ?? item.cache_type_v,
        n_gpu_layers: curvePoint?.placement?.ngl ?? item.n_gpu_layers,
        n_cpu_moe: curvePoint?.placement?.n_cpu_moe ?? item.n_cpu_moe,
      };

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
          item: runtimeItem,
          ctx: nPrompt + nGen,
          backend: payload.llama_cpp_backend,
          hardware: worker.hardware,
          before: baseline,
        });
        server = await spawnRuntimeServer({
          llamaServerPath: resolvedBuild.server_path,
          modelPath,
          port: worker.serverPort,
          item: runtimeItem,
          slots: 1,
          mainGpu: payload.main_gpu,
          extraArgs: load.args,
          log,
          onSpawn: (proc) => {
            job.attach(proc);
            sampler.start(proc.pid, payload.llama_cpp_backend, TICK_INTERVAL_MS);
          },
        });
        // The timed window opens at the first measured request, not at spawn.
        await sampler.pauseVram();
        sampler.openSensorWindow();
        worker.sendTick(payload.run_id, item.idx, { status: "processing", detail: `context ${nPrompt}` });
        const execution = await executeCurvePoint({
          effectiveCtx: nPrompt,
          nGen,
          repeats,
          port: server.port,
          item: runtimeItem,
          log,
        });

        await sampler.readAfterTimedWork();
        const stderr = server.stderr();
        await server.stop();
        job.detach();
        const stats = sampler.stop();
        // No rows at all means every repeat came back without a timing this
        // point could use -- a failed measurement, not a finished one. Raised
        // here rather than left to finalizeSweepItemResult's generic "produced
        // no parseable result", which would drop the execution's own account
        // of WHICH timings were missing.
        if (execution.results.length === 0) {
          throw new Error(
            `the server answered every repeat but reported no usable timing: ${execution.warning ?? "no readings at all"}`
          );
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
          { ...item, n_prompt: nPrompt, n_gen: nGen },
          label,
          "llama-server",
          bench,
          stats,
          baseline,
          payload.main_gpu,
          payload.model.size_bytes,
          payload.model.metadata.tensor_layer_bytes ?? null,
          0,
          repeats,
          cpuIsa
        );
      } catch (err) {
        job.detach();
        const stats = sampler.stop();
        await server?.stop();
        const message = err instanceof Error ? err.message : String(err);
        const end = job.unfinished("failed", message);
        log.error(`${label}: TEST SUMMARY -- engine=llama-server status=${end.status}\n  error: ${message}`);
        await worker.safeItemTerminal(payload.run_id, item.idx, {
          ...end,
          ram_peak_mib: stats.ram_peak_mib,
          vram_peak_mib: stats.vram_peak_mib,
          ram_avg_mib: stats.ram_avg_mib,
          vram_avg_mib: stats.vram_avg_mib,
        });
        // One point failing (OOM at a large context, say) must not stop the
        // rest of the ladder from being measured -- UNLESS it's a
        // LlamaServerOutputError, which fails the same way regardless of
        // context size (confirmed live across every placement for the model
        // that surfaced this). Remaining contexts would just re-discover the
        // identical failure one at a time, so skip them instead.
        if (err instanceof LlamaServerOutputError && !job.stopped) {
          log.info(`${label}: model-level failure, not context-specific -- skipping the remaining context sizes`);
          for (let j = i + 1; j < contexts.length; j++) {
            await worker.safeItemTerminal(payload.run_id, j, {
              status: "skipped",
              error: "skipped -- an earlier context size in this run hit the same model-level failure",
            });
          }
          break;
        }
      }
    }
    setRunLogFile(null);
    worker.updateJobReport({ phase: "finalizing", detail: "pushing run log" });
    await worker.pushTestLogIfPresent(payload.run_id);
    return;
  }

  // --- knee: unchanged, single item -----------------------------------------
  const item = template;
  const label = `run ${payload.run_id} item ${item.idx} (${mode})`;
  const slots = kneeSpec?.slots ?? [...DEFAULT_KNEE_SLOTS];
  const repeats = kneeSpec?.repeats ?? payload.sweep.repeats;
  const nPrompt = kneeSpec?.n_prompt ?? item.n_prompt;
  const nGen = kneeSpec?.n_gen ?? item.n_gen;

  const baseline = await captureFreeMemoryBaseline(payload.llama_cpp_backend);
  worker.sendTick(payload.run_id, item.idx, {
    status: "loading",
    ram_free_before_mib: baseline.ram_free_before_mib,
    vram_free_before_mib: baseline.vram_free_before_mib,
  });

  const sampler = new MemorySampler();
  const runtimeItem = { ...item, n_prompt: nPrompt, n_gen: nGen };
  let loadNote: string | undefined;

  // A ref object, not a bare `let` -- TS's control-flow narrowing cannot see
  // the reassignment happening inside beforeSlotCount's closure, so a bare
  // `let server` reads back as narrowed to null after the call even though
  // it is genuinely non-null at runtime. A property on an object sidesteps
  // that narrowing gap entirely.
  const serverRef: { current: Awaited<ReturnType<typeof spawnRuntimeServer>> | null } = { current: null };
  try {
    // The ladder restarts the server per slot count: --parallel and -c are
    // start-up flags, so one process cannot serve two slot counts honestly.
    const results = await executeKneeLadder({
      nPrompt,
      nGen,
      repeats,
      slots,
      port: worker.serverPort,
      item: runtimeItem,
      log,
      beforeSlotCount: async (slotCount) => {
        await serverRef.current?.stop();
        await job.waitWhilePaused();
        if (job.stopped) throw new Error("cancelled by user");
        const load = await testLoadArgs({
          binaryPath: resolvedBuild.server_path!,
          modelPath,
          item: runtimeItem,
          ctx: (nPrompt + nGen) * slotCount,
          backend: payload.llama_cpp_backend,
          hardware: worker.hardware,
          before: baseline,
        });
        loadNote ??= load.note;
        serverRef.current = await spawnRuntimeServer({
          llamaServerPath: resolvedBuild.server_path!,
          modelPath,
          port: worker.serverPort,
          item: runtimeItem,
          slots: slotCount,
          mainGpu: payload.main_gpu,
          extraArgs: load.args,
          log,
          onSpawn: (proc) => {
            job.attach(proc);
            if (slotCount === slots[0]) sampler.start(proc.pid, payload.llama_cpp_backend, TICK_INTERVAL_MS);
          },
        });
        worker.sendTick(payload.run_id, item.idx, { status: "generating", detail: `slots ${slotCount}` });
        return serverRef.current.port;
      },
    });

    const stderr = serverRef.current?.stderr() ?? "";
    await serverRef.current?.stop();
    job.detach();
    const stats = sampler.stop();
    const bench = toBenchResult({ results, stderr, code: 0, signal: null, warning: loadNote });
    await finalizeSweepItemResult(
      worker,
      job,
      payload.run_id,
      { ...item, n_prompt: nPrompt, n_gen: nGen },
      label,
      "llama-server",
      bench,
      stats,
      baseline,
      payload.main_gpu,
      payload.model.size_bytes,
      payload.model.metadata.tensor_layer_bytes ?? null,
      0,
      repeats,
      cpuIsa
    );
  } catch (err) {
    job.detach();
    const stats = sampler.stop();
    await serverRef.current?.stop();
    const message = err instanceof Error ? err.message : String(err);
    const end = job.unfinished("failed", message);
    log.error(`${label}: TEST SUMMARY -- engine=llama-server status=${end.status}\n  error: ${message}`);
    await worker.safeItemTerminal(payload.run_id, item.idx, {
      ...end,
      ram_peak_mib: stats.ram_peak_mib,
      vram_peak_mib: stats.vram_peak_mib,
      ram_avg_mib: stats.ram_avg_mib,
      vram_avg_mib: stats.vram_avg_mib,
    });
  } finally {
    setRunLogFile(null);
    worker.updateJobReport({ phase: "finalizing", detail: "pushing run log" });
    await worker.pushTestLogIfPresent(payload.run_id);
  }
}
