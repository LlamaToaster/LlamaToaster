// Queues the jobs a new run needs: the build when it isn't installed, then
// the measurement itself.
import { fitRepo } from "../../db/fitRepo.js";
import { repo } from "../../db/repo.js";
import { queueEvents } from "../../queue-events.js";
import type {
  Backend,
  BenchmarkJob,
  FitMapJobPayload,
  MeasureQualityJobPayload,
  Model,
  Test,
  TestProbeJobPayload,
  TriggerPayload,
  Worker,
} from "../../../../../shared/types.js";
import type { ResolvedBuild } from "./resolveBuild.js";

export function enqueueRun(
  body: TriggerPayload,
  target: {
    run: Test;
    worker: Worker;
    model: Model;
    mtpModel: Model | undefined;
    resolved: ResolvedBuild;
    targetBackend: Backend;
  }
): void {
  const { run, worker, model, mtpModel, resolved, targetBackend } = target;
  if (!resolved.alreadyInstalled) {
    repo.queueRepo.enqueueJob(worker.id, {
      type: "install_build",
      payload: resolved.installPayload,
      runId: run.id,
    });
  }
  if (body.kind === "probe" && body.probe) {
    // N2 -- a probe is its own job type, not a sweep: the engine is pinned
    // to llama-server (the tok/s floor is meaningless on llama-bench,
    // which has no request lifecycle) and it performs at most three loads
    // ever, so it never rides the sweep executor.
    const probePayload: TestProbeJobPayload = {
      run_id: run.id,
      model_id: body.model_id,
      model,
      candidateCtx: body.probe.candidate_ctx,
      placement: {
        ngl: body.probe.placement.ngl,
        nCpuMoe: body.probe.placement.n_cpu_moe,
        slots: body.probe.placement.slots ?? 1,
      },
      kvPair: body.probe.kv_pair,
      llama_cpp_build: resolved.tag,
      llama_cpp_backend: targetBackend,
      main_gpu: body.main_gpu,
      trained_ctx: typeof model.metadata.trained_ctx === "number" ? model.metadata.trained_ctx : null,
      gpu_total_mib: worker.vram?.ok ? worker.vram.gpu_memory_total_mib : null,
      mode: body.probe.mode,
      granularity: body.probe.granularity,
      ...(body.probe.ladder ? { ladder: body.probe.ladder } : {}),
      ...(body.probe.ctx_stops ? { ctx_stops: body.probe.ctx_stops } : {}),
      ...(body.probe.seed ? { seed: body.probe.seed } : {}),
      ...(body.probe.cap ? { cap: body.probe.cap } : {}),
      ...(body.probe.fa ? { fa: body.probe.fa } : {}),
    };
    repo.queueRepo.enqueueJob(worker.id, { type: "run_probe", payload: probePayload, runId: run.id });
  } else if (body.kind === "fit" && body.fit_map) {
    // Steps 1 / 1' / 4 / 5 -- llama-fit-params only, its own job type.
    // KV support rows already known for this machine/build/model ride
    // along so the worker can skip the 128-call detection.
    const kvKnown = fitRepo.listKv({
      worker_id: worker.id,
      build: resolved.tag,
      backend: targetBackend,
      model_id: body.model_id,
    });
    const memTotalMib = worker.hardware?.mem_total_bytes ? Math.floor(worker.hardware.mem_total_bytes / 1048576) : null;
    const fitPayload: FitMapJobPayload = {
      run_id: run.id,
      model,
      llama_cpp_build: resolved.tag,
      llama_cpp_backend: targetBackend,
      main_gpu: body.main_gpu,
      spec: body.fit_map,
      kv_known: kvKnown.length > 0 ? kvKnown : undefined,
      // The host side of a partial offload has to fit in system RAM;
      // the same margin the device gets is kept back from it.
      ram_budget_mib: memTotalMib != null ? Math.max(0, memTotalMib - body.fit_map.margin_mib) : null,
    };
    repo.queueRepo.enqueueJob(worker.id, { type: "fit_map", payload: fitPayload, runId: run.id });
  } else if (body.kind === "quality" && body.quality) {
    // N4 -- a quality measurement is its own job type too, same reason as
    // a probe: one llama-perplexity invocation, not a sweep.
    const qualityPayload: MeasureQualityJobPayload = {
      run_id: run.id,
      model_id: body.model_id,
      model,
      ctxTokens: body.quality.ctx_tokens,
      kvPair: body.quality.kv_pair,
      datasetHash: body.quality.dataset_hash,
      datasetLicense: body.quality.dataset_license,
      llama_cpp_build: resolved.tag,
      llama_cpp_backend: targetBackend,
      main_gpu: body.main_gpu,
    };
    repo.queueRepo.enqueueJob(worker.id, { type: "measure_quality", payload: qualityPayload, runId: run.id });
  } else {
    const benchmarkPayload: BenchmarkJob = {
      run_id: run.id,
      model,
      mtp_model: mtpModel,
      sweep: body.sweep,
      main_gpu: body.main_gpu,
      llama_cpp_build: resolved.tag,
      llama_cpp_backend: targetBackend,
      ...(body.speed_run
        ? { mode: "speed_run" as const, speed_run: body.speed_run }
        : body.thread_sweep
          ? { mode: "thread_sweep" as const, thread_sweep: body.thread_sweep }
          : {}),
      ...(body.curve_point
        ? { mode: "context_curve" as const, curve_point: body.curve_point }
        : body.knee
          ? { mode: "knee" as const, knee_spec: body.knee }
          : body.fill_curve
            ? { mode: "fill_curve" as const, fill_curve: body.fill_curve }
            : {}),
    };
    repo.queueRepo.enqueueJob(worker.id, { type: "benchmark", payload: benchmarkPayload, runId: run.id });
  }
  queueEvents.emit(worker.id);
}
