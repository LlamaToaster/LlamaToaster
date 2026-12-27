// What a new run stores: its configuration and its items.
import type { GoalsConfig } from "../../../../../shared/goals.js";
import { DEFAULT_BATCH, DEFAULT_UBATCH, THREAD_PP_TOKENS, THREAD_TG_TOKENS } from "../../../../../shared/speedRun.js";
import type { TestConfig, TriggerPayload } from "../../../../../shared/types.js";
import type { ExpandedSweep } from "./sweepPayload.js";

// EXPLICIT field list -- never spread the request body into an insert.
export function buildRunConfig(
  body: TriggerPayload,
  extra: { mtpModelId: string | undefined; goals: GoalsConfig | undefined; chainDepth: number | undefined }
): TestConfig {
  const runConfig: TestConfig = {
    model_id: body.model_id,
    mtp_model_id: extra.mtpModelId,
    main_gpu: body.main_gpu,
    main_gpu_backend: body.main_gpu_backend,
    sweep: body.sweep,
  };
  if (extra.goals) runConfig.goals = extra.goals;
  const discardFirst = body.discard_first_repeats ?? 0;
  if (discardFirst > 0) runConfig.discard_first_repeats = discardFirst;
  if (extra.chainDepth !== undefined) runConfig.chain_depth = extra.chainDepth;
  // N2/N1/N5 -- the spec each of these run kinds executes is stored on the
  // run itself, so the worker-authed ingestion routes derive KV pair,
  // placement and context from the RUN, never from the reported payload.
  if (body.probe) runConfig.probe = body.probe;
  if (body.quality) runConfig.quality = body.quality;
  if (body.curve_point) runConfig.curve_point = body.curve_point;
  if (body.knee) runConfig.knee = body.knee;
  if (body.fill_curve) runConfig.fill_curve = body.fill_curve;
  if (body.fit_map) runConfig.fit_map = body.fit_map;
  if (body.speed_run) runConfig.speed_run = body.speed_run;
  if (body.thread_sweep) runConfig.thread_sweep = body.thread_sweep;
  if (body.flow_id) runConfig.flow_id = body.flow_id;
  if (body.flow_step) runConfig.flow_step = body.flow_step;
  return runConfig;
}

// How many run_items a trigger is about to create -- the same choice as the
// one in buildRunItems below, for charging before anything is written.
export function countSweepItemsForRun(body: TriggerPayload, curveContexts: number[], expanded: number): number {
  if (body.curve_point) return curveContexts.length;
  if (body.fit_map) return 1;
  if (body.speed_run) return body.speed_run.candidates.length;
  if (body.thread_sweep) return body.thread_sweep.items.length;
  return expanded;
}

// A context-curve run gets one item PER MEASURED CONTEXT, not the
// sweep's own cross-product -- the sweep here only supplies the
// placement/KV template (expanded[0]); n_prompt is overwritten per
// item with the context it actually measures, one per curve point, so
// status/progress tracks each ladder cell individually.
export function buildRunItems(body: TriggerPayload, curveContexts: number[], expanded: ExpandedSweep): ExpandedSweep {
  const speedRun = body.speed_run;
  const threadSweep = body.thread_sweep;
  return body.curve_point
    ? curveContexts.map((ctx, i) => ({ ...expanded[0], idx: i, n_prompt: ctx }))
    : body.fit_map
      ? [{ ...expanded[0], idx: 0 }]
      : speedRun
        ? speedRun.candidates.map((c, i) => ({
            ...expanded[0],
            idx: i,
            n_prompt: speedRun.prompt_tokens,
            n_gen: speedRun.n_gen,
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
          }))
        : threadSweep
          ? threadSweep.items.map((t, i) => ({
              ...expanded[0],
              idx: i,
              n_prompt: t.role === "tb" ? THREAD_PP_TOKENS : 0,
              n_gen: t.role === "t" ? THREAD_TG_TOKENS : 0,
              n_depth: 0,
              concurrency: 1,
              mtp: "off",
              n_cpu_moe: 0,
              threads: t.threads,
              n_gpu_layers: threadSweep.placement.ngl,
              cache_type_k: threadSweep.placement.ctk,
              cache_type_v: threadSweep.placement.ctv,
              flash_attn: threadSweep.placement.fa,
            }))
          : expanded;
}
