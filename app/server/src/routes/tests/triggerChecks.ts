// Checks on a trigger that don't belong to one measurement: which blocks go
// with which kind, the shared options, the model files and the worker's age.
import { repo } from "../../db/repo.js";
import { ConflictError } from "../../errors.js";
import { isResultLabel } from "../../../../../shared/exchange.js";
import { hasBatchArgs } from "../../../../../shared/speedRun.js";
import { FLOW_STEPS, isDraftModel, isMtpDraftModel, TEST_KINDS } from "../../../../../shared/types.js";
import type { Model, TriggerPayload, Worker } from "../../../../../shared/types.js";

// Which blocks a run of this kind may carry, or must.
export function validateRunBlocks(body: TriggerPayload): string | null {
  if (body.kind !== undefined && !TEST_KINDS.includes(body.kind)) {
    return `kind must be one of ${TEST_KINDS.join("/")}`;
  }
  if (body.kind === "probe" && !body.probe) {
    return "probe runs require a probe block";
  }
  if (body.probe && body.kind !== "probe") {
    return 'the probe block requires kind "probe"';
  }
  if (body.kind === "quality" && !body.quality) {
    return "quality runs require a quality block";
  }
  if (body.quality && body.kind !== "quality") {
    return 'the quality block requires kind "quality"';
  }
  if (body.curve_point && body.kind !== "runtime") {
    return 'the curve_point block requires kind "runtime"';
  }
  if (body.knee && body.kind !== "runtime") {
    return 'the knee block requires kind "runtime"';
  }
  if (body.kind === "fit" && !body.fit_map) {
    return "fit runs require a fit_map block";
  }
  if (body.fit_map && body.kind !== "fit") {
    return 'the fit_map block requires kind "fit"';
  }
  if ((body.speed_run || body.thread_sweep) && body.kind !== "runtime") {
    return 'the speed_run and thread_sweep blocks require kind "runtime"';
  }
  {
    const runtimeBlocks = [body.curve_point, body.knee, body.speed_run, body.thread_sweep, body.fill_curve].filter(
      Boolean
    ).length;
    if (runtimeBlocks > 1) {
      return "a run carries at most one of curve_point, knee, fill_curve, speed_run or thread_sweep";
    }
  }
  if (body.flow_id !== undefined && (typeof body.flow_id !== "string" || !/^[A-Za-z0-9_-]{6,64}$/.test(body.flow_id))) {
    return "flow_id must be 6..64 characters of [A-Za-z0-9_-]";
  }
  if (body.flow_step !== undefined && !(FLOW_STEPS as readonly string[]).includes(body.flow_step)) {
    return `flow_step must be one of ${FLOW_STEPS.join(", ")}`;
  }
  if (body.flow_step !== undefined && !body.flow_id) {
    return "flow_step needs a flow_id";
  }
  if (body.knee && body.curve_point) {
    return "a runtime run measures either a curve point or a concurrency ladder, not both";
  }
  if (body.fill_curve && body.kind !== "sweep") {
    return 'the fill_curve block requires kind "sweep"';
  }
  return null;
}

export function validateRunOptions(body: TriggerPayload): string | null {
  // N6 -- steady-state discard, recorded in configuration; only legal
  // when post-discard n still satisfies the n >= 3 gate.
  const discardFirst = body.discard_first_repeats ?? 0;
  if (!Number.isInteger(discardFirst) || discardFirst < 0 || discardFirst > 25) {
    return "discard_first_repeats must be an integer between 0 and 25";
  }
  if (discardFirst > 0 && body.sweep.repeats < discardFirst + 3) {
    return `discard_first_repeats=${discardFirst} requires repeats >= ${discardFirst + 3} so post-discard n still satisfies the n >= 3 stability floor`;
  }

  if (body.main_gpu !== undefined && (!Number.isInteger(body.main_gpu) || body.main_gpu < 0)) {
    return "main_gpu must be a non-negative integer";
  }
  if (
    body.main_gpu_backend !== undefined &&
    (typeof body.main_gpu_backend !== "string" || !isResultLabel(body.main_gpu_backend))
  ) {
    return "main_gpu_backend must be a backend name";
  }
  if (
    body.comparison_id !== undefined &&
    (typeof body.comparison_id !== "string" || body.comparison_id.length === 0 || body.comparison_id.length > 128)
  ) {
    return "comparison_id must be a short non-empty string";
  }
  return null;
}

export function resolveModels(
  userId: string | undefined,
  body: TriggerPayload
): { error: string } | { model: Model; mtpModel: Model | undefined } {
  // As the target machine sees it (its own reading of its own file), not
  // the shared catalog copy -- see repo.getModelForWorker.
  const model = repo.isModelVisibleTo(userId, body.model_id)
    ? repo.getModelForWorker(body.model_id, body.worker_id)
    : undefined;
  if (!model) {
    return { error: "unknown model_id" };
  }
  // A standalone MTP/draft companion file (see shared/types.ts's
  // isMtpDraftModel) isn't a loadable base model on its own -- the
  // client's model picker already excludes these, but a direct API call
  // could still name one here, so re-check server-side too rather than
  // letting every item in the run fail at the llama.cpp load step. Uses
  // the live-recomputed check rather than trusting metadata.mtp_role
  // alone, so a model registered before a detection-logic fix is still
  // correctly rejected.
  if (isDraftModel(model)) {
    return { error: "model_id refers to a standalone MTP/draft companion file, not a benchmarkable base model" };
  }

  // MTP needs either the base model's own head (Qwen/DeepSeek/GLM-style,
  // baked into the GGUF -- see shared/types.ts's ModelMetadata.mtp_layers)
  // or an explicit companion drafter model (Gemma-4-style, --model-draft).
  // Checked here, before any run/run_items rows exist, same posture as
  // resolveBuildForRun -- a sweep that can't actually run shouldn't
  // leave a permanently-misleading "failed" Test behind.
  let mtpModel: Model | undefined;
  if (body.sweep.mtp.includes("on")) {
    const modelMtpCapable = typeof model.metadata.mtp_layers === "number" && model.metadata.mtp_layers > 0;
    if (!modelMtpCapable) {
      if (!body.mtp_model_id) {
        return {
          error:
            'sweep includes mtp:"on" but this model has no built-in MTP head -- pick an MTP/draft companion model first',
        };
      }
      if (typeof body.mtp_model_id !== "string") {
        return { error: "mtp_model_id must be a string" };
      }
      mtpModel = repo.isModelVisibleTo(userId, body.mtp_model_id)
        ? repo.getModelForWorker(body.mtp_model_id, body.worker_id)
        : undefined;
      if (!mtpModel) {
        return { error: "unknown mtp_model_id" };
      }
      if (!isMtpDraftModel(mtpModel)) {
        return { error: "mtp_model_id does not refer to a registered MTP/draft model" };
      }
    }
  }
  return { model, mtpModel };
}

// Version-skew gates -- dispatch refuses to enqueue a job
// type an older worker would choke on mid-fleet.
export function assertWorkerSupports(body: TriggerPayload, worker: Worker): void {
  const capabilities = new Set(worker.capabilities ?? []);
  if (body.kind === "probe" && !capabilities.has("probe-v1")) {
    throw new ConflictError("that machine runs an older worker build — update it to probe on this model.");
  }
  // The frontier mode measures one boundary per context stop rather than a
  // single placement; a worker that never heard of it would run no rungs at
  // all and report a probe that "converged" on nothing.
  if (body.kind === "probe" && body.probe?.mode === "frontier" && !capabilities.has("probe-frontier-v1")) {
    throw new ConflictError(
      "that machine runs an older worker build — update it to map context against layers on this model."
    );
  }
  if (body.kind === "quality" && !capabilities.has("quality-v1")) {
    throw new ConflictError("that machine runs an older worker build — update it to measure quality on this model.");
  }
  if (body.curve_point && !capabilities.has("curve-v1")) {
    throw new ConflictError(
      "that machine runs an older worker build — update it to measure context curves on this model."
    );
  }
  if (body.knee && !capabilities.has("curve-v1")) {
    throw new ConflictError(
      "that machine runs an older worker build — update it to measure a concurrency knee on this model."
    );
  }
  if (body.kind === "fit" && !capabilities.has("fit-map-v1")) {
    throw new ConflictError(
      "that machine runs an older worker build — update it to map context against layers with llama-fit-params."
    );
  }
  if (body.speed_run && !capabilities.has("speed-run-v1")) {
    throw new ConflictError(
      "that machine runs an older worker build — update it to run the baseline and confirm speed tests."
    );
  }
  // An older worker would silently measure -b 2048 -ub 512 for every
  // candidate, so batch sizes are refused rather than mislabelled.
  const speedCands: unknown = body.speed_run?.candidates;
  if (
    Array.isArray(speedCands) &&
    speedCands.some((c) => c && typeof c === "object" && hasBatchArgs(c as { b?: number; ub?: number })) &&
    !capabilities.has("speed-batch-v1")
  ) {
    throw new ConflictError("that machine runs an older worker build — update it to measure batch sizes.");
  }
  if (body.thread_sweep && !capabilities.has("thread-sweep-v1")) {
    throw new ConflictError("that machine runs an older worker build — update it to test CPU thread settings.");
  }
  if (body.fill_curve && !capabilities.has("fill-curve-v1")) {
    throw new ConflictError(
      "that machine runs an older worker build — update it to measure prefill along the context fill on this model."
    );
  }
}
