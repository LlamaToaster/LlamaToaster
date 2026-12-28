// Checks the block that describes a special measurement: probe, quality, fit
// map, speed run, thread sweep, concurrency knee, fill curve or context curve.
import { CACHE_TYPE_VALUES, isKnownCacheType } from "../../../../../shared/engineSpec.js";
import { validateFillCurveSpec } from "../../../../../shared/fillCurve.js";
import { validateFitMapSpec } from "../../../../../shared/optimizeFlow.js";
import {
  isProbeGranularity,
  isProbeMode,
  PROBE_GRANULARITIES,
  PROBE_MODES,
} from "../../../../../shared/probeLadder.js";
import { validateSpeedRunSpec, validateThreadSweepSpec } from "../../../../../shared/speedRun.js";
import { MAX_AXIS_VALUES, MAX_REPEATS, MIN_REPEATS } from "../../../../../shared/types.js";
import type { CurvePointSpec, Model, ProbeTriggerSpec, TriggerPayload } from "../../../../../shared/types.js";
import { DATASET_HASH_RE, MAX_PROBE_CTX, MIN_PROBE_CTX } from "../measurements.js";
import type { ExpandedSweep } from "./sweepPayload.js";

// Optimization flow step 2 -- the placement ladder, stops, seeds and caps a
// frontier probe may carry (see ProbeTriggerSpec.ladder). Bounded so a payload
// can't make the worker search an absurd axis.
const MAX_LADDER_STATES = 4096;
function validateProbeLadderExtras(p: ProbeTriggerSpec): string | null {
  const any = p.ladder !== undefined || p.ctx_stops !== undefined || p.seed !== undefined || p.cap !== undefined;
  if (any && p.mode !== "frontier") return "probe.ladder/ctx_stops/seed/cap need mode frontier";
  let axisMax = 4096;
  if (p.ladder !== undefined) {
    if (!Array.isArray(p.ladder) || p.ladder.length < 2 || p.ladder.length > MAX_LADDER_STATES) {
      return `probe.ladder must list 2..${MAX_LADDER_STATES} placement states`;
    }
    for (const st of p.ladder) {
      if (
        !st ||
        (st.phase !== "dense" && st.phase !== "expert") ||
        !Number.isInteger(st.ngl) ||
        st.ngl < 0 ||
        st.ngl > 4096 ||
        !Number.isInteger(st.expertsGpu) ||
        st.expertsGpu < 0 ||
        st.expertsGpu > 4096 ||
        !["none", "ATTN", "UP", "GATE"].includes(st.boundary)
      ) {
        return "probe.ladder contains an invalid placement state";
      }
    }
    axisMax = p.ladder.length - 1;
  }
  if (p.ctx_stops !== undefined) {
    if (!Array.isArray(p.ctx_stops) || p.ctx_stops.length === 0 || p.ctx_stops.length > 16)
      return "probe.ctx_stops must list 1..16 contexts";
    if (!p.ctx_stops.every((c) => Number.isInteger(c) && c >= 1024 && c <= 4_194_304))
      return "probe.ctx_stops must be integers in [1024, 4194304]";
  }
  for (const [name, map] of [
    ["seed", p.seed],
    ["cap", p.cap],
  ] as const) {
    if (map === undefined) continue;
    if (!map || typeof map !== "object" || Array.isArray(map))
      return `probe.${name} must be an object keyed by context`;
    const entries = Object.entries(map);
    if (entries.length > 16) return `probe.${name} has too many entries`;
    for (const [k, v] of entries) {
      if (!/^\d{3,7}$/.test(k) || !Number.isInteger(v) || v < 0 || v > axisMax)
        return `probe.${name} values must be integers in [0, ${axisMax}]`;
    }
  }
  if (p.fa !== undefined && p.fa !== "on" && p.fa !== "off") return "probe.fa must be on or off";
  return null;
}

// N2 payload bounds mirror the sweep-axis table -- out-of-bounds yields
// 400, never a silent clamp.
function validateProbeSpec(p: ProbeTriggerSpec): string | null {
  if (!p.placement || typeof p.placement !== "object") {
    return "probe.placement is required";
  }
  if (!Array.isArray(p.kv_pair) || p.kv_pair.length !== 2) {
    return "probe.kv_pair must be [cache_type_k, cache_type_v]";
  }
  if (!Number.isFinite(p.candidate_ctx) || p.candidate_ctx < 256 || p.candidate_ctx > 4_194_304) {
    return "probe.candidate_ctx must be between 256 and 4194304";
  }
  if (!Number.isInteger(p.placement.ngl) || p.placement.ngl < 0 || p.placement.ngl > 1024) {
    return "probe.placement.ngl must be an integer in [0, 1024]";
  }
  if (
    p.placement.n_cpu_moe !== undefined &&
    (!Number.isInteger(p.placement.n_cpu_moe) || p.placement.n_cpu_moe < 0 || p.placement.n_cpu_moe > 1024)
  ) {
    return "probe.placement.n_cpu_moe must be an integer in [0, 1024]";
  }
  const slots = p.placement.slots ?? 1;
  if (!Number.isInteger(slots) || slots < 1 || slots > 64) {
    return "probe.placement.slots must be an integer in [1, 64]";
  }
  for (const t of p.kv_pair) {
    if (!isKnownCacheType(t)) {
      return `probe.kv_pair contains "${String(t)}" -- allowed: ${CACHE_TYPE_VALUES.join(", ")}`;
    }
  }
  // A mode is required: the pre-modes single-axis search and the removed
  // max_gpu/max_context/balanced searches no longer exist, and a worker
  // refuses a probe without a mode it runs. Granularity is still accepted
  // so older clients validate, and ignored.
  if (!isProbeMode(p.mode)) {
    return `probe.mode must be one of ${PROBE_MODES.join(", ")}`;
  }
  const ladderError = validateProbeLadderExtras(p);
  if (ladderError) return ladderError;
  if (p.granularity !== undefined && !isProbeGranularity(p.granularity)) {
    return `probe.granularity must be one of ${PROBE_GRANULARITIES.join(", ")}`;
  }
  return null;
}

// N4 -- ctx_tokens bounds mirror the probe-context table (same MIN/
// MAX_PROBE_CTX the ingestion route validates against); dataset_hash
// must already be pinned since a perplexity number without its corpus
// hash is meaningless.
function validateQualitySpec(q: NonNullable<TriggerPayload["quality"]>): string | null {
  if (!Array.isArray(q.kv_pair) || q.kv_pair.length !== 2) {
    return "quality.kv_pair must be [cache_type_k, cache_type_v]";
  }
  if (!Number.isFinite(q.ctx_tokens) || q.ctx_tokens < MIN_PROBE_CTX || q.ctx_tokens > MAX_PROBE_CTX) {
    return `quality.ctx_tokens must be between ${MIN_PROBE_CTX} and ${MAX_PROBE_CTX}`;
  }
  for (const t of q.kv_pair) {
    if (!isKnownCacheType(t)) {
      return `quality.kv_pair contains "${String(t)}" -- allowed: ${CACHE_TYPE_VALUES.join(", ")}`;
    }
  }
  if (typeof q.dataset_hash !== "string" || !DATASET_HASH_RE.test(q.dataset_hash)) {
    return "quality.dataset_hash must match sha256:<64 lowercase hex>";
  }
  return null;
}

function validateKneeSpec(k: NonNullable<TriggerPayload["knee"]>): string | null {
  if (!Number.isInteger(k.n_prompt) || k.n_prompt < 1 || k.n_prompt > 4_194_304) {
    return "knee.n_prompt must be an integer in [1, 4194304]";
  }
  if (!Number.isInteger(k.n_gen) || k.n_gen < 1 || k.n_gen > 1_048_576) {
    return "knee.n_gen must be an integer in [1, 1048576]";
  }
  if (k.slots !== undefined) {
    if (
      !Array.isArray(k.slots) ||
      k.slots.length === 0 ||
      k.slots.length > MAX_AXIS_VALUES ||
      !k.slots.every((n) => Number.isInteger(n) && n >= 1 && n <= 64)
    ) {
      return "knee.slots must be 1..64 integers, at most " + MAX_AXIS_VALUES;
    }
  }
  if (k.repeats !== undefined && (!Number.isInteger(k.repeats) || k.repeats < MIN_REPEATS || k.repeats > MAX_REPEATS)) {
    return `knee.repeats must be an integer between ${MIN_REPEATS} and ${MAX_REPEATS}`;
  }
  return null;
}

function validateFillCurve(
  spec: NonNullable<TriggerPayload["fill_curve"]>,
  trainedCtx: number | null,
  expanded: ExpandedSweep
): string | null {
  const fillError = validateFillCurveSpec(spec, trainedCtx);
  if (fillError) return fillError;
  // Every curve is one plain llama-server prefill: no speculation, no
  // concurrent slots, no llama-bench KV prefill.
  if (expanded.some((item) => item.mtp !== "off" || item.concurrency !== 1 || item.n_depth !== 0)) {
    return "a fill curve runs with mtp off, concurrency 1 and n_depth 0 -- the fill itself is the depth axis";
  }
  return null;
}

export function curvePointContexts(c: CurvePointSpec): number[] {
  return Array.isArray(c.effective_ctx) ? c.effective_ctx : [c.effective_ctx];
}

function validateCurvePoint(c: CurvePointSpec, trainedCtx: number | null, expanded: ExpandedSweep): string | null {
  // A curve point that generates nothing measures nothing: the worker
  // would start a server per context, ask for zero tokens and store
  // whatever the server reported for a generation that never happened.
  // Observed in production -- "Measure missing points" inherits its
  // grid from the run it was launched from, and a prompt-only grid
  // carries n_gen 0, which produced a five-hour run of unusable
  // generation rows. validateKneeSpec has enforced n_gen >= 1 all
  // along; same rule, same reason. NOT applied to ordinary sweeps,
  // where n_gen 0 is a legitimate prefill-only llama-bench row.
  const effectiveNGen = c.n_gen ?? expanded[0].n_gen;
  if (!Number.isInteger(effectiveNGen) || effectiveNGen < 1 || effectiveNGen > 1_048_576) {
    return (
      "curve_point.n_gen must be an integer in [1, 1048576] -- a context curve measures generation, so it " +
      "cannot inherit a prompt-only grid's n_gen of 0; set curve_point.n_gen explicitly"
    );
  }
  if (c.repeats !== undefined && (!Number.isInteger(c.repeats) || c.repeats < MIN_REPEATS || c.repeats > MAX_REPEATS)) {
    return `curve_point.repeats must be an integer between ${MIN_REPEATS} and ${MAX_REPEATS}`;
  }
  const curveContexts = curvePointContexts(c);
  if (curveContexts.length === 0) {
    return "curve_point.effective_ctx must list at least one context";
  }
  if (curveContexts.length > MAX_AXIS_VALUES) {
    return `curve_point.effective_ctx lists ${curveContexts.length} contexts -- at most ${MAX_AXIS_VALUES} per run`;
  }
  for (const ctx of curveContexts) {
    if (!Number.isFinite(ctx) || ctx < 256 || ctx > 4_194_304) {
      return "curve_point.effective_ctx must be between 256 and 4194304";
    }
    if (trainedCtx != null && ctx > trainedCtx) {
      return `curve_point.effective_ctx exceeds the model's maximum context (${trainedCtx}) -- nothing beyond max ctx can appear as measured`;
    }
  }
  return null;
}

// The first thing wrong with the trigger's measurement block, or null.
export function validateMeasurementSpecs(body: TriggerPayload, model: Model, expanded: ExpandedSweep): string | null {
  const trainedCtx = typeof model.metadata.trained_ctx === "number" ? model.metadata.trained_ctx : null;
  if (body.probe) {
    const err = validateProbeSpec(body.probe);
    if (err) return err;
  }
  if (body.quality) {
    const err = validateQualitySpec(body.quality);
    if (err) return err;
  }
  if (body.fit_map) {
    const err = validateFitMapSpec(body.fit_map, trainedCtx);
    if (err) return err;
  }
  if (body.speed_run) {
    const err = validateSpeedRunSpec(body.speed_run, trainedCtx);
    if (err) return err;
  }
  if (body.thread_sweep) {
    const err = validateThreadSweepSpec(body.thread_sweep);
    if (err) return err;
  }
  if (body.knee) {
    const err = validateKneeSpec(body.knee);
    if (err) return err;
  }
  if (body.fill_curve) {
    const err = validateFillCurve(body.fill_curve, trainedCtx, expanded);
    if (err) return err;
  }
  if (body.curve_point) {
    const err = validateCurvePoint(body.curve_point, trainedCtx, expanded);
    if (err) return err;
  }
  return null;
}
