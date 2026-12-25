// Checks a trigger's sweep and turns it into the list of items to run.
import { CACHE_TYPE_VALUES, isKnownCacheType } from "../../../../shared/engineSpec.js";
import { countSweepItems, expandSweep, validateConcurrencyRule, validateDepthRule } from "../../../../shared/sweep.js";
import { MAX_AXIS_VALUES, MAX_REPEATS, MAX_SWEEP_ITEMS, MIN_REPEATS, WARN_SWEEP_ITEMS } from "../../../../shared/types.js";
import type { TriggerPayload } from "../../../../shared/types.js";

const NUMERIC_SWEEP_FIELDS = [
  "n_prompt",
  "n_gen",
  "threads",
  "n_gpu_layers",
  "batch_size",
  "ubatch_size",
  "n_gpu_layers_draft",
  "n_cpu_moe",
] as const;
const STRING_SWEEP_FIELDS = ["cache_type_k", "cache_type_v", "flash_attn", "mtp"] as const;

function validateSweep(sweep: unknown): string | null {
  if (!sweep || typeof sweep !== "object") return "sweep must be an object";
  const s = sweep as Record<string, unknown>;
  for (const field of NUMERIC_SWEEP_FIELDS) {
    const v = s[field];
    if (
      !Array.isArray(v) ||
      v.length === 0 ||
      !v.every((x) => typeof x === "number" && Number.isFinite(x))
    ) {
      return `sweep.${field} must be a non-empty array of numbers`;
    }
  }
  // §0.5 -- n_depth is an optional axis (legacy payloads omit it entirely).
  const depth = s.n_depth;
  if (depth !== undefined) {
    if (!Array.isArray(depth) || !depth.every((x) => typeof x === "number" && Number.isFinite(x) && x >= 0)) {
      return "sweep.n_depth must be an array of non-negative numbers";
    }
    if (depth.length > MAX_AXIS_VALUES) return `sweep.n_depth has more than ${MAX_AXIS_VALUES} values`;
  }
  // N5 -- concurrent slots; optional, same 1..64 range as knee.slots.
  const concurrency = s.concurrency;
  if (concurrency !== undefined) {
    if (
      !Array.isArray(concurrency) ||
      concurrency.length > MAX_AXIS_VALUES ||
      !concurrency.every((n) => Number.isInteger(n) && n >= 1 && n <= 64)
    ) {
      return `sweep.concurrency must be at most ${MAX_AXIS_VALUES} integers in [1, 64]`;
    }
  }
  for (const field of STRING_SWEEP_FIELDS) {
    const v = s[field];
    if (
      !Array.isArray(v) ||
      v.length === 0 ||
      !v.every((x) => typeof x === "string" && x.length > 0)
    ) {
      return `sweep.${field} must be a non-empty array of non-empty strings`;
    }
    if (v.length > MAX_AXIS_VALUES) return `sweep.${field} has more than ${MAX_AXIS_VALUES} values`;
  }
  for (const [field, values] of [
    ["cache_type_k", s.cache_type_k],
    ["cache_type_v", s.cache_type_v],
  ] as const) {
    if (Array.isArray(values)) {
      for (const v of values) {
        if (!isKnownCacheType(v)) {
          return `sweep.${field} contains "${String(v)}" -- allowed: ${CACHE_TYPE_VALUES.join(", ")}`;
        }
      }
    }
  }
  // Optional coupled (K,V) pairs -- see shared/types.ts's SweepConfig.
  // cache_type_pairs doc comment. Absent/empty leaves the cross-product of
  // cache_type_k x cache_type_v as the only source of KV combos, unchanged.
  if (s.cache_type_pairs !== undefined) {
    if (!Array.isArray(s.cache_type_pairs)) return "sweep.cache_type_pairs must be an array";
    if (s.cache_type_pairs.length > MAX_AXIS_VALUES) {
      return `sweep.cache_type_pairs has more than ${MAX_AXIS_VALUES} values`;
    }
    for (const pair of s.cache_type_pairs) {
      if (!Array.isArray(pair) || pair.length !== 2 || !isKnownCacheType(pair[0]) || !isKnownCacheType(pair[1])) {
        return `sweep.cache_type_pairs must contain [cache_type_k, cache_type_v] pairs -- allowed: ${CACHE_TYPE_VALUES.join(", ")}`;
      }
    }
  }
  for (const field of NUMERIC_SWEEP_FIELDS) {
    const v = s[field] as number[];
    if (Array.isArray(v) && v.length > MAX_AXIS_VALUES) {
      return `sweep.${field} has more than ${MAX_AXIS_VALUES} values`;
    }
  }
  if (typeof s.repeats !== "number" || !Number.isInteger(s.repeats) || s.repeats < MIN_REPEATS || s.repeats > MAX_REPEATS) {
    return `sweep.repeats must be an integer between ${MIN_REPEATS} and ${MAX_REPEATS}`;
  }
  return null;
}

export type ExpandedSweep = ReturnType<typeof expandSweep>;

// The items a sweep stands for, or why it can't run. `warning` goes back with
// a run that was created anyway.
export function expandRequestedSweep(sweep: TriggerPayload["sweep"]): { error: string } | { items: ExpandedSweep; warning?: string } {
  const sweepError = validateSweep(sweep);
  if (sweepError) {
    return { error: sweepError };
  }
  // §0.5 hard cap, counted before expanding: capped axes still multiply
  // out to far more items than memory holds.
  const itemCount = countSweepItems(sweep);
  if (itemCount > MAX_SWEEP_ITEMS) {
    return {
      error: `sweep expands to ${itemCount.toLocaleString("en-US")} items -- the hard cap is ${MAX_SWEEP_ITEMS}. Reduce axis values or split into multiple runs.`,
    };
  }
  // expandSweep silently drops any flash_attn:"off" combo paired with a
  // quantized cache type (llama.cpp refuses those outright -- see its
  // own comment) -- a sweep built entirely out of such combos would
  // otherwise create a Test with zero run_items and nothing to ever mark
  // it finished, rather than surfacing why upfront.
  const items = expandSweep(sweep);
  if (items.length === 0) {
    return {
      error:
        "sweep has no valid combinations -- flash_attn:\"off\" can't be paired with a quantized cache_type_k/cache_type_v (llama.cpp requires flash attention for a quantized KV cache); add flash_attn:\"on\" or use cache_type_k/v:\"f32\"/\"f16\"/\"bf16\"",
    };
  }
  // §0.2 depth rule -- rejection copy names the fix.
  const depthError = validateDepthRule(items);
  if (depthError) return { error: depthError };
  const concurrencyError = validateConcurrencyRule(items);
  if (concurrencyError) return { error: concurrencyError };

  // §0.5 budgets -- the hard cap is checked above; 201-with-warning past
  // WARN_SWEEP_ITEMS.
  let budgetWarning: string | undefined;
  if (items.length > WARN_SWEEP_ITEMS) {
    budgetWarning = `large sweep: ${items.length} items exceeds the ${WARN_SWEEP_ITEMS}-item warning threshold and may take a long time`;
  }
  return { items, warning: budgetWarning };
}
