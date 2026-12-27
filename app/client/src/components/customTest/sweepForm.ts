// The sweep the Custom Test form edits: empty and offered values, and checks on one that comes from outside.

import type { WorkloadShape } from "../../goals";
import type { SweepConfig } from "../../types";

export type Sweep = Omit<SweepConfig, "model_id">;

// Shown only until a model+worker pairing is picked (fields are disabled
// until then -- see CustomTest.tsx's fieldset) or once one is picked with no
// remembered sweep for it. Deliberately empty rather than pre-filled with
// opinionated numbers: the user asked not to see default values that look
// chosen but aren't, especially while the controls are still disabled.
export const EMPTY_SWEEP: Sweep = {
  n_prompt: [],
  n_gen: [],
  threads: [],
  n_gpu_layers: [],
  batch_size: [],
  ubatch_size: [],
  cache_type_k: [],
  cache_type_v: [],
  flash_attn: [],
  mtp: [],
  n_gpu_layers_draft: [],
  n_cpu_moe: [],
  repeats: 1,
};

// Sorted biggest to smallest (bits per weight): f32 (32) -> bf16/f16 (16) ->
// q8_0 (8) -> q5_1/q5_0 (~5) -> q4_1/q4_0/iq4_nl (~4) -- llama.cpp's full
// accepted set for --cache-type-k/-ctk and --cache-type-v/-ctv.
export const CACHE_TYPES = ["f32", "bf16", "f16", "q8_0", "q5_1", "q5_0", "q4_1", "q4_0", "iq4_nl"];
export const FLASH_ATTN_OPTIONS = ["on", "off"];
// "off" first (not "on" like FLASH_ATTN_OPTIONS above) -- sanitizeSweep below
// falls back to options[0] for an empty/invalid value, and unlike flash
// attention, "on" isn't a safe universal default (most models have no MTP
// head at all), so the fallback must land on "off".
export const MTP_OPTIONS = ["off", "on"];

// Toggle-group option sets for the sweep's string-enum fields, used to
// sanitize a remembered sweep on load below.
const STRING_FIELD_OPTIONS = {
  cache_type_k: CACHE_TYPES,
  cache_type_v: CACHE_TYPES,
  flash_attn: FLASH_ATTN_OPTIONS,
  mtp: MTP_OPTIONS,
} as const;

// Drops values that no longer match a field's valid options -- guards against
// a stray/invalid value (e.g. from a past seeding bug, or an option set that's
// since changed) getting permanently stuck in a remembered sweep, since
// ToggleChipGroup can only ever toggle off a value it renders a button for.
// `cleaned[field] ?? []` matters here specifically for "mtp": a sweep
// remembered in localStorage before this field existed has no "mtp" key at
// all, so without the fallback this would throw calling .filter on undefined.
export function sanitizeSweep(sweep: Sweep): Sweep {
  const cleaned = { ...sweep };
  for (const field of Object.keys(STRING_FIELD_OPTIONS) as (keyof typeof STRING_FIELD_OPTIONS)[]) {
    const validOptions: readonly string[] = STRING_FIELD_OPTIONS[field];
    const filtered = (cleaned[field] ?? []).filter((v) => validOptions.includes(v));
    cleaned[field] = filtered.length > 0 ? filtered : [validOptions[0]];
  }
  // Same missing-key issue as "mtp" above, but for a numeric field a remembered
  // sweep predating it -- falls back to the same [0] "not applicable yet"
  // placeholder the page's initial-seed effect uses, which the draftLayerCount
  // effect then upgrades once a draft model is actually picked.
  if (!cleaned.n_gpu_layers_draft || cleaned.n_gpu_layers_draft.length === 0) {
    cleaned.n_gpu_layers_draft = [0];
  }
  // Same "not applicable yet" placeholder story as n_gpu_layers_draft above,
  // for a remembered sweep predating this field.
  if (!cleaned.n_cpu_moe || cleaned.n_cpu_moe.length === 0) {
    cleaned.n_cpu_moe = [0];
  }
  return cleaned;
}

// llama-bench's -b/-ub both take a plain integer with no enforced enum --
// these are the conventional power-of-two steps its own docs/examples sweep
// over (e.g. "-b 128,256,512,1024"), spanning from well below the -ub
// default (512) to well above the -b default (2048). uBatch is capped lower
// since it must stay ≤ batch size (its own default is already 4x smaller).
export const BATCH_SIZE_PRESETS = [32, 64, 128, 256, 512, 1024, 2048, 4096];
export const UBATCH_SIZE_PRESETS = [32, 64, 128, 256, 512, 1024, 2048];

// The workload picker (shared/goals.ts's WORKLOAD_WEIGHTS) only reweights
// already-measured PP/TG into a score -- it never touched what actually got
// swept, so a "docs" score could silently be a "chat"-sized prompt reweighted
// rather than a real long-prompt measurement. This maps each workload shape
// to sizes drawn from the SAME chips already offered above, so applying one
// is never a value the user couldn't have picked by hand -- just a shortcut
// to the pair that matches the shape's own premise. -n is held at 256 across
// all three (longer than the old 128 default -- a more stable TG sample, and
// directly comparable across workloads since only -p varies); -p climbs
// 512 -> 1024 -> 4096 as prompts get more document-like. 512 rather than a
// shorter chat prompt: fixed per-call overhead dominates -p below ~512,
// making shorter PP readings noisier, not more "chat-like".
export const WORKLOAD_SIZE_PRESETS: Record<WorkloadShape, { n_prompt: number[]; n_gen: number[] }> = {
  chat: { n_prompt: [512], n_gen: [256] },
  docs: { n_prompt: [4096], n_gen: [256] },
  even: { n_prompt: [1024], n_gen: [256] },
};

// Ceilings used until the real number is known -- unreachable/predates-hardware-
// reporting worker, or a model registered before GGUF layer-count parsing
// existed. Matches the old static "999 offloads everything" convention this
// page used before it could read a model's actual layer count.
export const NGL_FALLBACK_MAX = 999;
export const THREADS_FALLBACK_MAX = 64;

const NUMERIC_FIELDS = [
  "n_prompt",
  "n_gen",
  "threads",
  "n_gpu_layers",
  "batch_size",
  "ubatch_size",
  "n_gpu_layers_draft",
  "n_cpu_moe",
] as const;
const STRING_FIELDS = ["cache_type_k", "cache_type_v", "flash_attn", "mtp"] as const;

// Quick client-side shape check so a bad "Apply JSON" fails fast with a
// specific message -- the server (routes/tests/sweepPayload.ts's validateSweep) remains
// the actual source of truth and re-validates on submit regardless.
export function validateSweepShape(s: unknown): string | null {
  if (!s || typeof s !== "object") return "sweep must be an object";
  const obj = s as Record<string, unknown>;
  for (const f of NUMERIC_FIELDS) {
    const v = obj[f];
    if (!Array.isArray(v) || v.length === 0 || !v.every((x) => typeof x === "number" && Number.isFinite(x))) {
      return `${f} must be a non-empty array of numbers`;
    }
  }
  for (const f of STRING_FIELDS) {
    const v = obj[f];
    if (!Array.isArray(v) || v.length === 0 || !v.every((x) => typeof x === "string" && x.length > 0)) {
      return `${f} must be a non-empty array of strings`;
    }
  }
  if (typeof obj.repeats !== "number" || !Number.isInteger(obj.repeats) || obj.repeats < 1) {
    return "repeats must be a positive integer";
  }
  return null;
}

export function field<K extends keyof Sweep>(
  sweep: Sweep,
  setSweep: (updater: (s: Sweep) => Sweep) => void,
  key: K
) {
  return {
    value: sweep[key],
    onChange: (value: Sweep[K]) => setSweep((s) => ({ ...s, [key]: value })),
  };
}

export const inputCls =
  "rounded-lg border border-border bg-surface px-3 py-1.5 text-fg outline-none focus:border-accent";
