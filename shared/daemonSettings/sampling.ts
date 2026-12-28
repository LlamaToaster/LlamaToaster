// Sampling: applied per request by the gateway, no restart.

import { checkNumber, type BaseDef } from "./common.js";

export type SamplingEndpoint = "chat" | "completions" | "responses" | "messages";

export interface SamplingDef extends BaseDef {
  kind: "int" | "float";
  min: number;
  max: number;
  step?: number;
  /** Disabled position, shown to explain what "off" means. */
  offAt?: number;
  /** Field on /props default_generation_settings.params holding the build's default. */
  defaultField: string;
  /** Request field per endpoint. An endpoint not listed never carries it. */
  fields: Partial<Record<SamplingEndpoint, string>>;
}

// Read back from /slots while in flight on b11609: /v1/messages honours temperature,
// top_k and top_p, and drops the rest. The other three honour everything.
const LLAMA_ONLY = (field: string) => ({ chat: field, completions: field, responses: field });
const ALL_NAMED = (field: string) => ({ chat: field, completions: field, responses: field, messages: field });

export const SAMPLING_SETTINGS: readonly SamplingDef[] = [
  {
    key: "temperature",
    kind: "float",
    min: 0,
    max: 2,
    step: 0.01,
    label: "Temperature",
    defaultField: "temperature",
    fields: ALL_NAMED("temperature"),
    help: "Higher is more random.",
  },
  {
    key: "max_tokens",
    kind: "int",
    min: 1,
    max: 8388608,
    label: "Limit response length",
    defaultField: "n_predict",
    fields: { chat: "max_tokens", completions: "max_tokens", responses: "max_output_tokens" },
    help: "Most tokens to generate. Empty means no limit.",
  },
  {
    key: "seed",
    kind: "int",
    min: -1,
    max: 2147483647,
    label: "Seed",
    defaultField: "seed",
    fields: LLAMA_ONLY("seed"),
    help: "-1 picks a random seed.",
  },
  {
    key: "top_k",
    kind: "int",
    min: 0,
    max: 1000,
    offAt: 0,
    label: "Top K",
    defaultField: "top_k",
    fields: ALL_NAMED("top_k"),
    help: "Sample from the K most likely tokens.",
  },
  {
    key: "top_p",
    kind: "float",
    min: 0,
    max: 1,
    step: 0.01,
    offAt: 1,
    label: "Top P",
    defaultField: "top_p",
    fields: ALL_NAMED("top_p"),
    help: "Sample from the tokens making up this much probability.",
  },
  {
    key: "min_p",
    kind: "float",
    min: 0,
    max: 1,
    step: 0.01,
    offAt: 0,
    label: "Min P",
    defaultField: "min_p",
    fields: LLAMA_ONLY("min_p"),
    help: "Drop tokens below this share of the top token's probability.",
  },
  {
    key: "repeat_penalty",
    kind: "float",
    min: 0,
    max: 3,
    step: 0.01,
    offAt: 1,
    label: "Repeat penalty",
    defaultField: "repeat_penalty",
    fields: LLAMA_ONLY("repeat_penalty"),
    help: "Penalize recently seen tokens.",
  },
  {
    key: "repeat_last_n",
    kind: "int",
    min: -1,
    max: 65536,
    offAt: 0,
    label: "Repeat window",
    defaultField: "repeat_last_n",
    fields: LLAMA_ONLY("repeat_last_n"),
    help: "Tokens the repeat penalty looks back over.",
  },
  {
    key: "presence_penalty",
    kind: "float",
    min: -2,
    max: 2,
    step: 0.01,
    offAt: 0,
    label: "Presence penalty",
    defaultField: "presence_penalty",
    fields: LLAMA_ONLY("presence_penalty"),
    help: "Penalize tokens that appeared at all.",
  },
  {
    key: "frequency_penalty",
    kind: "float",
    min: -2,
    max: 2,
    step: 0.01,
    offAt: 0,
    label: "Frequency penalty",
    defaultField: "frequency_penalty",
    fields: LLAMA_ONLY("frequency_penalty"),
    help: "Penalize tokens by how often they appeared.",
  },
  {
    key: "typical_p",
    kind: "float",
    min: 0,
    max: 1,
    step: 0.01,
    offAt: 1,
    advanced: true,
    label: "Typical P",
    defaultField: "typical_p",
    fields: LLAMA_ONLY("typical_p"),
    help: "Locally typical sampling.",
  },
  {
    key: "top_n_sigma",
    kind: "float",
    min: -1,
    max: 100,
    step: 0.1,
    offAt: -1,
    advanced: true,
    label: "Top N sigma",
    defaultField: "top_n_sigma",
    fields: LLAMA_ONLY("top_n_sigma"),
    help: "Keep tokens within N standard deviations.",
  },
  {
    key: "dynatemp_range",
    kind: "float",
    min: 0,
    max: 5,
    step: 0.01,
    offAt: 0,
    advanced: true,
    label: "Dynamic temperature range",
    defaultField: "dynatemp_range",
    fields: LLAMA_ONLY("dynatemp_range"),
    help: "Vary temperature by this much.",
  },
  {
    key: "dynatemp_exponent",
    kind: "float",
    min: 0,
    max: 10,
    step: 0.01,
    advanced: true,
    label: "Dynamic temperature exponent",
    defaultField: "dynatemp_exponent",
    fields: LLAMA_ONLY("dynatemp_exponent"),
    help: "Shape of the variation.",
  },
  {
    key: "dry_multiplier",
    kind: "float",
    min: 0,
    max: 10,
    step: 0.01,
    offAt: 0,
    advanced: true,
    label: "DRY multiplier",
    defaultField: "dry_multiplier",
    fields: LLAMA_ONLY("dry_multiplier"),
    help: "Strength of the DRY repetition penalty.",
  },
  {
    key: "dry_base",
    kind: "float",
    min: 1,
    max: 10,
    step: 0.01,
    advanced: true,
    label: "DRY base",
    defaultField: "dry_base",
    fields: LLAMA_ONLY("dry_base"),
    help: "Base of the DRY penalty.",
  },
  {
    key: "dry_allowed_length",
    kind: "int",
    min: 0,
    max: 1024,
    advanced: true,
    label: "DRY allowed length",
    defaultField: "dry_allowed_length",
    fields: LLAMA_ONLY("dry_allowed_length"),
    help: "Repeats up to this long go unpenalized.",
  },
  {
    key: "dry_penalty_last_n",
    kind: "int",
    min: -1,
    max: 65536,
    advanced: true,
    label: "DRY window",
    defaultField: "dry_penalty_last_n",
    fields: LLAMA_ONLY("dry_penalty_last_n"),
    help: "Tokens DRY looks back over.",
  },
  {
    key: "xtc_probability",
    kind: "float",
    min: 0,
    max: 1,
    step: 0.01,
    offAt: 0,
    advanced: true,
    label: "XTC probability",
    defaultField: "xtc_probability",
    fields: LLAMA_ONLY("xtc_probability"),
    help: "Chance of cutting the most likely tokens.",
  },
  {
    key: "xtc_threshold",
    kind: "float",
    min: 0,
    max: 1,
    step: 0.01,
    advanced: true,
    label: "XTC threshold",
    defaultField: "xtc_threshold",
    fields: LLAMA_ONLY("xtc_threshold"),
    help: "Tokens above this probability can be cut.",
  },
  {
    key: "mirostat",
    kind: "int",
    min: 0,
    max: 2,
    offAt: 0,
    advanced: true,
    label: "Mirostat",
    defaultField: "mirostat",
    fields: LLAMA_ONLY("mirostat"),
    help: "0 off, 1 Mirostat, 2 Mirostat 2.0. Top K, Top P and Typical P are ignored while on.",
  },
  {
    key: "mirostat_tau",
    kind: "float",
    min: 0,
    max: 100,
    step: 0.01,
    advanced: true,
    label: "Mirostat target entropy",
    defaultField: "mirostat_tau",
    fields: LLAMA_ONLY("mirostat_tau"),
    help: "Tau.",
  },
  {
    key: "mirostat_eta",
    kind: "float",
    min: 0,
    max: 10,
    step: 0.01,
    advanced: true,
    label: "Mirostat learning rate",
    defaultField: "mirostat_eta",
    fields: LLAMA_ONLY("mirostat_eta"),
    help: "Eta.",
  },
];

const SAMPLING_BY_KEY = new Map(SAMPLING_SETTINGS.map((d) => [d.key, d]));

export interface SamplingSettings {
  values: Record<string, number>;
  system_prompt?: string;
  stop?: string[];
  /** Apply over what the client sent, instead of only filling gaps. */
  override_client?: boolean;
}

export const EMPTY_SAMPLING: SamplingSettings = { values: {} };

export const MAX_SYSTEM_PROMPT_CHARS = 65536;
const MAX_STOP_STRINGS = 16;
const MAX_STOP_CHARS = 256;

export function validateSampling(raw: unknown): { sampling: SamplingSettings; errors: string[] } {
  const errors: string[] = [];
  const sampling: SamplingSettings = { values: {} };
  if (raw == null) return { sampling, errors };
  if (typeof raw !== "object" || Array.isArray(raw)) return { sampling, errors: ["sampling must be an object"] };
  const r = raw as Record<string, unknown>;
  if (r.values != null && (typeof r.values !== "object" || Array.isArray(r.values)))
    errors.push("sampling values must be an object");
  for (const [key, value] of Object.entries((r.values ?? {}) as Record<string, unknown>)) {
    const def = SAMPLING_BY_KEY.get(key);
    if (!def) {
      errors.push(`unknown sampling setting: ${key.slice(0, 64)}`);
      continue;
    }
    if (value === null || value === undefined || value === "") continue;
    const { value: n, error } = checkNumber(def.label, value, def);
    if (error) errors.push(error);
    else sampling.values[key] = n as number;
  }
  if (r.system_prompt != null && r.system_prompt !== "") {
    if (typeof r.system_prompt !== "string" || r.system_prompt.length > MAX_SYSTEM_PROMPT_CHARS)
      errors.push("system prompt is too long");
    else sampling.system_prompt = r.system_prompt;
  }
  if (r.stop != null) {
    if (
      !Array.isArray(r.stop) ||
      r.stop.length > MAX_STOP_STRINGS ||
      r.stop.some((s) => typeof s !== "string" || s === "" || s.length > MAX_STOP_CHARS)
    ) {
      errors.push(`stop strings must be at most ${MAX_STOP_STRINGS} non-empty strings of ${MAX_STOP_CHARS} characters`);
    } else if (r.stop.length > 0) sampling.stop = r.stop as string[];
  }
  if (r.override_client != null) {
    if (typeof r.override_client !== "boolean") errors.push("override_client must be true or false");
    else if (r.override_client) sampling.override_client = true;
  }
  return { sampling, errors };
}

/** A request body with the page's sampling settings applied. Pure: the input is
 * left untouched, and with nothing to apply it is returned as it came. */
export function applySampling(
  body: Record<string, unknown>,
  endpoint: SamplingEndpoint,
  s: SamplingSettings | null
): Record<string, unknown> {
  if (!s) return body;
  const out: Record<string, unknown> = { ...body };
  const force = s.override_client === true;
  for (const [key, value] of Object.entries(s.values)) {
    const field = SAMPLING_BY_KEY.get(key)?.fields[endpoint];
    if (field && (force || out[field] === undefined)) out[field] = value;
  }
  if (s.stop) {
    const field = endpoint === "messages" ? "stop_sequences" : endpoint === "responses" ? null : "stop";
    if (field && (force || out[field] === undefined)) out[field] = s.stop;
  }
  if (s.system_prompt) {
    if (endpoint === "chat" && Array.isArray(out.messages)) {
      const hasSystem = out.messages.some((m) => {
        const role = (m as { role?: unknown } | null)?.role;
        return role === "system" || role === "developer";
      });
      if (!hasSystem) out.messages = [{ role: "system", content: s.system_prompt }, ...out.messages];
      else if (force) {
        out.messages = [
          { role: "system", content: s.system_prompt },
          ...out.messages.filter((m) => {
            const role = (m as { role?: unknown } | null)?.role;
            return role !== "system" && role !== "developer";
          }),
        ];
      }
    } else if (endpoint === "messages" && (force || out.system === undefined)) out.system = s.system_prompt;
    else if (endpoint === "responses" && (force || out.instructions === undefined)) out.instructions = s.system_prompt;
  }
  return out;
}
