// The assistant's configuration: provider settings from the environment,
// limits, and which models are in cooldown.

// extra_content.google.thought_signature is Gemini-specific (see the
// thought-signature comment in the /api/ai/chat route's stream loop, routes/ai.ts)
// -- omitted entirely for any other provider's tool calls, which never set it.
export interface AiToolCall {
  id: string;
  function: { name: string; arguments: string };
  extra_content?: { google?: { thought_signature?: string } };
}

export interface AiChatMessage {
  role: "system" | "user" | "assistant" | "tool";
  content: string;
  tool_calls?: AiToolCall[];
  tool_call_id?: string;
}

export interface AiConfig {
  apiKey: string;
  baseUrl: string;
  models: string[];
}

export interface MinimalLogger {
  warn: (obj: Record<string, unknown>, msg: string) => void;
}

export const HF_TOOL_TIMEOUT_MS = 15_000;
// A model that keeps calling tools instead of answering shouldn't hang the
// request forever -- cut it off and surface whatever it's found so far.
export const MAX_TOOL_ROUNDS = 4;

// `??` only falls back on null/undefined, not on "" -- and a blank
// `AI_GLOBAL_DAILY_CAP=` line in a .env file parses to "", not undefined,
// which previously coerced to Number("") === 0 and silently capped the
// assistant at zero requests/day. Treat blank the same as unset.
export function envIntOrDefault(raw: string | undefined, fallback: number): number {
  if (raw === undefined || raw.trim() === "") return fallback;
  return Number(raw);
}

// An unmetered proxy to a paid LLM, with a client-controlled message
// array and up to MAX_TOOL_ROUNDS tool rounds per request, is the
// highest-probability launch-day incident this app has -- one signed-up user
// could drain the operator's provider budget in an afternoon with nothing
// else in place. maxToolRounds is already enforced as MAX_TOOL_ROUNDS above;
// everything else is enforced in the route handler (routes/ai.ts) via
// aiUsageRepo (app/server/src/db/repo.ts), backed by the ai_usage table.
export const AI_LIMITS = {
  perUserPerHour: 30,
  perUserPerDay: 150,
  globalPerDay: envIntOrDefault(process.env.AI_GLOBAL_DAILY_CAP, 2000), // circuit breaker
  maxMessages: 40,
  maxTotalChars: 60_000, // whole conversation, enforced server-side
};

// UTC, matching ai_usage's own (day, hour) bucketing -- deliberately not
// the server's local time, which would make the daily/hourly reset moment
// depend on deploy timezone.
export function utcDayAndHour(now: number): { day: string; hour: number } {
  const d = new Date(now);
  return { day: d.toISOString().slice(0, 10), hour: d.getUTCHours() };
}

// Read fresh on every call (not cached at module load) -- these come from
// .env (see index.ts's process.loadEnvFile()), which is optional, so the
// assistant simply reports "not configured" rather than failing to boot when
// it's absent.
//
// AI_MODEL is a comma-separated priority list ("first,second,third") -- see
// callProviderWithFallback (ai/provider.ts) for how the list is walked and models that
// fail are put in cooldown.
export function aiConfig(): AiConfig | null {
  const apiKey = process.env.AI_API_KEY;
  const baseUrl = process.env.AI_BASE_URL;
  const rawModel = process.env.AI_MODEL;
  if (!apiKey || !baseUrl || !rawModel) return null;
  const models = rawModel
    .split(",")
    .map((m) => m.trim())
    .filter(Boolean);
  if (models.length === 0) return null;
  return { apiKey, baseUrl, models };
}

// How long a model that failed every attempt is skipped for, before the
// priority list is given another chance to use it -- module-level (not
// per-request) so the cooldown is actually shared across requests, and reset
// on process restart. "google/gemma-4-31b-it:free,google/gemma-4-26b-a4b-it:free,openrouter/free"
// with a bad first entry means every request eats the full fallback chain
// otherwise.
// X-Accel-Buffering: nginx would otherwise buffer the stream and deliver the
// reply in one piece at the end (app/deploy/nginx.conf also turns
// buffering off for this route).
export const SSE_HEADERS = {
  "content-type": "text/event-stream",
  "cache-control": "no-cache",
  "x-accel-buffering": "no",
};

export const MODEL_COOLDOWN_MS = 15 * 60 * 1000;
// Per-attempt timeout, not overall -- "a couple of requests with a timeout"
// means each attempt gets its own clock, not one budget shared across
// retries and fallbacks.
export const MODEL_ATTEMPT_TIMEOUT_MS = 12_000;
export const MODEL_ATTEMPTS_PER_MODEL = 2;

export const modelCooldownUntil = new Map<string, number>();

// Priority order, with anything still cooling down pushed out of the way --
// unless *everything* is cooling down, in which case ignore cooldowns
// entirely rather than fail the request outright (a stale cooldown shouldn't
// be able to take the assistant down completely).
export function candidateModels(models: string[]): string[] {
  const now = Date.now();
  const available = models.filter((m) => (modelCooldownUntil.get(m) ?? 0) <= now);
  return available.length > 0 ? available : models;
}
