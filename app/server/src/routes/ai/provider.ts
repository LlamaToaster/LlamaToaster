// Calling the OpenAI-compatible provider: model fallback, errors, and the SSE stream.

import {
  MODEL_ATTEMPTS_PER_MODEL,
  MODEL_ATTEMPT_TIMEOUT_MS,
  MODEL_COOLDOWN_MS,
  candidateModels,
  modelCooldownUntil,
  type AiChatMessage,
  type AiConfig,
  type MinimalLogger,
} from "./config.js";
import { TOOLS } from "./tools.js";

// Tries each model in priority order (first, second, third, ...), skipping
// any still in cooldown from a recent failure. Each model gets up to
// MODEL_ATTEMPTS_PER_MODEL attempts, each bounded by MODEL_ATTEMPT_TIMEOUT_MS
// -- a model that exhausts its attempts is put in cooldown for
// MODEL_COOLDOWN_MS and the next model in the list is tried. A 401/403 is
// treated as an API-key problem (applies to every model on this provider,
// not this one specifically) and returned immediately without burning
// through the rest of the list.
export async function callProviderWithFallback(
  config: AiConfig,
  messages: AiChatMessage[],
  toolChoice: "required" | "auto",
  outerSignal: AbortSignal,
  log: MinimalLogger
): Promise<{ upstream: Response; model: string }> {
  const models = candidateModels(config.models);
  let lastResponse: Response | null = null;
  let lastError: unknown;

  for (const model of models) {
    for (let attempt = 0; attempt < MODEL_ATTEMPTS_PER_MODEL; attempt++) {
      if (outerSignal.aborted) throw new DOMException("aborted", "AbortError");

      const timeoutController = new AbortController();
      const timeout = setTimeout(() => timeoutController.abort(), MODEL_ATTEMPT_TIMEOUT_MS);
      const onOuterAbort = () => timeoutController.abort();
      outerSignal.addEventListener("abort", onOuterAbort);

      try {
        const upstream = await callProvider(config, model, messages, toolChoice, timeoutController.signal);
        if (upstream.ok) {
          modelCooldownUntil.delete(model);
          return { upstream, model };
        }
        if (upstream.status === 401 || upstream.status === 403) return { upstream, model };

        // Read the body now, not just the status -- every attempt but the
        // very last one used to get its body silently .cancel()ed here,
        // discarded before anything ever logged it, so a failure on model 1
        // or 2 of a 3-model list only ever showed up as a bare status code
        // with no way to tell "model not found" apart from "bad request
        // shape" apart from "provider outage". Rebuild a fresh Response from
        // the captured text so the rest of this function's (and the route
        // handler's) `upstream.text()`/`.status`/`.ok` reads still work
        // exactly as before if this ends up being the one ultimately
        // returned to the caller.
        const bodyText = await upstream.text().catch(() => "");
        lastResponse?.body?.cancel().catch(() => {});
        lastResponse = new Response(bodyText, {
          status: upstream.status,
          statusText: upstream.statusText,
          headers: upstream.headers,
        });
        log.warn(
          { model, attempt, status: upstream.status, body: bodyText.slice(0, 2000) },
          "ai chat: model attempt failed"
        );
      } catch (err) {
        if (outerSignal.aborted) throw err;
        lastError = err;
        log.warn(
          { model, attempt, err: err instanceof Error ? err.message : String(err) },
          "ai chat: model attempt errored"
        );
      } finally {
        clearTimeout(timeout);
        outerSignal.removeEventListener("abort", onOuterAbort);
      }
    }

    modelCooldownUntil.set(model, Date.now() + MODEL_COOLDOWN_MS);
    log.warn({ model, cooldownMs: MODEL_COOLDOWN_MS }, "ai chat: model exhausted retries, entering cooldown");
  }

  if (lastResponse) return { upstream: lastResponse, model: models[models.length - 1] };
  throw lastError ?? new Error("no configured AI models are available");
}

// Providers report errors as either {"error": "message"} or (OpenAI-style)
// {"error": {"message": "..."}} -- unwrap to a single string either way so
// the client only ever has to deal with the one shape the rest of this
// app's routes already use, instead of double-encoding the raw upstream body
// inside a JSON string field.
export function extractProviderErrorMessage(body: string): string {
  try {
    const parsed = JSON.parse(body) as { error?: { message?: string } | string };
    if (typeof parsed.error === "string") return parsed.error;
    if (parsed.error?.message) return parsed.error.message;
  } catch {
    /* not JSON -- use the raw body */
  }
  return body;
}

export function isValidMessages(value: unknown): value is AiChatMessage[] {
  return (
    Array.isArray(value) &&
    value.length > 0 &&
    value.every(
      (m) =>
        m &&
        typeof m === "object" &&
        (m.role === "system" || m.role === "user" || m.role === "assistant") &&
        typeof m.content === "string"
    )
  );
}

async function callProvider(
  config: AiConfig,
  model: string,
  messages: AiChatMessage[],
  toolChoice: "required" | "auto",
  signal: AbortSignal
): Promise<Response> {
  return fetch(`${config.baseUrl.replace(/\/+$/, "")}/chat/completions`, {
    method: "POST",
    headers: {
      "content-type": "application/json",
      authorization: `Bearer ${config.apiKey}`,
    },
    body: JSON.stringify({ model, messages, tools: TOOLS, tool_choice: toolChoice, stream: true }),
    signal,
  });
}

interface StreamDeltaToolCall {
  index?: number;
  id?: string;
  function?: { name?: string; arguments?: string };
  extra_content?: { google?: { thought_signature?: string } };
}

interface StreamChunk {
  choices?: { delta?: { content?: string | null; tool_calls?: StreamDeltaToolCall[] } }[];
  error?: { message?: string };
}

// Parses an OpenAI-compatible SSE stream into JSON-decoded events, same
// "data: {...}" / "data: [DONE]" framing the client (aiChat.ts) already
// parses -- this just does it server-side so a provider's own stream can be
// re-emitted to the browser as it arrives instead of being buffered whole.
export async function* iterSseEvents(body: ReadableStream<Uint8Array>): AsyncGenerator<StreamChunk> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) return;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() ?? "";
      for (const rawLine of lines) {
        const line = rawLine.trim();
        if (!line.startsWith("data:")) continue;
        const data = line.slice(5).trim();
        if (data === "[DONE]") return;
        if (!data) continue;
        try {
          yield JSON.parse(data) as StreamChunk;
        } catch {
          continue; // partial/malformed chunk -- keep reading rather than aborting the stream
        }
      }
    }
  } finally {
    reader.releaseLock();
  }
}
