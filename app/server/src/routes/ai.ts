import type { FastifyInstance } from "fastify";
import { repo } from "../db/repo.js";
import { resolveAuthUser } from "../auth-middleware.js";
import {
  AI_LIMITS,
  MAX_TOOL_ROUNDS,
  SSE_HEADERS,
  aiConfig,
  utcDayAndHour,
  type AiChatMessage,
  type AiToolCall,
} from "./ai/config.js";
import {
  callProviderWithFallback,
  extractProviderErrorMessage,
  isValidMessages,
  iterSseEvents,
} from "./ai/provider.js";
import { runTool } from "./ai/tools.js";
import { SERVER_SYSTEM_PROMPT, buildContextSnapshot } from "./ai/context.js";

export async function aiRoutes(app: FastifyInstance): Promise<void> {
  // Lets the client show "set up the assistant" vs. the chat UI, and which
  // model is active, without ever exposing the key itself. Also surfaces the
  // caller's own remaining quota (when authenticated) so the limit is
  // visible in the chat panel before it bites -- omitted entirely with
  // AUTH_ENABLED off/unauthenticated,
  // since there's no per-user budget to report in that mode.
  app.get("/api/ai/status", async (request) => {
    const config = aiConfig();
    const authed = resolveAuthUser(request);
    const quota = authed
      ? (() => {
          const { day, hour } = utcDayAndHour(Date.now());
          return {
            remainingHour: Math.max(
              0,
              AI_LIMITS.perUserPerHour - repo.aiUsageRepo.getHourCount(authed.user.id, day, hour)
            ),
            remainingDay: Math.max(0, AI_LIMITS.perUserPerDay - repo.aiUsageRepo.getUserDayCount(authed.user.id, day)),
          };
        })()
      : undefined;
    return { configured: config !== null, model: config?.models[0], quota };
  });

  // Proxies to the configured OpenAI-compatible provider so the API key
  // never leaves the server -- the browser only ever talks to this route.
  // Runs a tool-calling loop where every round is itself streamed from the
  // provider (see iterSseEvents in ai/provider.ts): a round that turns out to be tool
  // calls has its fragments reassembled internally and never reaches the
  // client, while a round that's the final answer has its content deltas
  // forwarded live as they arrive, so the reply appears token-by-token
  // instead of all at once after the whole generation finishes.
  app.post<{ Body: { messages?: unknown } }>("/api/ai/chat", async (request, reply) => {
    const config = aiConfig();
    if (!config) {
      return reply.code(501).send({
        error:
          "AI assistant not configured on this server -- set AI_API_KEY, AI_BASE_URL, and AI_MODEL in a .env file at the repo root, then restart the server.",
      });
    }
    const rawMessages = request.body?.messages;
    if (!isValidMessages(rawMessages)) {
      return reply.code(400).send({ error: "messages must be a non-empty array of {role, content}" });
    }

    // The server owns the system prompt -- ANY client-supplied system
    // message is discarded outright, never merged with or allowed to
    // override SERVER_SYSTEM_PROMPT (ai/context.ts). This is what actually makes that
    // instruction enforceable (previously the browser built the whole
    // conversation including the system message, so `curl`ing this endpoint
    // directly could send anything).
    // Rebuilt from role and content only: a client has no business sending the
    // provider anything else (tool_calls, name, ...) under this server's key.
    const userMessages: AiChatMessage[] = rawMessages
      .filter((m) => m.role !== "system")
      .map((m) => ({ role: m.role, content: m.content }));
    if (userMessages.length !== rawMessages.length) {
      request.log.warn(
        { discarded: rawMessages.length - userMessages.length },
        "ai chat: client-supplied system message(s) discarded"
      );
    }

    if (userMessages.length > AI_LIMITS.maxMessages) {
      return reply.code(400).send({ error: `too many messages in this conversation (max ${AI_LIMITS.maxMessages})` });
    }
    const totalChars = userMessages.reduce((sum, m) => sum + m.content.length, 0);
    if (totalChars > AI_LIMITS.maxTotalChars) {
      return reply.code(400).send({ error: `conversation too long (max ${AI_LIMITS.maxTotalChars} characters total)` });
    }

    // Budget: only enforced against a REAL user (ai_usage.user_id has a
    // real FK to users(id) -- there's nothing to attribute usage to with
    // AUTH_ENABLED off, so chat is unmetered in that mode). The global
    // circuit breaker, by contrast,
    // protects the operator's own provider budget regardless of who's
    // calling, so it's checked either way -- it just never accumulates at
    // all with AUTH_ENABLED off, since nothing ever gets recorded.
    const authed = resolveAuthUser(request);
    const { day, hour } = utcDayAndHour(Date.now());
    if (repo.aiUsageRepo.getGlobalDayCount(day) >= AI_LIMITS.globalPerDay) {
      return reply.code(503).send({ error: "the assistant is over its daily budget, try again tomorrow" });
    }
    if (authed) {
      if (repo.aiUsageRepo.getHourCount(authed.user.id, day, hour) >= AI_LIMITS.perUserPerHour) {
        return reply
          .code(429)
          .send({ error: `hourly AI usage limit reached (${AI_LIMITS.perUserPerHour}/hour) -- try again later` });
      }
      if (repo.aiUsageRepo.getUserDayCount(authed.user.id, day) >= AI_LIMITS.perUserPerDay) {
        return reply
          .code(429)
          .send({ error: `daily AI usage limit reached (${AI_LIMITS.perUserPerDay}/day) -- try again tomorrow` });
      }
      repo.aiUsageRepo.recordUsage(authed.user.id, day, hour);
    }

    // Aborts the upstream request if the client disconnects (closes the tab,
    // hits Stop) -- avoids burning the configured provider's quota on a
    // generation nobody's listening to anymore. Deliberately reply.raw (the
    // response socket), not request.raw: the *request* stream's 'close'
    // fires as soon as Fastify finishes reading the incoming body -- long
    // before a response exists -- and would abort every call almost
    // immediately. reply.raw only closes when the client actually stops
    // waiting for the response.
    // Logging below is deliberately metadata-only: round/tool/timing/outcome
    // info, never message content -- no prompt text (system/user/assistant)
    // and no generated reply text ever gets written to the log, only counts,
    // lengths, and structured tool arguments (a search query / repo id, not
    // conversational content).
    const controller = new AbortController();
    const requestStartedAt = Date.now();
    let finished = false;
    reply.raw.on("close", () => {
      controller.abort();
      if (!finished) request.log.info("ai chat: client disconnected before a final answer");
    });

    request.log.info({ messageCount: userMessages.length, authed: authed !== null }, "ai chat: request started");

    // Server-built system message, prepended unconditionally -- see
    // SERVER_SYSTEM_PROMPT's comment in ai/context.ts. buildContextSnapshot is
    // synchronous (direct DB reads, no network round-trip), unlike the
    // client-side version it replaces.
    const conversation: AiChatMessage[] = [
      { role: "system", content: `${SERVER_SYSTEM_PROMPT}\n\n${buildContextSnapshot(authed?.user.id)}` },
      ...userMessages,
    ];

    for (let round = 0; round < MAX_TOOL_ROUNDS; round++) {
      // Round 0 forces a tool call ("required", not "auto") -- left to its own
      // judgment, a model tends to answer straight from training data for
      // anything it feels "confident" about, which for a fast-moving model
      // landscape is exactly the wrong call (e.g. confidently claiming a model
      // that's been out for months "isn't released yet"). Forcing one real
      // lookup up front means every reply is grounded in at least one live
      // fact before the model gets to talk; later rounds go back to "auto" so
      // it can choose to look up more or wrap up.
      const toolChoice = round === 0 ? "required" : "auto";
      const roundStartedAt = Date.now();
      let upstream: Response;
      let usedModel: string;
      try {
        ({ upstream, model: usedModel } = await callProviderWithFallback(
          config,
          conversation,
          toolChoice,
          controller.signal,
          request.log
        ));
      } catch (err) {
        request.log.error({ round, err }, "ai chat: could not reach any configured provider/model");
        return reply.code(502).send({
          error: `Could not reach the AI provider: ${err instanceof Error ? err.message : String(err)}`,
        });
      }

      if (!upstream.ok) {
        const text = await upstream.text().catch(() => "");
        const message = extractProviderErrorMessage(text) || `AI provider returned ${upstream.status}`;
        const prefix =
          upstream.status === 401 || upstream.status === 403 ? "AI provider rejected the configured API key: " : "";
        request.log.error(
          { round, model: usedModel, status: upstream.status, text },
          "ai chat: provider returned an error"
        );
        return reply.code(upstream.status || 502).send({ error: `${prefix}${message}` });
      }
      if (!upstream.body) {
        request.log.error({ round, model: usedModel }, "ai chat: provider returned no response body");
        return reply.code(502).send({ error: "AI provider returned an empty response" });
      }

      // Accumulated across this round's stream: tool_calls arrive in
      // fragments (id/name only on their first chunk, arguments dribbled in
      // piece by piece, keyed by index) that have to be reassembled before
      // they're runnable, same as the OpenAI streaming tool-call contract
      // generally. Content, by contrast, is forwarded to the client the
      // moment it arrives (see streamingToClient below) -- that's the whole
      // point of streaming a round that turns out to be the final answer.
      let content = "";
      const toolCallFragments = new Map<
        string,
        { id: string; name: string; arguments: string; thoughtSignature?: string }
      >();
      let lastFragmentKey: string | null = null;
      let streamingToClient = false;

      try {
        for await (const chunk of iterSseEvents(upstream.body)) {
          if (chunk.error?.message) throw new Error(chunk.error.message);
          const delta = chunk.choices?.[0]?.delta;
          if (!delta) continue;

          if (delta.tool_calls) {
            for (const tc of delta.tool_calls) {
              let key: string = typeof tc.index === "number" ? `idx:${tc.index}` : (lastFragmentKey ?? "idx:0");
              const existing = toolCallFragments.get(key);
              // A key already holding a fragment with a *different* call id
              // than this chunk means two distinct parallel tool calls
              // collided on the same (or missing) index -- observed with
              // Gemini's parallel tool calls via an OpenAI-compat shim, which
              // stamps every call in a round with index 0/undefined instead
              // of unique indices. Left alone, their arguments get appended
              // together into one invalid JSON blob (e.g.
              // `{"query":"a"}{"query":"b"}`), which the provider then
              // rejects wholesale on the next round once that malformed tool
              // call is echoed back in the conversation history. Re-key by
              // the call's own id -- still unique even when index isn't --
              // so each call gets its own fragment.
              if (existing && tc.id && existing.id && existing.id !== tc.id) {
                key = `id:${tc.id}`;
              }
              lastFragmentKey = key;

              const fragment = toolCallFragments.get(key) ?? { id: "", name: "", arguments: "" };
              if (tc.id) fragment.id = tc.id;
              if (tc.function?.name) fragment.name = tc.function.name;
              if (tc.function?.arguments) fragment.arguments += tc.function.arguments;
              // Gemini attaches a per-call thought_signature that must be
              // echoed back verbatim on this same tool call in the next
              // round's assistant message, or Gemini 3 rejects the request
              // with "Function call is missing a thought_signature" -- see
              // https://ai.google.dev/gemini-api/docs/thinking#signatures.
              // Captured the same way id/name are (last non-empty value
              // wins) since it arrives as one opaque blob, not chunked.
              if (tc.extra_content?.google?.thought_signature) {
                fragment.thoughtSignature = tc.extra_content.google.thought_signature;
              }
              toolCallFragments.set(key, fragment);
            }
          }

          // Guarded on toolCallFragments.size === 0: a correctly-implemented
          // OpenAI-compatible provider never mixes content and tool_calls
          // within one message, but if one somehow did, committing to
          // streaming raw content to the browser and then trying to run
          // tools instead would mean writing a second HTTP response onto an
          // already-hijacked socket. Once we've started forwarding content
          // for this round, that round is the final answer, full stop.
          if (typeof delta.content === "string" && delta.content.length > 0 && toolCallFragments.size === 0) {
            content += delta.content;
            if (!streamingToClient) {
              streamingToClient = true;
              finished = true;
              // reply.hijack() takes the raw socket over from Fastify
              // entirely, so headers must go straight on reply.raw --
              // reply.header() only buffers into Fastify's own header store,
              // which is flushed by reply.send(), which we never call on
              // this path.
              reply.hijack();
              reply.raw.writeHead(200, SSE_HEADERS);
              // Lets the client attribute this reply to the model that
              // actually produced it (fallback chains mean that isn't always
              // config.models[0]) -- sent once, before any content delta.
              reply.raw.write(`data: ${JSON.stringify({ model: usedModel })}\n\n`);
            }
            reply.raw.write(`data: ${JSON.stringify({ choices: [{ delta: { content: delta.content } }] })}\n\n`);
          }
        }
      } catch (err) {
        if (controller.signal.aborted) return; // client disconnected -- nothing left to tell it
        request.log.error({ round, err }, "ai chat: error while streaming from provider");
        if (streamingToClient) {
          try {
            reply.raw.write(
              `data: ${JSON.stringify({ error: { message: err instanceof Error ? err.message : String(err) } })}\n\n`
            );
            reply.raw.end();
          } catch {
            /* socket already gone */
          }
          return;
        }
        return reply.code(502).send({
          error: `AI provider stream failed: ${err instanceof Error ? err.message : String(err)}`,
        });
      }

      const roundLatencyMs = Date.now() - roundStartedAt;

      if (toolCallFragments.size > 0 && !streamingToClient) {
        const toolCalls: AiToolCall[] = Array.from(toolCallFragments.values()).map((tc) => ({
          id: tc.id,
          function: { name: tc.name, arguments: tc.arguments },
          ...(tc.thoughtSignature ? { extra_content: { google: { thought_signature: tc.thoughtSignature } } } : {}),
        }));
        request.log.info(
          { round, model: usedModel, toolChoice, roundLatencyMs, toolCallCount: toolCalls.length },
          "ai chat: round produced tool calls"
        );
        conversation.push({ role: "assistant", content, tool_calls: toolCalls });
        for (const call of toolCalls) {
          const toolStartedAt = Date.now();
          request.log.info(
            { round, tool: call.function.name, args: call.function.arguments },
            "ai chat: tool call started"
          );
          const result = await runTool(call.function.name, call.function.arguments, authed?.user.id);
          const isError = Boolean(result && typeof result === "object" && "error" in result);
          request.log.info(
            { round, tool: call.function.name, toolLatencyMs: Date.now() - toolStartedAt, ok: !isError },
            "ai chat: tool call finished"
          );
          conversation.push({ role: "tool", tool_call_id: call.id, content: JSON.stringify(result) });
        }
        continue; // let the model see the tool results and respond again
      }

      // Final answer -- either it streamed content above, or the provider
      // sent an empty round (no content, no tool_calls); either way this
      // round ends the request.
      if (!streamingToClient) {
        finished = true;
        reply.hijack();
        reply.raw.writeHead(200, SSE_HEADERS);
        reply.raw.write(`data: ${JSON.stringify({ model: usedModel })}\n\n`);
        reply.raw.write(`data: ${JSON.stringify({ choices: [{ delta: { content: "" } }] })}\n\n`);
      }
      const totalLatencyMs = Date.now() - requestStartedAt;
      request.log.info(
        { round, model: usedModel, toolChoice, roundLatencyMs, totalLatencyMs, contentLength: content.length },
        "ai chat: request completed with a final answer"
      );
      reply.raw.write("data: [DONE]\n\n");
      reply.raw.end();
      return;
    }

    request.log.warn(
      { rounds: MAX_TOOL_ROUNDS, totalLatencyMs: Date.now() - requestStartedAt },
      "ai chat: gave up after max tool-call rounds without a final answer"
    );
    finished = true;
    reply.hijack();
    reply.raw.writeHead(200, SSE_HEADERS);
    reply.raw.write(
      `data: ${JSON.stringify({ choices: [{ delta: { content: "(stopped after several tool calls without a final answer -- try rephrasing.)" } }] })}\n\n`
    );
    reply.raw.write("data: [DONE]\n\n");
    reply.raw.end();
  });
}
