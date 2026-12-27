// One streamed request to llama-server, and the retries when the server rejects its own output.

import type { BenchLogger } from "../bench.js";
import { buildPromptTokens, type FillerBlocks } from "../fillerPrompt.js";
import type { StreamSample } from "../loadDriver.js";

// --- One streamed request ---------------------------------------------------

export interface StreamedRequestInput {
  port: number;
  promptTokens: number[];
  nPredict: number;
  cachePrompt: boolean;
  slot?: number;
  signal?: AbortSignal;
  /**
   * GBNF constraining what may be sampled. Only ever set by the last-resort
   * retry below, and only for a model that cannot otherwise produce a
   * parseable response at all -- constrained sampling has its own cost, so a
   * reading measured this way is not directly comparable with an
   * unconstrained one.
   */
  grammar?: string;
}

// Thrown when llama-server accepts a /completion request (HTTP 200, stream
// opens normally) but then emits an `{"error":...}` SSE frame mid-stream
// instead of real content -- e.g. its chat-format output validator rejecting
// the model's own generated text. Distinct from a thrown network/HTTP error
// so callers (the N2 ladder) can tell "this model can't generate through
// this endpoint at all" apart from an ordinary too-slow/OOM candidate and
// stop trying further placements instead of re-discovering the same failure
// at every rung.
export class LlamaServerOutputError extends Error {
  constructor(
    message: string,
    /** llama-server's own error text, unmodified -- kept for the log even
     * when `message` above has been rewritten into something readable. */
    public readonly rawMessage: string
  ) {
    super(message);
    this.name = "LlamaServerOutputError";
  }
}

// The one signature we've actually root-caused: llama.cpp's chat-output PEG
// parser hard-failing the whole response over a single invalid-UTF-8 byte in
// the generated text (ggml-org/llama.cpp#25072 -- see fillerPrompt.ts for the
// mechanism and why no server flag or request field makes it tolerant).
//
// The usual cause was our OWN filler prompt, which used to be built from raw
// single-byte token ids and reliably provoked byte-fragment output; that is
// fixed at the source in fillerPrompt.ts. This stays as the guard for the
// residual case (a model that emits an invalid byte anyway -- observed on MTP
// builds), and anything that is not this signature gets a plainer fallback
// rather than falsely claiming this diagnosis.
function describeLlamaServerError(rawMessage: string): string {
  if (/does not match the expected .*format/i.test(rawMessage)) {
    return (
      "llama-server rejected this model's generated output as invalid: llama.cpp's chat-output parser fails a whole " +
      "response over one invalid UTF-8 byte, and no server flag disables that check (ggml-org/llama.cpp#25072). " +
      "This is an upstream llama.cpp limitation, not a hardware or configuration problem."
    );
  }
  return `llama-server reported an error during generation: ${rawMessage}`;
}

// --- Recovering from the parser failure -------------------------------------
//
// Three attempts, each with a different prompt, then one grammar-constrained
// attempt as a last resort. Mirrors the MTP path's ladder (serverBench.ts) --
// which the context tests never had: before this, a single
// LlamaServerOutputError propagated straight out and jobs/probe.ts marked the whole
// probe ladder fatal, so one unlucky request abandoned every remaining
// placement.
//
// Retrying with a DIFFERENT prompt is the whole point: sampling is greedy
// (temperature 0), so a byte-for-byte identical retry provably fails
// identically -- confirmed live on the MTP path, 3 attempts out of 3.
const MAX_COMPLETION_ATTEMPTS = 3;
// Rotates the filler on each retry. Same constant, and the same reasoning, as
// serverBench/offsets.ts's RETRY_PROMPT_SHIFT.
const RETRY_PROMPT_SHIFT = 137;

// The last resort. Confirmed live against b10793: the exact request that fails
// with "does not match the expected Content-only format" succeeds under a
// grammar, because the sampler can no longer reach a token whose bytes are an
// invalid UTF-8 fragment. Deliberately plain ASCII -- the point is to make an
// invalid byte unreachable, not to shape the text.
export const FALLBACK_GRAMMAR = 'root ::= [a-zA-Z0-9 ,.;:!?\\n]+';

export interface ResilientCompletionInput {
  completion: CompletionFn;
  port: number;
  tokenCount: number;
  offset: number;
  nonce: number;
  blocks: FillerBlocks;
  nPredict: number;
  cachePrompt: boolean;
  slot?: number;
  log?: BenchLogger;
}

export interface ResilientCompletion {
  sample: StreamSample;
  /** True when only the grammar-constrained attempt produced a reading. */
  grammarConstrained: boolean;
}

export async function completeWithRetries(input: ResilientCompletionInput): Promise<ResilientCompletion> {
  const attemptAt = (offset: number, grammar?: string) =>
    input.completion({
      port: input.port,
      promptTokens: buildPromptTokens(input.tokenCount, offset, input.nonce, input.blocks),
      nPredict: input.nPredict,
      cachePrompt: input.cachePrompt,
      slot: input.slot,
      ...(grammar ? { grammar } : {}),
    });

  for (let attempt = 0; attempt < MAX_COMPLETION_ATTEMPTS; attempt++) {
    const offset = input.offset + attempt * RETRY_PROMPT_SHIFT;
    try {
      return { sample: await attemptAt(offset), grammarConstrained: false };
    } catch (err) {
      // Only the parser failure is worth another prompt; anything else (a dead
      // server, a timeout) fails fast rather than being retried three times.
      if (!(err instanceof LlamaServerOutputError)) throw err;
      input.log?.warn(
        `llama-server rejected its own output at prompt offset ${offset} ` +
          `(attempt ${attempt + 1}/${MAX_COMPLETION_ATTEMPTS}): ${err.rawMessage}`
      );
    }
  }

  input.log?.warn(
    "every unconstrained attempt was rejected; retrying under a grammar so this configuration " +
      "still yields a reading"
  );
  // A failure here is genuine and stays fatal: nothing about this model can
  // generate through this endpoint, and no other placement will differ.
  return { sample: await attemptAt(input.offset, FALLBACK_GRAMMAR), grammarConstrained: true };
}

// TTFT is the arrival of the FIRST streamed chunk, measured here rather than
// derived from n_prompt/pp -- which is precisely the semantics change that
// increments METHOD_VERSION.
export async function streamedCompletion(input: StreamedRequestInput): Promise<StreamSample> {
  const startedAt = Date.now();
  let ttftMs: number | null = null;
  let tokensPredicted = 0;
  let promptN = 0;
  let promptMs: number | null = null;
  let predictedN: number | null = null;
  let predictedMs: number | null = null;

  const res = await fetch(`http://127.0.0.1:${input.port}/completion`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    signal: input.signal,
    body: JSON.stringify({
      prompt: input.promptTokens,
      n_predict: input.nPredict,
      stream: true,
      cache_prompt: input.cachePrompt,
      // ignore_eos and a grammar cannot be combined: llama.cpp b12779
      // (common/sampling.cpp) answers the pair with HTTP 400 "EOG tokens cannot
      // be banned when a grammar is set". A grammar-constrained request already
      // cannot sample an end-of-generation token, and its output is discarded,
      // so dropping ignore_eos changes nothing measured -- the timings come from
      // the prompt. Unconstrained requests keep ignore_eos.
      ignore_eos: !input.grammar,
      temperature: 0,
      ...(input.grammar ? { grammar: input.grammar } : {}),
    }),
  });
  if (!res.ok || !res.body) {
    throw new Error(`llama-server /completion returned ${res.status}`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffered = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (ttftMs == null) ttftMs = Date.now() - startedAt;
    buffered += decoder.decode(value, { stream: true });
    let newlineAt = buffered.indexOf("\n");
    while (newlineAt !== -1) {
      const line = buffered.slice(0, newlineAt).trim();
      buffered = buffered.slice(newlineAt + 1);
      newlineAt = buffered.indexOf("\n");
      if (!line.startsWith("data:")) continue;
      const payload = line.slice("data:".length).trim();
      if (!payload || payload === "[DONE]") continue;
      let parsed: {
        timings?: { prompt_n?: number; prompt_ms?: number; predicted_n?: number; predicted_ms?: number };
        tokens_predicted?: number;
        error?: { message?: string; code?: number; type?: string };
      };
      try {
        parsed = JSON.parse(payload);
      } catch {
        continue; // a partial SSE frame; the next chunk completes it
      }
      // A hard failure arrives as HTTP 200 + a normal-looking SSE stream that
      // just carries an {"error":...} frame instead of content/timings -- not
      // a thrown fetch/HTTP error, so the checks below would otherwise never
      // see it and this would look identical to "the model generated zero
      // tokens" (see LlamaServerOutputError's doc comment).
      if (parsed.error) {
        const rawMessage = parsed.error.message ?? JSON.stringify(parsed.error);
        throw new LlamaServerOutputError(describeLlamaServerError(rawMessage), rawMessage);
      }
      if (parsed.timings) {
        if (typeof parsed.timings.prompt_n === "number") promptN = parsed.timings.prompt_n;
        if (typeof parsed.timings.prompt_ms === "number") promptMs = parsed.timings.prompt_ms;
        // The decode-only span, carried on the final frame. Declared in this
        // parse type since the streaming path was written, and until v7 read
        // by nobody -- every caller instead divided tokens by the wall-clock
        // window after the first chunk, which is a different (and, at one
        // token, empty) span.
        if (typeof parsed.timings.predicted_n === "number") predictedN = parsed.timings.predicted_n;
        if (typeof parsed.timings.predicted_ms === "number") predictedMs = parsed.timings.predicted_ms;
      }
      if (typeof parsed.tokens_predicted === "number") tokensPredicted = parsed.tokens_predicted;
    }
  }
  const e2eMs = Date.now() - startedAt;
  return {
    ttftMs: ttftMs ?? e2eMs,
    e2eMs,
    tokensPredicted,
    promptN,
    promptMs,
    predictedN,
    predictedMs,
    slot: input.slot ?? 0,
  };
}

// The seam tests drive instead of a real llama-server.
export type CompletionFn = (input: StreamedRequestInput) => Promise<StreamSample>;
