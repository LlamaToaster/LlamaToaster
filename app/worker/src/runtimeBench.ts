// Context curves (N1), the usable-config probe (N2) and
// N5 (concurrency knee): the {engine:"server", spec:"off"} execution paths.
//
// Deliberately separate from serverBench.ts, which drives MTP speculative
// decoding: "N1's server-path choreography ships as separate code paths; its
// warm-cache repeats may not silently change ordinary runtime runs' reuse
// semantics." The pure planning/summarizing logic lives in loadDriver.ts and
// is unit-tested there; this is the process and HTTP plumbing over it.
//
// Everything is imported from here; the parts live in ./runtimeBench/.

export { contextSizeForSlots } from "./loadDriver.js";
/**
 * There is deliberately no MINIMUM generation rate any more.
 *
 * A 1 tok/s floor used to reject "loading is not the same as usable", but it
 * was answering a question the probe can no longer be trusted to ask: every
 * rung generates PROBE_GEN_TOKENS at a PROBE_PROMPT_TOKENS-token prompt
 * whatever `-c` says, so the rate it measures describes a ~512-token context
 * and nothing else. Using
 * a threshold on that to reject a placement means rejecting on a number that
 * was never about the configuration being judged.
 *
 * What actually distinguishes a usable placement from a thrashing one is
 * measured directly now -- probeSucceeded holds llama.cpp's own GPU buffer
 * report against the process's dedicated VRAM rather than inferring a
 * fallback from the symptom. A rung that
 * generates nothing at all still fails there; a rung that generates slowly is
 * reported with its rate and left to the caller.
 */
export { PROBE_GEN_TOKENS, PROBE_PROMPT_TOKENS } from "../../../shared/probeLadder.js";
export {
  diedAfterPinnedRefusal,
  RuntimeServerStartupError,
  spawnRuntimeServer,
  type RuntimeServerHandle,
  type SpawnFn,
  type SpawnRuntimeServerInput,
} from "./runtimeBench/server.js";
export {
  completeWithRetries,
  LlamaServerOutputError,
  streamedCompletion,
  type CompletionFn,
  type ResilientCompletion,
  type ResilientCompletionInput,
  type StreamedRequestInput,
} from "./runtimeBench/completion.js";
export {
  executeCurvePoint,
  executeFillCurve,
  executeKneeLadder,
  RUNTIME_DEFAULT_TIMEOUT_MS,
  toBenchResult,
  type CurvePointExecution,
  type CurvePointExecutionInput,
  type FillCurveExecution,
  type FillCurveExecutionInput,
  type KneeExecutionInput,
} from "./runtimeBench/curves.js";
export {
  failedForHostBackedLayers,
  pickDedupPoint,
  probeSucceeded,
  signedMib,
  toProbeAttemptReport,
  type ProbeAttemptOutcome,
} from "./runtimeBench/probeAttempt.js";
