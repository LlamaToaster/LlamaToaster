// What a run has to hold fixed to join a model comparison.
import type { FastifyBaseLogger } from "fastify";
import { repo } from "../../db/repo.js";
import { checkComparisonFairness, gridSignature, MAX_COMPARISON_MEMBERS } from "../../../../../shared/comparison.js";
import type { ComparisonFairnessFacts } from "../../../../../shared/comparison.js";
import type { Backend, Model, Test, TestConfig, TriggerPayload, Worker } from "../../../../../shared/types.js";
import type { ResolvedBuild } from "./resolveBuild.js";

// N3 fairness preconditions -- BLOCKING, at trigger and re-checked per
// member (app/server/src/routes/comparisons.ts). Comparison members ride
// ordinary sweeps with a shared comparison_id, and the interesting
// variable is the model file, so same worker / build / backend / GPU /
// flags / repeats are all held fixed.
export function findComparisonReference(
  userId: string | undefined,
  body: TriggerPayload
): { error: string } | { reference: Test | undefined } {
  let comparisonReference: Test | undefined;
  if (body.comparison_id) {
    const existingMembers = repo.listComparisonMembers(body.comparison_id, userId);
    if (existingMembers.length >= MAX_COMPARISON_MEMBERS) {
      return { error: `a comparison groups at most ${MAX_COMPARISON_MEMBERS} models` };
    }
    comparisonReference = existingMembers[0];
    if (comparisonReference && comparisonReference.model_id === body.model_id) {
      return {
        error: "that model is already a member of this comparison -- the variable being compared is the model file",
      };
    }
  }
  return { reference: comparisonReference };
}

// N3 -- comparison members must be "already registered on the target
// worker (file present in its local cache, not merely bookmarked)":
// the interesting variable is the model file, so every member needs to
// actually be loadable right away, not queued behind a download of
// unknown length on the most expensive object in the product. models.id
// IS the file's sha256 (comparisons.ts's own convention), so this is a
// direct membership check against the worker's own reported files.
// Skipped -- not enforced closed -- for a worker that has never
// reported ANY file hash at all (an older, pre-hashing build): the
// version-skew posture of the trigger route is to degrade
// gracefully for an old worker rather than block it outright.
export function missingComparisonFile(body: TriggerPayload, worker: Worker, model: Model): string | null {
  if (body.comparison_id) {
    const workerHashes = (worker.modelFiles ?? []).map((f) => f.sha256).filter((h): h is string => h != null);
    const workerCanVerify = workerHashes.length > 0;
    if (workerCanVerify && !workerHashes.includes(model.id)) {
      return `comparison members must already be present in the target worker's local cache -- ${
        model.filename ?? model.id
      } was not found there. Download it to that machine first, then start the comparison.`;
    }
  }
  return null;
}

export function comparisonFairnessError(
  comparisonReference: Test,
  body: TriggerPayload,
  candidate: { worker: Worker; resolved: ResolvedBuild; targetBackend: Backend },
  log: FastifyBaseLogger
): string | null {
  const { worker, resolved, targetBackend } = candidate;
  const candidateFacts: ComparisonFairnessFacts = {
    worker_id: worker.id,
    llama_cpp_build: resolved.tag,
    llama_cpp_backend: targetBackend,
    backend_device_name: resolved.deviceName ?? null,
    repeats: body.sweep.repeats,
    method_version: null,
    grid_signature: gridSignature(body.sweep as unknown as Record<string, unknown>),
  };
  const violations = checkComparisonFairness(
    {
      worker_id: comparisonReference.worker_id ?? null,
      llama_cpp_build: comparisonReference.llama_cpp_build ?? null,
      llama_cpp_backend: comparisonReference.llama_cpp_backend ?? null,
      backend_device_name: comparisonReference.backend_device_name ?? null,
      repeats: (comparisonReference.config as TestConfig)?.sweep?.repeats ?? null,
      method_version: null,
      grid_signature: gridSignature(
        (comparisonReference.config as TestConfig)?.sweep as unknown as Record<string, unknown>
      ),
    },
    candidateFacts
  );
  if (violations.length > 0) {
    log.warn(
      {
        comparison_member_failed: true,
        member_test_id: null,
        reason: violations[0].field,
        comparison_id: body.comparison_id,
      },
      "comparison_member_failed"
    );
    return violations[0].message;
  }
  return null;
}
