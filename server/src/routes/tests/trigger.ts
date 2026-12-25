// Starts a test: checks the request in order, creates the run and its items,
// and queues the work for the machine.
import type { FastifyReply, FastifyRequest } from "fastify";
import { v4 as uuid } from "uuid";
import { assertOwnsWorker, resolveAuthUser } from "../../auth-middleware.js";
import { repo } from "../../db/repo.js";
import { BadRequestError, ConflictError } from "../../errors.js";
import { chargeIngest, RUN_ITEM_ROW_BYTES } from "../../ingest-budget.js";
import { normalizeGoals } from "../../../../shared/goals.js";
import type { GoalsConfig } from "../../../../shared/goals.js";
import { MAX_ACTIVE_ROOTS_PER_USER, MAX_CHAIN_DEPTH } from "../../../../shared/types.js";
import type { Backend, Test, TestKind, TriggerPayload } from "../../../../shared/types.js";
import { comparisonFairnessError, findComparisonReference, missingComparisonFile } from "./comparisonMember.js";
import { enqueueRun } from "./enqueueRun.js";
import { curvePointContexts, validateMeasurementSpecs } from "./measurementSpecs.js";
import { resolveBuildForRun } from "./resolveBuild.js";
import { buildRunConfig, buildRunItems, countSweepItemsForRun } from "./runRecord.js";
import { expandRequestedSweep } from "./sweepPayload.js";
import { assertWorkerSupports, resolveModels, validateRunBlocks, validateRunOptions } from "./triggerChecks.js";

export const triggerTestHandler = async (request: FastifyRequest<{ Body: TriggerPayload }>, reply: FastifyReply) => {
  const reject = (error: string) => reply.code(400).send({ error });

  // Multi-user Stage 4 (MULTIUSER_PLAN.md §4.3): the run's owner. undefined
  // in single-tenant mode (AUTH_ENABLED off), matching every other
  // scoped call in this route.
  const authed = resolveAuthUser(request);
  const userId = authed?.user.id;
  const body = request.body;
  if (!body || !body.model_id || !body.worker_id) {
    return reject("model_id and worker_id are required");
  }
  // Both go straight into database lookups, which throw on anything but a string.
  if (typeof body.model_id !== "string" || typeof body.worker_id !== "string") {
    return reject("model_id and worker_id must be strings");
  }
  if (!body.model_id || !body.sweep) {
    return reject("model_id and sweep are required");
  }

  // §0.5 -- run kind. Absent/undefined = NULL standalone, byte-identical
  // to every legacy payload.
  const kind = body.kind ?? null;
  const blocksError = validateRunBlocks(body);
  if (blocksError) return reject(blocksError);

  const sweep = expandRequestedSweep(body.sweep);
  if ("error" in sweep) return reject(sweep.error);
  const expanded = sweep.items;

  // M2 -- goals are intent stored as configuration; normalized once here
  // so the echo on the created root is exactly what scoring later reads.
  const goals: GoalsConfig | undefined =
    body.goals !== undefined ? normalizeGoals(body.goals) : undefined;

  const optionsError = validateRunOptions(body);
  if (optionsError) return reject(optionsError);
  const models = resolveModels(userId, body);
  if ("error" in models) return reject(models.error);
  const { model, mtpModel } = models;
  const comparison = findComparisonReference(userId, body);
  if ("error" in comparison) return reject(comparison.error);

  const worker = repo.workerRepo.getWorker(body.worker_id);
  if (!worker) {
    request.log.warn({ worker_id: body.worker_id }, "run trigger rejected: unknown machine");
    throw new BadRequestError("unknown machine");
  }
  assertOwnsWorker(userId, worker.id);
  if (worker.status === "offline") {
    request.log.warn({ worker_id: worker.id }, "run trigger rejected: machine offline");
    throw new ConflictError("that machine is offline -- start the worker and try again");
  }

  const missingFile = missingComparisonFile(body, worker, model);
  if (missingFile) return reject(missingFile);
  assertWorkerSupports(body, worker);
  const specError = validateMeasurementSpecs(body, model, expanded);
  if (specError) return reject(specError);
  const curveContexts = body.curve_point ? curvePointContexts(body.curve_point) : [];

  // N2 batching -- attaches this probe as a sibling under an existing
  // probe root (see TriggerPayload.probe_batch_root_id's own comment for
  // why this is separate from parent_run_id/chain_depth below).
  if (body.probe_batch_root_id !== undefined && typeof body.probe_batch_root_id !== "string") {
    return reject("probe_batch_root_id must be a string");
  }
  if (body.probe_batch_root_id && kind !== "probe") {
    return reject("probe_batch_root_id requires kind \"probe\"");
  }
  let batchRoot: Test | undefined;
  if (body.probe_batch_root_id) {
    batchRoot = repo.getTest(undefined, body.probe_batch_root_id);
    if (!batchRoot || batchRoot.kind !== "probe") {
      return reject("unknown or non-probe probe_batch_root_id");
    }
    const batchRootOwnerId = repo.getTestOwnerId(body.probe_batch_root_id);
    if (batchRootOwnerId != null && userId != null && batchRootOwnerId !== userId) {
      return reply.code(403).send({ error: "that batch belongs to another user" });
    }
  }

  const targetBackend: Backend | null = body.main_gpu_backend ?? worker.backend;
  if (!targetBackend) {
    throw new BadRequestError("worker has not reported a backend yet");
  }

  // Resolved ONCE, from the worker's own cached state -- no live HTTP
  // round trip (MULTIUSER_PLAN.md §1.12). The only wait in this handler, so
  // it comes before the duplicate and quota checks: from here to the
  // inserts below nothing yields, so two simultaneous triggers can't both
  // pass them (audit 2026-09-27 L7).
  const resolved = await resolveBuildForRun(worker, targetBackend, body.main_gpu);
  if ("error" in resolved) {
    request.log.warn(
      { worker: worker.id, model_id: body.model_id, error: resolved.error },
      "run trigger rejected: could not resolve a llama.cpp build"
    );
    throw new BadRequestError(resolved.error);
  }

  // §0.5 duplicate-trigger guard -- same (user, model, worker) triple with
  // the same non-NULL kind already running/scheduled. The 409 names the
  // active root and kind. Bypassed when this trigger is deliberately
  // attaching to the very batch that's already in flight -- that's not an
  // accidental double-trigger, it's item 6's "queue more onto a running
  // batch".
  const blocking = repo.findBlockingTest(userId, body.model_id, worker.id, kind);
  if (blocking && !(batchRoot && (blocking.id === batchRoot.id || blocking.id === batchRoot.root_run_id))) {
    throw new ConflictError(
      `you already have a ${blocking.kind ?? "standalone"} run for this model on that machine (${blocking.id}). Stop it first or wait for it to finish.`
    );
  }

  // §0.5 chain quotas -- ≤ 3 active roots per user (probes exempt; a
  // comparison group counts once), depth ≤ 3 via the parent link.
  if (body.parent_run_id !== undefined && typeof body.parent_run_id !== "string") {
    return reject("parent_run_id must be a string");
  }
  let rootRunId: string | null = null;
  let chainDepth = 0;
  if (batchRoot) {
    // A probe batch is a flat sibling group, not a chain -- no
    // chain_depth bookkeeping and no MAX_CHAIN_DEPTH check, matching
    // countActiveRoots' own "probes are exempt" precedent below.
    rootRunId = batchRoot.root_run_id ?? batchRoot.id;
  } else if (body.parent_run_id) {
    const parent = repo.getTest(undefined, body.parent_run_id);
    if (!parent) return reject("unknown parent_run_id");
    const parentOwnerId = repo.getTestOwnerId(body.parent_run_id);
    if (parentOwnerId != null && userId != null && parentOwnerId !== userId) {
      return reply.code(403).send({ error: "parent run belongs to another user" });
    }
    rootRunId = parent.root_run_id ?? parent.id;
    chainDepth = repo.getChainDepth(rootRunId) + 1;
    if (chainDepth > MAX_CHAIN_DEPTH) {
      return reject(`chain depth ${chainDepth} exceeds the maximum of ${MAX_CHAIN_DEPTH}`);
    }
  }
  // §0.5 -- "≤ 3 active roots per user"; probes are exempt (minutes-long
  // by construction) and a comparison group counts once, not once per
  // member. On a single-tenant instance every run carries user_id NULL,
  // which is one bucket -- the same accounting, one implicit user.
  // Fit maps are exempt like probes: no model load, minutes at most.
  if (kind !== "probe" && kind !== "fit") {
    const activeRoots = repo.countActiveRoots(userId);
    const groupHasActiveMember = body.comparison_id ? repo.hasActiveComparisonMember(body.comparison_id, userId) : false;
    if (!groupHasActiveMember && activeRoots >= MAX_ACTIVE_ROOTS_PER_USER) {
      throw new ConflictError(
        `you already have ${activeRoots} active runs (limit ${MAX_ACTIVE_ROOTS_PER_USER} per account). Stop one first or wait for it to finish.`
      );
    }
  }

  if (comparison.reference) {
    const unfair = comparisonFairnessError(comparison.reference, body, { worker, resolved, targetBackend }, request.log);
    if (unfair) return reject(unfair);
  }

  const runId = uuid();
  const run: Test = {
    id: runId,
    // §0.5 -- denormalized at creation; points at the run itself for
    // standalone runs.
    root_run_id: rootRunId ?? runId,
    kind: kind as TestKind | null,
    comparison_id: body.comparison_id ?? null,
    worker_id: worker.id,
    worker_name: worker.displayName, // point-in-time snapshot; the export reads this directly
    llama_cpp_build: resolved.tag,
    llama_cpp_backend: targetBackend,
    backend_device_name: resolved.deviceName,
    model_id: body.model_id,
    config: buildRunConfig(body, {
      mtpModelId: mtpModel?.id,
      goals,
      // Not for a probe batch sibling (batchRoot set): that's a flat group,
      // not a tuning->refine->sweep chain, so it carries no chain_depth at all
      // rather than a meaningless stored 0.
      chainDepth: !batchRoot && rootRunId ? chainDepth : undefined,
    }),
    // Flipped to 'running' by queueRepo.claimNextJob once the worker
    // actually claims the benchmark job (MULTIUSER_PLAN.md §1.13) --
    // never here, regardless of whether the worker is currently idle or
    // busy with something else. The worker_jobs queue is what serializes
    // execution now; there's no more "queue in the DB if busy" branch.
    status: "scheduled",
    started_at: Date.now(),
  };
  chargeIngest(userId ?? `worker:${worker.id}`, RUN_ITEM_ROW_BYTES * countSweepItemsForRun(body, curveContexts, expanded.length));
  repo.createTest(userId, run);
  const items = buildRunItems(body, curveContexts, expanded);
  repo.createTestItems(userId, run.id, items);
  request.log.info(
    { run_id: run.id, worker: worker.id, model_id: body.model_id, items: items.length, kind },
    "run created"
  );
  enqueueRun(body, { run, worker, model, mtpModel, resolved, targetBackend });

  return reply.code(201).send({ run, warning: sweep.warning });
};
