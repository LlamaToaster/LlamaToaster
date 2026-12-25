// The worker's push of a finished test's log.
import { mkdirSync, writeFileSync } from "node:fs";
import type { FastifyReply, FastifyRequest } from "fastify";
import { repo } from "../../db/repo.js";
import { BadRequestError, ForbiddenError, NotFoundError, UnauthorizedError } from "../../errors.js";
import { chargeIngest } from "../../ingest-budget.js";
import { runLogDir, runLogPath } from "../../run-logs.js";
import { safeEqual } from "../../session.js";
import { assertSharedTokenMayActAs, findWorkerSession } from "../../worker-auth.js";
import type { Worker } from "../../../../shared/types.js";

// MULTIUSER_PLAN.md §1.10: the worker pushes its per-run log on job
// completion instead of the server proxying a live GET to the worker's own
// /logs -- no outbound HTTP to workers anywhere in the server, and the log
// survives the worker being wiped. Stored gzipped exactly as the worker sent
// it; served back with Content-Encoding: gzip so the browser decompresses it
// rather than spending server CPU on it.
export const MAX_LOG_BYTES = 5 * 1024 * 1024;

// Worker -> server push of a completed run's log file (MULTIUSER_PLAN.md
// §1.10). Dual-mode worker auth (Stage 3 session first, Stage 1 shared
// secret as fallback -- same posture as worker-auth.ts's authenticateWorker,
// MULTIUSER_PLAN.md §3.4/§4.3) duplicated inline rather than calling that
// function directly: it expects to read machine_id out of a JSON req.body,
// but this route's body is raw gzip bytes, so the shared-secret fallback
// here resolves the machine from the X-Machine-Id header instead.
export const postTestLogHandler = async (request: FastifyRequest<{ Params: { id: string } }>, reply: FastifyReply) => {
  const auth = request.headers.authorization;
  const token = auth?.startsWith("Bearer ") ? auth.slice("Bearer ".length) : undefined;
  if (!token) throw new UnauthorizedError("missing worker token");

  let worker: Worker | undefined;
  const session = findWorkerSession(token);
  if (session) {
    worker = repo.workerRepo.getWorker(session.workerId);
  }
  if (!worker) {
    const expected = process.env.WORKER_SHARED_TOKEN;
    if (!expected || !safeEqual(token, expected)) throw new UnauthorizedError("invalid worker token");
    const machineId = request.headers["x-machine-id"];
    if (typeof machineId !== "string" || !machineId) {
      throw new BadRequestError("X-Machine-Id header is required");
    }
    worker = repo.workerRepo.getByMachineId(machineId);
    if (!worker) throw new UnauthorizedError("unknown machine");
    assertSharedTokenMayActAs(worker.id);
  }

  const run = repo.getTest(undefined, request.params.id);
  if (!run) throw new NotFoundError("run not found");
  if (run.worker_id !== worker.id) {
    throw new ForbiddenError("this machine did not execute this run");
  }

  const body = request.body;
  if (!Buffer.isBuffer(body) || body.length === 0) {
    throw new BadRequestError("request body must be non-empty gzip bytes");
  }
  chargeIngest(repo.catalogBudgetScopeForWorker(worker.id), body.length);
  mkdirSync(runLogDir(), { recursive: true });
  writeFileSync(runLogPath(run.id), body);
  return reply.code(200).send({ ok: true });
};
