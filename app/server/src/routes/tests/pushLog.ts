// The worker's push of a finished test's log.
import { mkdirSync, writeFileSync } from "node:fs";
import type { FastifyReply, FastifyRequest } from "fastify";
import { repo } from "../../db/repo.js";
import { BadRequestError, ForbiddenError, NotFoundError } from "../../errors.js";
import { chargeIngest } from "../../ingest-budget.js";
import { runLogDir, runLogPath } from "../../run-logs.js";
import { authenticateWorker } from "../../worker-auth.js";

// The worker pushes its per-run log on job
// completion instead of the server proxying a live GET to the worker's own
// /logs -- no outbound HTTP to workers anywhere in the server, and the log
// survives the worker being wiped. Stored gzipped exactly as the worker sent
// it; served back with Content-Encoding: gzip so the browser decompresses it
// rather than spending server CPU on it.
export const MAX_LOG_BYTES = 5 * 1024 * 1024;

// Worker -> server push of a completed run's log file.
export const postTestLogHandler = async (request: FastifyRequest<{ Params: { id: string } }>, reply: FastifyReply) => {
  const worker = await authenticateWorker(request);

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
