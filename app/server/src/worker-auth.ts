import type { FastifyRequest } from "fastify";
import { hashToken } from "./session.js";
import { UnauthorizedError } from "./errors.js";
import { repo } from "./db/repo.js";
import type { SessionRecord } from "./db/repo.js";
import { assertOwnerPassesAllowlist } from "./auth-middleware.js";
import type { Worker } from "../../../shared/types.js";

// The live worker session behind a bearer token, or null. Every route that
// accepts one goes through here, so the owner's access is checked on all of them.
export function findWorkerSession(token: string): (SessionRecord & { workerId: string }) | null {
  const session = repo.sessionRepo.getByTokenHash(hashToken(token));
  if (!session || session.expiresAt < Date.now() || !session.isWorker || !session.workerId) return null;
  assertOwnerPassesAllowlist(session.userId);
  return { ...session, workerId: session.workerId };
}

// The machine behind the request's worker session, or null when there is no
// bearer token or it is not a live worker session. For routes that accept a
// worker OR a browser user (POST /api/models/hash-lookup).
export function resolveWorkerSession(req: FastifyRequest): Worker | null {
  const auth = req.headers.authorization;
  const token = auth?.startsWith("Bearer ") ? auth.slice("Bearer ".length) : undefined;
  if (!token) return null;
  const session = findWorkerSession(token);
  if (!session) return null;
  // A session can outlive its machine: sessions.worker_id has no FK cascade.
  const worker = repo.workerRepo.getWorker(session.workerId);
  if (!worker) return null;
  repo.sessionRepo.touch(session);
  return worker;
}

// The machine a worker-protocol request comes from. A worker presents the
// per-worker session it got through device-flow enrolment (routes/device.ts);
// anything else is a 401, which the worker answers by refreshing its session
// or, failing that, enrolling again.
export async function authenticateWorker(req: FastifyRequest): Promise<Worker> {
  const auth = req.headers.authorization;
  if (!auth?.startsWith("Bearer ")) throw new UnauthorizedError("missing worker token");
  const worker = resolveWorkerSession(req);
  if (!worker) throw new UnauthorizedError("invalid worker token");
  return worker;
}
