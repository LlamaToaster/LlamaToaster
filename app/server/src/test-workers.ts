import { v4 as uuid } from "uuid";
import { getDb } from "./db/migrate.js";
import { repo } from "./db/repo.js";
import type { Worker } from "../../../shared/types.js";

// Test-only: worker rows and worker sessions, without going through the
// device-flow HTTP routes.

// The machine with this machine_id, recorded with no owner (as a machine looks
// before anyone approves it) the first time it is asked for.
export function createTestWorker(machineId: string, hostname = machineId): Worker {
  const existing = repo.workerRepo.getByMachineId(machineId);
  if (existing) return existing;
  const id = uuid();
  const now = Date.now();
  getDb()
    .prepare(`INSERT INTO workers (id, machine_id, display_name, created_at, updated_at) VALUES (?, ?, ?, ?, ?)`)
    .run(id, machineId, hostname, now, now);
  return repo.workerRepo.getWorker(id)!;
}

// A bearer token for a live worker session of that machine, as device
// enrolment leaves it: the machine approved for its owner and the session in
// the owner's name. A machine nobody owns yet is approved for ownerId, by
// default the local owner of a server without logins -- with logins on, pass
// a real user, since the local owner has no identity to pass the allowlist.
export function workerToken(machineId: string, ownerId?: string): string {
  const worker = createTestWorker(machineId);
  let owner = repo.workerRepo.getEnrolmentById(worker.id)?.userId;
  if (!owner) {
    owner = ownerId ?? repo.userRepo.ensureLocalOwner();
    repo.workerRepo.approve(worker.id, owner);
  }
  return repo.sessionRepo.create(owner, { isWorker: true, workerId: worker.id, label: worker.displayName }).token;
}
