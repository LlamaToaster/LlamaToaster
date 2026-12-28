import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { mkdtempSync, existsSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { FastifyRequest } from "fastify";
import { UnauthorizedError } from "./errors.js";

const tmpDir = mkdtempSync(join(tmpdir(), "llamatoaster-worker-auth-test-"));
process.env.DB_PATH = join(tmpDir, "test.db");

let authenticateWorker: (typeof import("./worker-auth.js"))["authenticateWorker"];
let resolveWorkerSession: (typeof import("./worker-auth.js"))["resolveWorkerSession"];
let repo: (typeof import("./db/repo.js"))["repo"];
let createTestWorker: (typeof import("./test-workers.js"))["createTestWorker"];

beforeAll(async () => {
  ({ authenticateWorker, resolveWorkerSession } = await import("./worker-auth.js"));
  ({ repo } = await import("./db/repo.js"));
  ({ createTestWorker } = await import("./test-workers.js"));
});

afterAll(() => {
  try {
    if (existsSync(tmpDir)) rmSync(tmpDir, { recursive: true, force: true });
  } catch {
    /* open handle on Windows -- harmless, OS temp dir */
  }
});

function fakeRequest(opts: { authHeader?: string; body?: unknown }): FastifyRequest {
  return {
    headers: opts.authHeader ? { authorization: opts.authHeader } : {},
    body: opts.body,
  } as unknown as FastifyRequest;
}

function ownerNamed(providerUserId: string): string {
  return repo.userRepo.upsertByIdentity("github", { providerUserId, login: providerUserId, avatarUrl: null }).id;
}

describe("authenticateWorker", () => {
  it("rejects a missing Authorization header", async () => {
    await expect(authenticateWorker(fakeRequest({ body: { machine_id: "m1" } }))).rejects.toBeInstanceOf(
      UnauthorizedError
    );
  });

  it("rejects a bearer token that is no session", async () => {
    await expect(
      authenticateWorker(fakeRequest({ authHeader: "Bearer wrong-token", body: { machine_id: "m1" } }))
    ).rejects.toBeInstanceOf(UnauthorizedError);
  });

  it("refuses the old shared worker token, even with WORKER_SHARED_TOKEN still set, and records no machine", async () => {
    process.env.WORKER_SHARED_TOKEN = "old-shared-secret";
    try {
      await expect(
        authenticateWorker(
          fakeRequest({ authHeader: "Bearer old-shared-secret", body: { machine_id: "m-shared", hostname: "box" } })
        )
      ).rejects.toBeInstanceOf(UnauthorizedError);
      expect(repo.workerRepo.getByMachineId("m-shared")).toBeUndefined();
    } finally {
      delete process.env.WORKER_SHARED_TOKEN;
    }
  });

  it("resolves the machine behind a valid worker session, with no machine_id or body needed", async () => {
    const worker = createTestWorker("m-session-1", "session-box");
    const { token } = repo.sessionRepo.create(ownerNamed("worker-session-owner"), {
      isWorker: true,
      workerId: worker.id,
      label: worker.displayName,
    });

    const resolved = await authenticateWorker(fakeRequest({ authHeader: `Bearer ${token}`, body: undefined }));
    expect(resolved.id).toBe(worker.id);
  });

  it("rejects a non-worker (browser) session token even though it's a valid session", async () => {
    const { token } = repo.sessionRepo.create(ownerNamed("browser-session-owner"), { label: "browser tab" });

    await expect(
      authenticateWorker(fakeRequest({ authHeader: `Bearer ${token}`, body: { machine_id: "m1" } }))
    ).rejects.toBeInstanceOf(UnauthorizedError);
  });

  it("rejects an expired worker session", async () => {
    const worker = createTestWorker("m-session-3", "session-box-3");
    const { token } = repo.sessionRepo.create(ownerNamed("worker-session-owner-3"), {
      isWorker: true,
      workerId: worker.id,
    });
    const session = repo.sessionRepo.getByTokenHash((await import("./session.js")).hashToken(token))!;
    (await import("./db/migrate.js"))
      .getDb()
      .prepare(`UPDATE sessions SET expires_at = ? WHERE id = ?`)
      .run(Date.now() - 1000, session.id);

    await expect(authenticateWorker(fakeRequest({ authHeader: `Bearer ${token}` }))).rejects.toBeInstanceOf(
      UnauthorizedError
    );
  });

  it("rejects a session whose machine was deleted", async () => {
    const worker = createTestWorker("m-session-gone", "gone-box");
    const { token } = repo.sessionRepo.create(ownerNamed("worker-session-owner-gone"), {
      isWorker: true,
      workerId: worker.id,
    });
    repo.workerRepo.deleteWorker(worker.id);

    await expect(authenticateWorker(fakeRequest({ authHeader: `Bearer ${token}` }))).rejects.toBeInstanceOf(
      UnauthorizedError
    );
  });
});

describe("resolveWorkerSession", () => {
  it("is null without a bearer token, and the machine with a live worker session", () => {
    expect(resolveWorkerSession(fakeRequest({}))).toBeNull();
    const worker = createTestWorker("m-resolve-1");
    const { token } = repo.sessionRepo.create(ownerNamed("resolve-owner"), { isWorker: true, workerId: worker.id });
    expect(resolveWorkerSession(fakeRequest({ authHeader: `Bearer ${token}` }))?.id).toBe(worker.id);
  });
});
