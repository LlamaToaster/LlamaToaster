// Device enrolment on a server without logins: no auth middleware (index.ts
// registers none then), so whoever uses the dashboard approves codes and the
// machines belong to the server's local owner.
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { mkdtempSync, existsSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import Fastify, { type FastifyInstance } from "fastify";

const tmpDir = mkdtempSync(join(tmpdir(), "llamatoaster-device-local-test-"));
process.env.DB_PATH = join(tmpDir, "test.db");
delete process.env.AUTH_ENABLED;

let app: FastifyInstance;
let baseUrl: string;
let repo: (typeof import("../db/repo.js"))["repo"];
let LOCAL_OWNER_ID: string;
let findWorkerSession: (typeof import("../worker-auth.js"))["findWorkerSession"];

beforeAll(async () => {
  ({ repo } = await import("../db/repo.js"));
  ({ LOCAL_OWNER_ID } = await import("../db/repo/users.js"));
  ({ findWorkerSession } = await import("../worker-auth.js"));
  const { deviceRoutes, deviceApprovalRoutes } = await import("./device.js");

  app = Fastify({ logger: false });
  app.setErrorHandler((error: { statusCode?: number; message: string }, _req, reply) => {
    reply.code(error.statusCode ?? 500).send({ error: error.message });
  });
  await app.register(deviceRoutes);
  await app.register(deviceApprovalRoutes);
  await app.listen({ port: 0, host: "127.0.0.1" });
  const address = app.server.address();
  if (address === null || typeof address === "string") throw new Error("expected a bound TCP address");
  baseUrl = `http://127.0.0.1:${address.port}`;
});

afterAll(async () => {
  await app.close();
  try {
    if (existsSync(tmpDir)) rmSync(tmpDir, { recursive: true, force: true });
  } catch {
    /* file still open -- fine, it's in the OS temp dir */
  }
});

async function postJson(path: string, body: unknown) {
  return fetch(`${baseUrl}${path}`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
  });
}

async function start(machineId: string): Promise<{ device_code: string; user_code: string }> {
  const res = await postJson("/api/device/start", {
    machine_id: machineId,
    hostname: machineId,
    platform: "linux",
    arch: "x64",
  });
  expect(res.status).toBe(200);
  return (await res.json()) as { device_code: string; user_code: string };
}

async function status(userCode: string): Promise<{ state: string; reconnectOf?: { id: string } }> {
  return (await (await fetch(`${baseUrl}/api/device/status?user_code=${userCode}`)).json()) as {
    state: string;
    reconnectOf?: { id: string };
  };
}

async function redeem(deviceCode: string): Promise<string> {
  const res = await postJson("/api/device/token", { device_code: deviceCode });
  expect(res.status).toBe(200);
  return ((await res.json()) as { session_token: string }).session_token;
}

function realUser(login: string): string {
  return repo.userRepo.upsertByIdentity("github", { providerUserId: login, login, avatarUrl: null }).id;
}

describe("approving a machine without logins", () => {
  it("looking a code up changes nothing", async () => {
    const { user_code } = await start("local-look");
    expect(await status(user_code)).toMatchObject({ state: "pending" });
    expect(repo.userRepo.getUser(LOCAL_OWNER_ID)).toBeUndefined();
  });

  it("approves a code for the server's local owner, and the machine gets a working session", async () => {
    const { device_code, user_code } = await start("local-new");
    const res = await postJson("/api/device/approve", { user_code });
    expect(res.status).toBe(200);
    expect(await status(user_code)).toEqual({ state: "approved" });

    const worker = repo.workerRepo.getByMachineId("local-new")!;
    expect(repo.workerRepo.getEnrolmentById(worker.id)?.userId).toBe(LOCAL_OWNER_ID);
    expect(repo.userRepo.getUser(LOCAL_OWNER_ID)?.displayName).toBe("This server");

    const token = await redeem(device_code);
    const found = findWorkerSession(token);
    expect(found?.userId).toBe(LOCAL_OWNER_ID);
    expect(found?.workerId).toBe(worker.id);
  });

  it("approves a reconnect of a machine a signed-in user owns, and the machine stays theirs", async () => {
    const owner = realUser("local-reconnect-owner");
    const first = await start("local-reconnect");
    const workerId = repo.workerRepo.getByMachineId("local-reconnect")!.id;
    repo.workerRepo.approve(workerId, owner);
    await redeem(first.device_code);

    const again = await start("local-reconnect");
    expect((await status(again.user_code)).reconnectOf?.id).toBe(workerId);
    expect((await postJson("/api/device/approve", { user_code: again.user_code })).status).toBe(200);
    const token = await redeem(again.device_code);
    expect(findWorkerSession(token)?.userId).toBe(owner);
    expect(repo.workerRepo.getEnrolmentById(workerId)?.userId).toBe(owner);
  });

  it("needs a session once AUTH_ENABLED is on", async () => {
    const { user_code } = await start("local-auth-on");
    process.env.AUTH_ENABLED = "true";
    try {
      expect((await postJson("/api/device/approve", { user_code })).status).toBe(401);
      expect((await fetch(`${baseUrl}/api/device/status?user_code=${user_code}`)).status).toBe(401);
    } finally {
      delete process.env.AUTH_ENABLED;
    }
    const workerId = repo.workerRepo.getByMachineId("local-auth-on")!.id;
    expect(repo.workerRepo.getEnrolmentById(workerId)?.approvedAt ?? null).toBeNull();
  });
});

describe("repo.claimLocalMachines", () => {
  it("hands every machine approved without logins, and its session, to the given user", async () => {
    const { device_code, user_code } = await start("local-claim");
    expect((await postJson("/api/device/approve", { user_code })).status).toBe(200);
    const token = await redeem(device_code);
    const admin = realUser("local-claim-admin");

    const { getDb } = await import("../db/migrate.js");
    const localMachines = (
      getDb().prepare(`SELECT COUNT(*) AS n FROM workers WHERE user_id = ?`).get(LOCAL_OWNER_ID) as { n: number }
    ).n;
    expect(localMachines).toBeGreaterThanOrEqual(1);
    expect(repo.claimLocalMachines(admin)).toBe(localMachines);
    const workerId = repo.workerRepo.getByMachineId("local-claim")!.id;
    expect(repo.workerRepo.getEnrolmentById(workerId)?.userId).toBe(admin);
    expect(findWorkerSession(token)?.userId).toBe(admin);
    // Nothing left: a later login is a no-op, and the local owner row stays.
    expect(repo.claimLocalMachines(admin)).toBe(0);
    expect(repo.userRepo.getUser(LOCAL_OWNER_ID)).toBeDefined();
  });
});
