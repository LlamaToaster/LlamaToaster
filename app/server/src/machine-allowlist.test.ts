import { afterAll, beforeAll, expect, it } from "vitest";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import Fastify, { type FastifyInstance } from "fastify";

const tmpDir = mkdtempSync(join(tmpdir(), "llamatoaster-machine-allowlist-"));
process.env.DB_PATH = join(tmpDir, "test.db");
process.env.AUTH_ENABLED = "true";

let app: FastifyInstance;
let repo: (typeof import("./db/repo.js"))["repo"];
let createTestWorker: (typeof import("./test-workers.js"))["createTestWorker"];
let allowlistRepo: (typeof import("./db/betaRepo.js"))["allowlistRepo"];

beforeAll(async () => {
  ({ repo } = await import("./db/repo.js"));
  ({ createTestWorker } = await import("./test-workers.js"));
  ({ allowlistRepo } = await import("./db/betaRepo.js"));
  app = Fastify({ logger: false });
  app.addContentTypeParser("application/gzip", { parseAs: "buffer" }, (_req, body, done) => done(null, body));
  await app.register((await import("./routes/device.js")).deviceRoutes);
  await app.register((await import("./routes/sessions.js")).sessionRoutes);
  await app.register((await import("./routes/tests.js")).testsRoutes);
  await app.register((await import("./routes/queue.js")).queueRoutes);
  await app.register((await import("./routes/measurements.js")).measurementRoutes);
});

afterAll(async () => {
  await app.close();
  try {
    rmSync(tmpDir, { recursive: true, force: true });
  } catch {
    /* still open on Windows -- it's in the OS temp dir */
  }
});

it("cuts a machine off with its owner's account and lets it back in without re-enrolling", async () => {
  const user = repo.userRepo.upsertByIdentity("github", { providerUserId: "99001", login: "owner", avatarUrl: null });
  const worker = createTestWorker("gated-machine", "box");
  repo.workerRepo.approve(worker.id, user.id);
  const { token, refresh } = repo.sessionRepo.create(user.id, { isWorker: true, workerId: worker.id }) as {
    token: string;
    refresh: string;
  };

  const post = async (url: string, bearer: string, contentType = "application/json") =>
    (
      await app.inject({
        method: "POST",
        url,
        headers: { authorization: `Bearer ${bearer}`, "content-type": contentType },
        payload: contentType === "application/json" ? "{}" : Buffer.from("x"),
      })
    ).statusCode;
  const workerRoutes = async () => [
    await post("/api/worker/queue", token),
    await post("/api/worker/register-key", token),
    await post("/api/tests/none/items/0", token),
    await post("/api/tests/none/log", token, "application/gzip"),
    await post("/api/tests/none/probe-attempt", token),
  ];

  // A made-up token is refused before the run is even looked up.
  expect(await post("/api/tests/none/items/0", "made-up")).toBe(401);

  const entry = allowlistRepo.add({ providerUserId: "99001" });
  repo.appSettingsRepo.setRegistrationAllowlistOnly(true);
  expect(await workerRoutes()).not.toContain(403);

  allowlistRepo.remove(entry.id);
  expect(await workerRoutes()).toEqual([403, 403, 403, 403, 403]);
  // Neither the refresh token nor an approved enrolment code gets a new session.
  expect(await post("/api/auth/refresh", refresh)).toBe(403);
  const sessions = repo.sessionRepo.listForUser(user.id).length;
  repo.workerRepo.createReenrolment({
    workerId: worker.id,
    ownerId: user.id,
    publicKey: null,
    hostname: "box",
    platform: "linux",
    arch: "x64",
    hardware: null,
    deviceCode: "gated-device-code",
    userCode: "GATE-CODE",
    expiresAt: Date.now() + 60_000,
    signed: true,
  } as unknown as Parameters<typeof repo.workerRepo.createReenrolment>[0]);
  const redeem = () =>
    app.inject({ method: "POST", url: "/api/device/token", payload: { device_code: "gated-device-code" } });
  expect((await redeem()).statusCode).toBe(403);
  expect(repo.sessionRepo.listForUser(user.id)).toHaveLength(sessions);

  allowlistRepo.add({ providerUserId: "99001" });
  expect(await workerRoutes()).not.toContain(403);
  const rotated = await app.inject({
    method: "POST",
    url: "/api/auth/refresh",
    headers: { authorization: `Bearer ${refresh}` },
  });
  expect(rotated.statusCode).toBe(200);
  expect((await redeem()).statusCode).toBe(200);
});
