import { afterAll, beforeAll, describe, expect, it, vi } from "vitest";
import { mkdtempSync, existsSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import Fastify, { type FastifyInstance } from "fastify";
import fastifyCookie from "@fastify/cookie";

const tmpDir = mkdtempSync(join(tmpdir(), "llamatoaster-auth-middleware-test-"));
process.env.DB_PATH = join(tmpDir, "test.db");

let app: FastifyInstance;
let baseUrl: string;
let repo: (typeof import("./db/repo.js"))["repo"];
let createTestWorker: (typeof import("./test-workers.js"))["createTestWorker"];
let hashToken: (t: string) => string;
let PUBLIC_PATHS: Set<string>;
let resolveAuthUser: (typeof import("./auth-middleware.js"))["resolveAuthUser"];

beforeAll(async () => {
  ({ repo } = await import("./db/repo.js"));
  ({ createTestWorker } = await import("./test-workers.js"));
  ({ hashToken } = await import("./session.js"));
  const mw = await import("./auth-middleware.js");
  PUBLIC_PATHS = mw.PUBLIC_PATHS;
  resolveAuthUser = mw.resolveAuthUser;

  app = Fastify({ logger: false });
  app.setErrorHandler((error: { statusCode?: number; message: string }, _req, reply) => {
    reply.code(error.statusCode ?? 500).send({ error: error.message });
  });
  await app.register(fastifyCookie);
  app.addHook("preHandler", mw.authMiddleware);

  // A representative mix -- exercises every branch authMiddleware has to
  // decide between, without needing the real routes/*.ts files registered.
  app.get("/health", async () => ({ ok: true }));
  // Stands in for the SPA that @fastify/static serves at "/" -- a non-/api
  // GET route, which Fastify also answers for HEAD.
  app.get("/", async () => "<!doctype html>");
  app.get("/api/auth/status", async (req) => ({ user: resolveAuthUser(req)?.user ?? null }));
  app.get("/api/protected", async (req) => ({ user: (req as unknown as { user: unknown }).user }));
  // As a handler, a rate-limit key and a scope helper each resolve the caller.
  app.get("/api/resolve-thrice", async (req) => {
    resolveAuthUser(req);
    resolveAuthUser(req);
    return { user: resolveAuthUser(req)?.user ?? null };
  });
  app.post("/api/worker/queue", async () => ({ ok: true }));
  app.get<{ Params: { id: string } }>("/api/tests/:id/log", async () => ({ ok: true, via: "GET (user-authed)" }));
  app.post<{ Params: { id: string } }>("/api/tests/:id/log", async () => ({ ok: true, via: "POST (worker-authed)" }));
  app.post("/api/models/download-callback", async () => ({ ok: true }));
  app.post<{ Params: { id: string } }>("/api/tests/:id/probe-attempt", async () => ({ ok: true }));
  app.get<{ Params: { id: string } }>("/api/tests/:id/probe-dedup", async () => ({ ok: true }));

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

describe("PUBLIC_PATHS", () => {
  it("lists exactly the routes the plan names as reachable with no session", () => {
    expect(PUBLIC_PATHS.has("/health")).toBe(true);
    expect(PUBLIC_PATHS.has("/api/auth/status")).toBe(true);
    // A worker reads this at startup, before it holds any credential.
    expect(PUBLIC_PATHS.has("/api/rocm-support")).toBe(true);
    expect(PUBLIC_PATHS.has("/api/protected")).toBe(false);
  });
});

describe("authMiddleware", () => {
  it("blocks an unauthenticated request to a protected API route", async () => {
    const res = await fetch(`${baseUrl}/api/protected`);
    expect(res.status).toBe(401);
  });

  it("allows a request bearing a valid session token, via Authorization: Bearer", async () => {
    const user = repo.userRepo.upsertByIdentity("github", {
      providerUserId: "mw-1",
      login: "mw-user",
      avatarUrl: null,
    });
    const { token } = repo.sessionRepo.create(user.id, { label: "test" });
    const res = await fetch(`${baseUrl}/api/protected`, { headers: { authorization: `Bearer ${token}` } });
    expect(res.status).toBe(200);
    const body = (await res.json()) as { user: { id: string } };
    expect(body.user.id).toBe(user.id);
  });

  it("allows a request bearing a valid session token via the lt_session cookie", async () => {
    const user = repo.userRepo.upsertByIdentity("github", {
      providerUserId: "mw-2",
      login: "mw-cookie-user",
      avatarUrl: null,
    });
    const { token } = repo.sessionRepo.create(user.id, { label: "test" });
    const res = await fetch(`${baseUrl}/api/protected`, { headers: { cookie: `lt_session=${token}` } });
    expect(res.status).toBe(200);
  });

  it("rejects an expired session even with a technically-valid token hash", async () => {
    const user = repo.userRepo.upsertByIdentity("github", {
      providerUserId: "mw-3",
      login: "mw-expired",
      avatarUrl: null,
    });
    const { token } = repo.sessionRepo.create(user.id, { label: "test" });
    // Directly age the session past its expiry -- no clock-freezing needed,
    // this just moves expires_at into the past.
    const session = repo.sessionRepo.getByTokenHash(hashToken(token))!;
    const db = (await import("./db/migrate.js")).getDb();
    db.prepare(`UPDATE sessions SET expires_at = ? WHERE id = ?`).run(Date.now() - 1000, session.id);

    const res = await fetch(`${baseUrl}/api/protected`, { headers: { authorization: `Bearer ${token}` } });
    expect(res.status).toBe(401);
  });

  it("rejects a garbage/unknown token the same as a missing one", async () => {
    const res = await fetch(`${baseUrl}/api/protected`, { headers: { authorization: "Bearer not-a-real-token" } });
    expect(res.status).toBe(401);
  });

  it("GET /api/auth/status never 401s -- returns {user: null} when unauthenticated", async () => {
    const res = await fetch(`${baseUrl}/api/auth/status`);
    expect(res.status).toBe(200);
    expect((await res.json()) as { user: unknown }).toEqual({ user: null });
  });

  it("GET /api/auth/status reflects the caller's own session when authenticated", async () => {
    const user = repo.userRepo.upsertByIdentity("github", {
      providerUserId: "mw-4",
      login: "mw-status",
      avatarUrl: null,
    });
    const { token } = repo.sessionRepo.create(user.id, { label: "test" });
    const res = await fetch(`${baseUrl}/api/auth/status`, { headers: { authorization: `Bearer ${token}` } });
    const body = (await res.json()) as { user: { id: string } | null };
    expect(body.user?.id).toBe(user.id);
  });

  it("/api/worker/* is exempt -- no user session required (still worker-token-authenticated inside its own handler)", async () => {
    const res = await fetch(`${baseUrl}/api/worker/queue`, { method: "POST" });
    expect(res.status).toBe(200);
  });

  it("POST /api/tests/:id/log is exempt (worker push) but GET on the SAME url still requires a user session", async () => {
    const postRes = await fetch(`${baseUrl}/api/tests/abc/log`, { method: "POST" });
    expect(postRes.status).toBe(200);

    const getRes = await fetch(`${baseUrl}/api/tests/abc/log`);
    expect(getRes.status).toBe(401);
  });

  it('POST /api/models/download-callback is exempt -- worker credential, not a user session (regression: 401\'d "no session" before this route was added to WORKER_AUTHENTICATED_ROUTES)', async () => {
    const res = await fetch(`${baseUrl}/api/models/download-callback`, { method: "POST" });
    expect(res.status).toBe(200);
  });

  it("answers HEAD on a public non-API route the same as GET (regression: HEAD / 401'd while GET / was 200, so uptime checks and link previews saw the site as down)", async () => {
    const get = await fetch(`${baseUrl}/`);
    const head = await fetch(`${baseUrl}/`, { method: "HEAD" });
    expect(get.status).toBe(200);
    expect(head.status).toBe(200);
  });

  it("still requires a session for HEAD on an /api/ route -- the exemption is scoped to static assets", async () => {
    const res = await fetch(`${baseUrl}/api/protected`, { method: "HEAD" });
    expect(res.status).toBe(401);
  });

  it("an unmatched route fails closed (never treated as public)", async () => {
    const res = await fetch(`${baseUrl}/api/totally-unknown-route`);
    // 404 from Fastify's own not-found handling -- the key assertion is NOT
    // 200, i.e. the middleware never let an unmatched route through as if it
    // were authenticated or public.
    expect(res.status).not.toBe(200);
  });
});

describe("worker sessions are not user sessions", () => {
  it("a worker session token gets 401 on a user route and a null resolveAuthUser", async () => {
    const user = repo.userRepo.upsertByIdentity("github", { providerUserId: "mw-c1", login: "mw-c1", avatarUrl: null });
    const worker = createTestWorker("mw-c1-machine", "mw-c1-box");
    const { token } = repo.sessionRepo.create(user.id, { isWorker: true, workerId: worker.id });

    const res = await fetch(`${baseUrl}/api/protected`, { headers: { authorization: `Bearer ${token}` } });
    expect(res.status).toBe(401);
    const status = await fetch(`${baseUrl}/api/auth/status`, { headers: { authorization: `Bearer ${token}` } });
    expect(((await status.json()) as { user: unknown }).user).toBeNull();
  });

  it("the worker-called probe routes still pass the middleware (their handlers do the worker check)", async () => {
    expect((await fetch(`${baseUrl}/api/tests/x/probe-attempt`, { method: "POST" })).status).toBe(200);
    expect((await fetch(`${baseUrl}/api/tests/x/probe-dedup`)).status).toBe(200);
  });
});

describe("resolveAuthUser", () => {
  it("returns null (never throws) for a request with no credentials", async () => {
    const fakeReq = { headers: {} } as Parameters<typeof resolveAuthUser>[0];
    expect(resolveAuthUser(fakeReq)).toBeNull();
  });
});

describe("resolution cost per request", () => {
  it("looks the session up once per request however often it is resolved, and reads one setting for the gate", async () => {
    const user = repo.userRepo.upsertByIdentity("github", {
      providerUserId: "cost-user",
      login: "cost",
      avatarUrl: null,
    });
    const { token } = repo.sessionRepo.create(user.id, { label: "cost" });
    const sessions = vi.spyOn(repo.sessionRepo, "getByTokenHash");
    const settings = vi.spyOn(repo.appSettingsRepo, "get");
    try {
      const res = await fetch(`${baseUrl}/api/resolve-thrice`, { headers: { authorization: `Bearer ${token}` } });
      expect(res.status).toBe(200);
      expect(((await res.json()) as { user: { id: string } }).user.id).toBe(user.id);
      // The middleware plus three handler calls: one lookup.
      expect(sessions).toHaveBeenCalledTimes(1);
      // The allowlist gate needs one flag, not every setting.
      expect(settings).not.toHaveBeenCalled();
    } finally {
      sessions.mockRestore();
      settings.mockRestore();
    }
  });
});

describe("closed-beta gate on existing sessions", () => {
  it("ends a session once its account leaves the allowlist, and holds for accounts that predate the gate", async () => {
    const { allowlistRepo } = await import("./db/betaRepo.js");
    const user = repo.userRepo.upsertByIdentity("github", { providerUserId: "88001", login: "gated", avatarUrl: null });
    const { token } = repo.sessionRepo.create(user.id, { label: "browser" });
    const status = async () =>
      (await fetch(`${baseUrl}/api/protected`, { headers: { cookie: `lt_session=${token}` } })).status;

    expect(await status()).toBe(200); // gate off
    repo.appSettingsRepo.setRegistrationAllowlistOnly(true);
    try {
      expect(await status()).toBe(401); // signed in before the gate, never approved
      // A login-only invite is not a match until a sign-in binds the numeric id.
      const invite = allowlistRepo.add({ providerLogin: "gated" });
      expect(await status()).toBe(401);
      allowlistRepo.remove(invite.id);

      const entry = allowlistRepo.add({ providerUserId: "88001" });
      expect(await status()).toBe(200);
      allowlistRepo.remove(entry.id);
      expect(await status()).toBe(401);
    } finally {
      repo.appSettingsRepo.setRegistrationAllowlistOnly(false);
    }
  });
});
