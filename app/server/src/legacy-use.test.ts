import { afterAll, beforeAll, beforeEach, describe, expect, it } from "vitest";
import { mkdtempSync, existsSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import Fastify, { type FastifyInstance } from "fastify";

const tmpDir = mkdtempSync(join(tmpdir(), "llamatoaster-legacy-use-test-"));
process.env.DB_PATH = join(tmpDir, "test.db");
process.env.WORKER_SHARED_TOKEN = "legacy-shared-secret";

let app: FastifyInstance;
const lines: string[] = [];
let resetLegacyUseForTest: () => void;

beforeAll(async () => {
  const legacy = await import("./legacy-use.js");
  resetLegacyUseForTest = legacy.resetLegacyUseForTest;
  const { authenticateWorker } = await import("./worker-auth.js");
  app = Fastify({ logger: { level: "info", stream: { write: (l: string) => void lines.push(l) } } });
  legacy.logLegacyRunsPaths(app);
  // Routes in a plugin registered after the hook, as index.ts does.
  await app.register(async (child) => {
    child.get("/api/runs/:id", async () => ({ ok: true }));
    child.get("/api/tests/:id", async () => ({ ok: true }));
    child.post("/api/worker/ping", async (req) => ({ id: (await authenticateWorker(req)).id }));
  });
  await app.ready();
});

beforeEach(() => {
  lines.length = 0;
  resetLegacyUseForTest();
});

afterAll(async () => {
  await app.close();
  try {
    if (existsSync(tmpDir)) rmSync(tmpDir, { recursive: true, force: true });
  } catch {
    /* file still open -- fine, it's in the OS temp dir */
  }
});

const legacyLines = () =>
  lines.map((l) => JSON.parse(l) as { legacy?: string; route?: string; machine_id?: string }).filter((l) => l.legacy);

describe("legacy use logging", () => {
  it("logs a caller of a /api/runs/... alias once a day, and leaves /api/tests/... alone", async () => {
    await app.inject({ method: "GET", url: "/api/runs/abc" });
    await app.inject({ method: "GET", url: "/api/runs/def" });
    await app.inject({ method: "GET", url: "/api/tests/abc" });
    expect(legacyLines()).toEqual([expect.objectContaining({ legacy: "runs-path", route: "GET /api/runs/:id" })]);
  });

  it("logs a worker that authenticates with the shared deployment token", async () => {
    const res = await app.inject({
      method: "POST",
      url: "/api/worker/ping",
      headers: { authorization: "Bearer legacy-shared-secret" },
      payload: { machine_id: "old-box" },
    });
    expect(res.statusCode).toBe(200);
    expect(legacyLines()).toEqual([expect.objectContaining({ legacy: "shared-token", machine_id: "old-box" })]);
  });
});
