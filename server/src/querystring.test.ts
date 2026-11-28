import { afterAll, describe, expect, it } from "vitest";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import Fastify, { type FastifyServerOptions } from "fastify";
import { firstValueQuerystring } from "./querystring.js";

const tmpDir = mkdtempSync(join(tmpdir(), "llamatoaster-querystring-test-"));
process.env.DB_PATH = join(tmpDir, "test.db");

afterAll(async () => {
  const { closeDb } = await import("./db/migrate.js");
  closeDb();
  try {
    rmSync(tmpDir, { recursive: true, force: true });
  } catch {
    /* open handle on Windows -- harmless, OS temp dir */
  }
});

describe("firstValueQuerystring", () => {
  it("keeps the first value of a repeated key", () => {
    expect({ ...firstValueQuerystring("tests=a&tests=b&format=csv") }).toEqual({ tests: "a", format: "csv" });
  });

  it("decodes like Fastify's default parser", () => {
    expect({ ...firstValueQuerystring("q=x+y&n=%41&bad=%E0%A4%A&empty=&bare") }).toEqual({
      q: "x y",
      n: "A",
      bad: "%E0%A4%A",
      empty: "",
      bare: "",
    });
    expect({ ...firstValueQuerystring("") }).toEqual({});
  });

  it("returns an object with no prototype, so __proto__ is just a key", () => {
    const parsed = firstValueQuerystring("__proto__=x&toString=y");
    expect(Object.getPrototypeOf(parsed)).toBeNull();
    expect(parsed.__proto__).toBe("x");
    expect(parsed.toString).toBe("y");
  });
});

// Audit 2026-11-15 G5: a repeated parameter reached `.split` as an array.
describe("a route reading a repeated parameter", () => {
  async function exportWith(options: FastifyServerOptions) {
    const { resultsRoutes } = await import("./routes/results.js");
    const app = Fastify(options);
    await app.register(resultsRoutes);
    const res = await app.inject({ method: "GET", url: "/api/results/export?tests=a&tests=b&format=csv&format=md" });
    await app.close();
    return res;
  }

  it("answers 500 with Fastify's default parser", async () => {
    expect((await exportWith({ logger: false })).statusCode).toBe(500);
  });

  it("answers normally with the server's parser", async () => {
    const res = await exportWith({ logger: false, routerOptions: { querystringParser: firstValueQuerystring } });
    expect(res.statusCode).toBe(200);
    expect(res.headers["content-type"]).toMatch(/text\/csv/);
  });
});
