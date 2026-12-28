import { createHash } from "node:crypto";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { ModelDownloadCallbackInput } from "../../../../shared/types.js";
import { executeDownloadModelJob, type DownloadControl, type DownloadServices } from "./download.js";

// Real files, a fake Hugging Face.
vi.mock("../log.js", async () => (await import("./testWorker.js")).fakeLog);

const CONTENT = "the whole model file";
const sha = (s: string) => createHash("sha256").update(s).digest("hex");

let dir: string;
let target: string;
let abort: AbortController;
let discard: boolean;
let progress: number[];
let reported: ModelDownloadCallbackInput[];
let cached: Parameters<DownloadServices["cacheModelFile"]>[0][];
let worker: DownloadServices;
let job: DownloadControl;
/** The Range header of every request for the file. */
let ranges: (string | null)[];
let serve: (range: string | null, request: number) => Response;

beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), "llamatoaster-download-test-"));
  target = join(dir, "model.gguf");
  abort = new AbortController();
  discard = false;
  progress = [];
  reported = [];
  cached = [];
  ranges = [];
  worker = {
    workerName: "test",
    machineId: "machine",
    resolveTarget: (file) => join(dir, file),
    lookupHashes: async () => new Map(),
    cacheModelFile: async (entry) => void cached.push(entry),
    reportResult: async (result) => reported.push(result) > 0,
  };
  job = {
    signal: abort.signal,
    discardRequested: () => discard,
    report: (patch) => patch.bytes !== undefined && progress.push(patch.bytes),
  };
  // As Hugging Face answers: the rest of the file for a Range, all of it without one.
  serve = (range) => {
    const from = range ? Number(/bytes=(\d+)-/.exec(range)![1]) : 0;
    const body = CONTENT.slice(from);
    return new Response(body, { status: range ? 206 : 200, headers: { "content-length": String(body.length) } });
  };
  vi.stubGlobal("fetch", async (_url: string, init: { headers: Record<string, string>; signal: AbortSignal }) => {
    init.signal.throwIfAborted();
    ranges.push(init.headers.range ?? null);
    return serve(init.headers.range ?? null, ranges.length);
  });
});
afterEach(() => {
  vi.unstubAllGlobals();
  rmSync(dir, { recursive: true, force: true });
});

const run = (expected = sha(CONTENT)) =>
  executeDownloadModelJob(worker, job, {
    hf_repo: "org/repo",
    hf_file: "model.gguf",
    expected_sha256: expected,
  } as never);

/** Sends the first bytes, then does `then` and never finishes on its own. */
const cutAfter = (text: string, then: () => void) =>
  new Response(
    new ReadableStream({
      start(c) {
        abort.signal.addEventListener("abort", () => c.error(abort.signal.reason));
        c.enqueue(new TextEncoder().encode(text));
        setTimeout(then, 30);
      },
    })
  );

describe("a model download", () => {
  it("puts the verified file in place and registers it", async () => {
    await run();
    expect(readFileSync(target, "utf8")).toBe(CONTENT);
    expect(existsSync(`${target}.part`)).toBe(false);
    expect(progress.at(-1)).toBe(CONTENT.length);
    expect(cached).toMatchObject([
      { path: "model.gguf", sha256: sha(CONTENT), state: "verified", hf_model_id: "org/repo/model.gguf" },
    ]);
    expect(reported).toMatchObject([
      { ok: true, machine_id: "machine", sha256: sha(CONTENT), size_bytes: CONTENT.length },
    ]);
  });

  it("goes on from a partial file", async () => {
    writeFileSync(`${target}.part`, CONTENT.slice(0, 9));
    await run();
    expect(ranges).toEqual(["bytes=9-"]);
    expect(readFileSync(target, "utf8")).toBe(CONTENT);
    expect(progress.at(-1)).toBe(CONTENT.length);
  });

  it("starts over when the server sends the whole file anyway", async () => {
    writeFileSync(`${target}.part`, CONTENT.slice(0, 9));
    serve = () => new Response(CONTENT);
    await run();
    expect(readFileSync(target, "utf8")).toBe(CONTENT);
  });

  it("does not fetch a file that is already here, but still registers it", async () => {
    writeFileSync(target, CONTENT);
    await run();
    expect(ranges).toEqual([]);
    expect(reported).toMatchObject([{ ok: true }]);
  });

  it("keeps nothing of a file with the wrong hash, and gives back the one it was to replace", async () => {
    writeFileSync(target, "another file of that name");
    serve = () => new Response("corrupted");
    await expect(run()).rejects.toThrow("SHA256 mismatch");
    expect(readFileSync(target, "utf8")).toBe("another file of that name");
    expect(existsSync(`${target}.part`)).toBe(false);
    expect(cached).toEqual([]);
    expect(reported).toMatchObject([{ ok: false, error: expect.stringContaining("SHA256 mismatch") }]);
  });

  it("a pause keeps what has arrived, a cancel does not", async () => {
    serve = () => cutAfter("the whole", () => abort.abort(new Error("paused by user")));
    await expect(run()).rejects.toThrow();
    expect(readFileSync(`${target}.part`, "utf8")).toBe("the whole");
    expect(reported).toMatchObject([{ ok: false, error: "paused by user" }]);

    abort = new AbortController();
    job = { ...job, signal: abort.signal };
    serve = () =>
      cutAfter("more", () => {
        discard = true;
        abort.abort(new Error("cancelled by user"));
      });
    await expect(run()).rejects.toThrow();
    expect(existsSync(`${target}.part`)).toBe(false);
    expect(reported[1]).toMatchObject({ ok: false, error: "cancelled by user" });
  });

  it("waits as long as Hugging Face asks, then goes on", async () => {
    serve = (_range, request) =>
      request === 1 ? new Response("", { status: 429, headers: { "retry-after": "1" } }) : new Response(CONTENT);
    await run();
    expect(ranges).toHaveLength(2);
    expect(reported).toMatchObject([{ ok: true }]);
  });

  it("a pause ends that wait at once", async () => {
    serve = () => {
      setTimeout(() => abort.abort(new Error("paused by user")), 30);
      return new Response("", { status: 429, headers: { "retry-after": "300" } });
    };
    await expect(run()).rejects.toThrow();
    expect(ranges).toHaveLength(1);
    expect(reported).toMatchObject([{ ok: false, error: "paused by user" }]);
  });

  it("a pause also ends the wait of the hash lookup before it", async () => {
    serve = () => {
      setTimeout(() => abort.abort(new Error("paused by user")), 30);
      return new Response("", { status: 429, headers: { "retry-after": "300" } });
    };
    await expect(run(null as never)).rejects.toThrow();
    expect(ranges).toHaveLength(1);
    expect(reported).toMatchObject([{ ok: false, error: "paused by user" }]);
  });

  it("fails when the server never heard about the finished file", async () => {
    worker.reportResult = async (result) => {
      reported.push(result);
      return false;
    };
    await expect(run()).rejects.toThrow("completion callback never got through");
    expect(readFileSync(target, "utf8")).toBe(CONTENT);
  });

  it("refuses names that are not a repository and a file in it", async () => {
    await expect(executeDownloadModelJob(worker, job, { hf_repo: "org", hf_file: "a.gguf" } as never)).rejects.toThrow(
      "invalid hf_repo"
    );
    await expect(
      executeDownloadModelJob(worker, job, { hf_repo: "org/repo", hf_file: "../a.gguf" } as never)
    ).rejects.toThrow("invalid hf_file");
    expect(ranges).toEqual([]);
  });
});
