import { createServer, type AddressInfo, type Socket } from "node:net";
import { describe, expect, it } from "vitest";
import { waitForReady } from "./server.js";

describe("waitForReady", () => {
  // A llama-server that accepts the connection and never answers must not
  // hold the readiness loop past its deadline (undici's own header timeout
  // is 300 s).
  it("gives up at the deadline when /health accepts and never answers", async () => {
    const sockets = new Set<Socket>();
    const server = createServer((s) => {
      sockets.add(s);
      s.on("error", () => undefined);
    });
    await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
    const port = (server.address() as AddressInfo).port;
    const started = Date.now();
    try {
      await expect(waitForReady(port, Date.now() + 500, new Promise(() => undefined))).rejects.toThrow(
        /did not become ready/
      );
      expect(Date.now() - started).toBeLessThan(4_000);
    } finally {
      for (const s of sockets) s.destroy();
      await new Promise<void>((r) => server.close(() => r()));
    }
  }, 8_000);
});
