import { afterAll, describe, expect, it, vi } from "vitest";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const info = vi.hoisted(() => vi.fn());
vi.mock("../log.js", () => ({ log: { info, warn() {}, error() {}, debug() {} } }));
import { openConfig } from "./config.js";

const dir = mkdtempSync(join(tmpdir(), "llamatoaster-worker-config-test-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));

function configFile(name: string, contents: object): string {
  const path = join(dir, name);
  writeFileSync(path, JSON.stringify(contents));
  return path;
}

describe("openConfig", () => {
  it("drops the old shared worker token, says so, and writes the file without it", () => {
    const path = configFile("shared.json", {
      worker_name: "box",
      url: "http://server",
      machine_id: "m-1",
      worker_shared_token: "old-secret",
    });
    const { config } = openConfig(path);
    expect(config).not.toHaveProperty("worker_shared_token");
    expect(info).toHaveBeenCalledWith(expect.stringContaining("worker_shared_token is no longer used"));
    // The machine key generated on this first open rewrote the file.
    const written = JSON.parse(readFileSync(path, "utf8")) as Record<string, unknown>;
    expect(written).not.toHaveProperty("worker_shared_token");
    expect(written).toMatchObject({ machine_id: "m-1", url: "http://server" });
  });

  it("reads a pre-rename vps_url as url, and gives a new machine an id and a key", () => {
    const path = configFile("fresh.json", { worker_name: "box", vps_url: "http://old-name" });
    const { config } = openConfig(path);
    expect(config.url).toBe("http://old-name");
    expect(config.machine_id).toEqual(expect.any(String));
    expect(config.machine_private_key).toContain("PRIVATE KEY");
    const written = JSON.parse(readFileSync(path, "utf8")) as Record<string, unknown>;
    expect(written).not.toHaveProperty("vps_url");
    expect(written.machine_id).toBe(config.machine_id);
  });
});
