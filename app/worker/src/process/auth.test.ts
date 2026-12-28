import { beforeEach, describe, expect, it, vi } from "vitest";
import type { HardwareInfo } from "../../../../shared/types.js";
import { generateMachineKey } from "../machine-key.js";
import type { WorkerConfig } from "./config.js";

vi.mock("../log.js", async (original) => ({
  ...(await original<object>()),
  ...(await import("../jobs/testWorker.js")).fakeLog,
}));
const server = vi.hoisted(() => ({
  refreshWorkerSession: vi.fn(),
  requestDeviceChallenge: vi.fn(),
  startDeviceEnrolment: vi.fn(),
  pollDeviceToken: vi.fn(),
  registerMachineKey: vi.fn(),
}));
vi.mock("../vps-client.js", async (original) => ({ ...(await original<object>()), ...server }));
import { HttpError } from "../vps-client.js";
import { createWorkerAuth } from "./auth.js";

const key = generateMachineKey();
let saved: Partial<WorkerConfig>[];
function worker(over: Partial<WorkerConfig>) {
  const config = {
    worker_name: "test",
    url: "http://server",
    machine_id: "machine",
    machine_public_key: key.publicKeyPem,
    machine_private_key: key.privateKeyPem,
    ...over,
  } as WorkerConfig;
  return createWorkerAuth({
    config,
    persistConfig: (patch) => void saved.push(Object.assign(config, patch) && patch),
    detectedHardware: { platform: "linux", arch: "x64" } as HardwareInfo,
  });
}
const expired = () => new HttpError(401, "expired");
/** A server call that only takes this token. */
const takes = (good: string) =>
  vi.fn(async (token: string) => {
    if (token !== good) throw expired();
    return "done";
  });

beforeEach(() => {
  saved = [];
  for (const m of Object.values(server)) m.mockReset();
  server.requestDeviceChallenge.mockResolvedValue({ nonce: "n" });
});

describe("worker sign-in", () => {
  it("refreshes an expired session once, however many calls hit it together", async () => {
    server.refreshWorkerSession.mockResolvedValue({ session_token: "new", refresh_token: "r2" });
    const auth = worker({ session_token: "old", refresh_token: "r1" });
    await auth.ensureAuthCredential();
    const call = takes("new");
    expect(await Promise.all([auth.withAuth(call), auth.withAuth(call), auth.withAuth(call)])).toEqual([
      "done",
      "done",
      "done",
    ]);
    // A refresh token works once: a second use would make the server revoke the session.
    expect(server.refreshWorkerSession.mock.calls).toEqual([["http://server", "r1"]]);
    expect(saved).toEqual([{ session_token: "new", refresh_token: "r2" }]);
    expect(auth.authToken()).toBe("new");
  });

  it("reconnects with the machine's key when the refresh token is dead too", async () => {
    server.refreshWorkerSession.mockRejectedValue(expired());
    server.startDeviceEnrolment.mockResolvedValue({ approved: true, device_code: "d" });
    server.pollDeviceToken.mockResolvedValue({ state: "approved", session_token: "back", refresh_token: "r9" });
    const auth = worker({ session_token: "old", refresh_token: "r1" });
    await auth.ensureAuthCredential();
    expect(await auth.withAuth(takes("back"))).toBe("done");
    expect(server.startDeviceEnrolment.mock.calls[0][1]).toMatchObject({
      machine_id: "machine",
      nonce: "n",
      signature: expect.any(String),
    });
  });

  it("does not refresh a shared token, or on any other error", async () => {
    const shared = worker({ worker_shared_token: "s" });
    await shared.ensureAuthCredential();
    await expect(shared.withAuth(takes("other"))).rejects.toThrow("expired");
    const session = worker({ session_token: "old", refresh_token: "r1" });
    await session.ensureAuthCredential();
    await expect(session.withAuth(async () => Promise.reject(new HttpError(503, "down")))).rejects.toThrow("down");
    expect(server.refreshWorkerSession).not.toHaveBeenCalled();
  });

  it("enrols a machine that has no credential, falling back to an unsigned start", async () => {
    server.requestDeviceChallenge.mockRejectedValue(new Error("no such route"));
    server.startDeviceEnrolment.mockResolvedValue({
      approved: false,
      device_code: "d",
      user_code: "AB-CD",
      verification_uri: "/v",
      interval: 0,
      expires_in: 60,
    });
    server.pollDeviceToken
      .mockResolvedValueOnce({ state: "pending" })
      .mockResolvedValue({ state: "approved", session_token: "t", refresh_token: "r" });
    const auth = worker({});
    await auth.ensureAuthCredential();
    expect(server.startDeviceEnrolment.mock.calls[0][1]).not.toHaveProperty("signature");
    expect(auth.authToken()).toBe("t");
    expect(saved).toEqual([{ session_token: "t", refresh_token: "r" }]);
  });
});
