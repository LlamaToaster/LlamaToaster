import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { HelperGpu, HelperReading, HelperResult } from "./helper";

// A stand-in for chrome.runtime.connectNative: the test decides what the host sends back.
type Listener = (arg: unknown) => void;
class FakePort {
  sent: unknown[] = [];
  disconnects = 0;
  private messageListeners: Listener[] = [];
  private disconnectListeners: Listener[] = [];
  onMessage = { addListener: (fn: Listener) => this.messageListeners.push(fn) };
  onDisconnect = { addListener: (fn: Listener) => this.disconnectListeners.push(fn) };
  postMessage(message: unknown) {
    this.sent.push(message);
  }
  disconnect() {
    this.disconnects++;
  }
  reply(resp: unknown) {
    for (const fn of this.messageListeners) fn(resp);
  }
  /** The host went away; Firefox leaves runtime.lastError empty. */
  dropSilently() {
    for (const fn of this.disconnectListeners) fn(this);
  }
  /** The host went away; Chrome says why through runtime.lastError. */
  drop(reason: string) {
    fakeChrome.lastError = { message: reason };
    for (const fn of this.disconnectListeners) fn(this);
    fakeChrome.lastError = undefined;
  }
}

const fakeChrome = {
  lastError: undefined as { message: string } | undefined,
  ports: [] as FakePort[],
  connectNative: vi.fn((): FakePort => {
    const p = new FakePort();
    fakeChrome.ports.push(p);
    return p;
  }),
};

const reply = (overrides: Record<string, unknown> = {}) => ({
  ok: true,
  helper: 1,
  os: "windows",
  gpus: [{ name: "GPU", dedicatedTotalMib: 8192 }],
  ram: null,
  llamaRamMib: 0,
  topRam: null,
  memory: { totalMib: 32000, availableMib: 20000 },
  ...overrides,
});

let helper: typeof import("./helper");

beforeEach(async () => {
  vi.useFakeTimers();
  fakeChrome.ports = [];
  fakeChrome.connectNative.mockClear();
  (globalThis as unknown as { chrome: unknown }).chrome = { runtime: fakeChrome };
  // Fresh module state per test: the port and the queue live in the module.
  vi.resetModules();
  helper = await import("./helper");
});

afterEach(() => {
  vi.useRealTimers();
  delete (globalThis as unknown as { chrome?: unknown }).chrome;
});

describe("readHelper: one long-lived port", () => {
  it("opens the port once and sends each request on it, in order", async () => {
    const a = helper.readHelper({ apps: false });
    ports()[0].reply(reply());
    await a;
    const b = helper.readHelper({ apps: true });
    expect(fakeChrome.connectNative).toHaveBeenCalledTimes(1);
    ports()[0].reply(reply());
    await b;
    expect(fakeChrome.connectNative).toHaveBeenCalledTimes(1);
    expect(ports()[0].sent).toEqual([
      { cmd: "read", ram: false, apps: false },
      { cmd: "read", ram: false, apps: true },
    ]);
  });

  it("sends the next request only after the reply to the one before", async () => {
    const first = helper.readHelper({ apps: false });
    const second = helper.readHelper({ apps: true });
    expect(ports()[0].sent).toHaveLength(1);
    ports()[0].reply(reply({ os: "first" }));
    expect(ports()[0].sent).toHaveLength(2);
    ports()[0].reply(reply({ os: "second" }));
    expect(osOf(await first)).toBe("first");
    expect(osOf(await second)).toBe("second");
  });

  it("answers a request identical to one still waiting with that request's reply", async () => {
    const a = helper.readHelper({ apps: true });
    const b = helper.readHelper({ apps: true });
    expect(ports()[0].sent).toHaveLength(1);
    ports()[0].reply(reply());
    expect(await a).toEqual(await b);
  });

  it("reports a host that is not installed as missing", async () => {
    const pending = helper.readHelper();
    ports()[0].drop("Specified native messaging host not found.");
    expect(await pending).toEqual({ ok: false, missing: true, error: "Specified native messaging host not found." });
  });

  it("reads Firefox's reason from the port, and knows it as a missing host", async () => {
    const pending = helper.readHelper();
    Object.assign(ports()[0], { error: { message: "No such native application com.llamatoaster.vram" } });
    ports()[0].dropSilently();
    expect(await pending).toEqual({
      ok: false,
      missing: true,
      error: "No such native application com.llamatoaster.vram",
    });
  });

  it("fails a request whose host stays silent, drops the port, and reconnects for the next one", async () => {
    const stuck = helper.readHelper({ apps: true });
    vi.advanceTimersByTime(helper.REPLY_TIMEOUT_MS);
    const result = (await stuck) as HelperResult;
    expect(result.ok).toBe(false);
    expect(ports()[0].disconnects).toBe(1);
    const next = helper.readHelper({ apps: false });
    expect(fakeChrome.connectNative).toHaveBeenCalledTimes(2);
    ports()[1].reply(reply());
    expect((await next).ok).toBe(true);
  });

  it("closes an idle port after IDLE_CLOSE_MS, so the host process can exit", async () => {
    const a = helper.readHelper();
    ports()[0].reply(reply());
    await a;
    vi.advanceTimersByTime(helper.IDLE_CLOSE_MS - 1);
    expect(ports()[0].disconnects).toBe(0);
    vi.advanceTimersByTime(1);
    expect(ports()[0].disconnects).toBe(1);
    helper.readHelper();
    expect(fakeChrome.connectNative).toHaveBeenCalledTimes(2);
  });

  it("does not close the port while a request is waiting for its reply", async () => {
    const a = helper.readHelper({ apps: false });
    ports()[0].reply(reply());
    await a;
    // The idle close was due 30 s after the first reply; a request made at 20 s must cancel it.
    vi.advanceTimersByTime(20_000);
    const b = helper.readHelper({ apps: true });
    vi.advanceTimersByTime(12_000);
    expect(ports()[0].disconnects).toBe(0);
    ports()[0].reply(reply());
    await b;
  });
});

describe("keepAppsFrom", () => {
  const gpu = (apps?: HelperGpu["apps"]): HelperGpu => ({
    name: "GPU",
    vendor: "AMD",
    vendorId: 1,
    deviceId: 2,
    integrated: false,
    dedicatedTotalMib: 8192,
    sharedTotalMib: null,
    dedicatedUsedMib: 100,
    sharedUsedMib: null,
    apps,
  });
  const reading = (over: Partial<HelperReading>): HelperReading => ({
    os: "windows",
    gpus: [gpu()],
    ram: null,
    memory: null,
    llamaRamMib: 0,
    topRam: null,
    kvRows: null,
    readAt: 0,
    ...over,
  });

  it("keeps the last apps lists when this poll did not ask for them", () => {
    const prev = reading({ topRam: [{ name: "Chrome", mib: 400 }], gpus: [gpu([{ name: "Blender", mib: 900 }])] });
    const next = reading({ llamaRamMib: 7 });
    const merged = helper.keepAppsFrom(next, prev, false);
    expect(merged.topRam).toEqual([{ name: "Chrome", mib: 400 }]);
    expect(merged.gpus[0].apps).toEqual([{ name: "Blender", mib: 900 }]);
    expect(merged.llamaRamMib).toBe(7);
  });

  it("takes the new lists when this poll asked for them", () => {
    const prev = reading({ topRam: [{ name: "Chrome", mib: 400 }] });
    const next = reading({ topRam: [{ name: "Code", mib: 300 }] });
    expect(helper.keepAppsFrom(next, prev, true).topRam).toEqual([{ name: "Code", mib: 300 }]);
  });

  it("returns the reading as it is when there is none before", () => {
    const next = reading({});
    expect(helper.keepAppsFrom(next, null, false)).toBe(next);
  });
});

function ports(): FakePort[] {
  return fakeChrome.ports;
}

function osOf(r: HelperResult): string | null {
  return r.ok ? r.reading.os : null;
}

describe("toResult: the machine's RAM", () => {
  const memoryOf = (memory: unknown) => {
    const r = helper.toResult({ ok: true, gpus: [], memory });
    return r.ok ? r.reading.memory : undefined;
  };
  it("passes both figures on, never more available than there is", () => {
    expect(memoryOf({ totalMib: 32000, availableMib: 20000 })).toEqual({ totalMib: 32000, availableMib: 20000 });
    expect(memoryOf({ totalMib: 32000, availableMib: 40000 })).toEqual({ totalMib: 32000, availableMib: 32000 });
  });
  it("is null from an older helper", () => {
    for (const m of [undefined, null, {}, { totalMib: 0, availableMib: 0 }]) expect(memoryOf(m)).toBeNull();
  });
});

describe("toResult: the worker's K/V row-list answer", () => {
  const gpu = {
    name: "NVIDIA GeForce RTX 3080",
    vendor: "NVIDIA",
    vendorId: 0x10de,
    deviceId: 0,
    integrated: false,
    dedicatedTotalMib: 10240,
    sharedTotalMib: null,
    dedicatedUsedMib: 0,
    sharedUsedMib: null,
  };
  it("passes it to the reading and every GPU", () => {
    const r = helper.toResult({ ok: true, gpus: [gpu], kvRows: { build: "b13171", backend: "cuda", kvRows: false } });
    expect(r.ok && r.reading.kvRows).toEqual({ build: "b13171", backend: "cuda", kvRows: false });
    expect(r.ok && r.reading.gpus[0].kvRows?.kvRows).toBe(false);
  });
  it("is null from an older helper or without an answer", () => {
    for (const kvRows of [undefined, null, { build: "b13171", backend: "cuda", kvRows: "yes" }]) {
      const r = helper.toResult({ ok: true, gpus: [gpu], kvRows });
      expect(r.ok && r.reading.kvRows).toBeNull();
      expect(r.ok && r.reading.gpus[0].kvRows).toBeNull();
    }
  });
});
