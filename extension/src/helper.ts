// The worker's VRAM host (app/worker/chrome-host/, registered by the worker
// installer and updater). Chrome exposes no VRAM figures to extensions, so
// this native-messaging host reads them:
// DXGI + the GPU Adapter Memory counters on Windows (any vendor), DRM sysfs
// and nvidia-smi on Linux, sysctl/vm_stat on macOS.

export const HELPER_NAME = "com.llamatoaster.vram";

export interface HelperGpu {
  name: string;
  vendor: string;
  vendorId: number;
  deviceId: number;
  /** A carve-out of <= 512 MiB: the GPU really runs from shared RAM. */
  integrated: boolean;
  dedicatedTotalMib: number;
  sharedTotalMib: number | null;
  dedicatedUsedMib: number | null;
  sharedUsedMib: number | null;
  /** macOS: how much of the unified pool Metal lets the GPU hold (read from Metal, else iogpu.wired_limit_mb when set, else null). */
  gpuLimitMib?: number | null;
  gpuLimitSource?: "metal" | "sysctl" | "estimate";
  /** macOS: `sw_vers -productVersion`, for the estimate when gpuLimitMib is null. */
  macosVersion?: string | null;
  /** What this machine's llama.cpp processes (LlamaToaster's own) hold on this GPU. */
  llamaDedicatedMib?: number;
  llamaSharedMib?: number;
  /** The apps holding the most dedicated VRAM on this GPU (only when asked for apps; null where the driver names no processes). */
  apps?: HelperApp[] | null;
  /** The machine's llama.cpp answer on K/V row-list attention, the same on every GPU (HelperReading.kvRows). */
  kvRows?: HelperKvRows | null;
}

/** The worker's probe of its active llama.cpp build (app/worker/src/kvRows.ts):
 * whether pooled sparse attention reads K/V through row lists on this machine. */
export interface HelperKvRows {
  build: string;
  backend: string;
  kvRows: boolean;
}

/** One app (all its processes together) and the memory it holds. */
export interface HelperApp {
  name: string;
  mib: number;
}

/** The installed RAM, from SMBIOS (Windows: Win32_PhysicalMemory; macOS:
 * system_profiler; Linux: dmidecode, which usually needs root). */
export interface HelperRam {
  /** "DDR4", "DDR5", "LPDDR5", ... null when the firmware doesn't say. */
  type: string | null;
  /** The speed the memory runs at, MT/s (the slowest module's). */
  mts: number | null;
  /** The modules' rated speed, MT/s, when it differs (XMP/EXPO off, mixed kits). */
  ratedMts: number | null;
  modules: number;
}

export interface HelperMemory {
  totalMib: number;
  availableMib: number;
}

export interface HelperReading {
  os: string;
  gpus: HelperGpu[];
  /** Only when asked for ({ ram: true }) and the helper is new enough. */
  ram: HelperRam | null;
  /** The machine's RAM, total and available now. Null from a helper older than Firefox support. Used
   * where the browser has no figure of its own (Firefox). */
  memory: HelperMemory | null;
  /** Resident RAM of the llama.cpp processes. */
  llamaRamMib: number;
  /** The apps holding the most RAM (only when asked for apps and the helper is new enough). */
  topRam: HelperApp[] | null;
  /** Null without a worker answer (no worker, not probed yet, an older helper). */
  kvRows: HelperKvRows | null;
  readAt: number;
}

export type HelperResult = { ok: true; reading: HelperReading } | { ok: false; missing: boolean; error: string };

type ReadOpts = { ram?: boolean; apps?: boolean };

/** A reply later than this means the host is stuck: its port is dropped and the requests waiting on it fail. */
export const REPLY_TIMEOUT_MS = 15_000;
/** The port stays open this long after the last reply, then closes and the host process exits. */
export const IDLE_CLOSE_MS = 30_000;

interface Asking {
  key: string;
  message: { cmd: "read"; ram: boolean; apps: boolean };
  done: (r: HelperResult) => void;
}

// One long-lived native port per extension page or service worker. Starting the
// host is the expensive part (PowerShell, then its first read), so the port stays
// open and the host answers each request in turn. Replies carry no id, so one
// request is on the wire at a time; a request identical to one still waiting
// shares that request's answer.
let port: chrome.runtime.Port | null = null;
let onWire: Asking | null = null;
let wireTimer: ReturnType<typeof setTimeout> | null = null;
const waiting: Asking[] = [];
const pending = new Map<string, Promise<HelperResult>>();
let idleTimer: ReturnType<typeof setTimeout> | null = null;

function failure(
  msg: string,
  missing = /not found|forbidden|not allowed|no such native application/i.test(msg)
): HelperResult {
  return { ok: false, missing, error: msg };
}

function toKvRows(v: unknown): HelperKvRows | null {
  const r = v as Partial<HelperKvRows> | null | undefined;
  return r && typeof r.kvRows === "boolean"
    ? { build: String(r.build ?? ""), backend: String(r.backend ?? ""), kvRows: r.kvRows }
    : null;
}

function toMemory(v: unknown): HelperMemory | null {
  const m = v as Partial<HelperMemory> | null | undefined;
  return m && typeof m.totalMib === "number" && m.totalMib > 0 && typeof m.availableMib === "number"
    ? { totalMib: m.totalMib, availableMib: Math.max(0, Math.min(m.totalMib, m.availableMib)) }
    : null;
}

export function toResult(
  resp:
    | {
        ok?: boolean;
        error?: string;
        os?: string;
        gpus?: HelperGpu[];
        ram?: HelperRam | null;
        memory?: unknown;
        llamaRamMib?: number;
        topRam?: HelperApp[] | null;
        kvRows?: unknown;
      }
    | undefined
): HelperResult {
  if (!resp) return failure("no reply");
  if (!resp.ok) return { ok: false, missing: false, error: String(resp.error ?? "helper error") };
  const kvRows = toKvRows(resp.kvRows);
  const gpus = (resp.gpus ?? []).map((g) => ({ ...g, kvRows }));
  return {
    ok: true,
    reading: {
      os: resp.os ?? "",
      gpus,
      ram: resp.ram ?? null,
      memory: toMemory(resp.memory),
      llamaRamMib: resp.llamaRamMib ?? 0,
      topRam: Array.isArray(resp.topRam) ? resp.topRam : null,
      kvRows,
      readAt: Date.now(),
    },
  };
}

function settle(a: Asking, r: HelperResult) {
  pending.delete(a.key);
  a.done(r);
}

/** Fails the request on the wire and every request waiting behind it. */
function failAll(msg: string, missing?: boolean) {
  const failed = [onWire, ...waiting].filter((a): a is Asking => a !== null);
  onWire = null;
  waiting.length = 0;
  if (wireTimer) clearTimeout(wireTimer);
  wireTimer = null;
  for (const a of failed) settle(a, failure(msg, missing));
}

function onMessage(resp: Parameters<typeof toResult>[0]) {
  const a = onWire;
  if (!a) return;
  onWire = null;
  if (wireTimer) clearTimeout(wireTimer);
  wireTimer = null;
  settle(a, toResult(resp));
  pump();
}

function onDisconnect(closed: chrome.runtime.Port) {
  // Reading lastError also stops Chrome logging it as unchecked.
  // Firefox gives the reason on the port instead.
  const msg =
    chrome.runtime.lastError?.message ??
    (closed as { error?: { message?: string } | null }).error?.message ??
    "The helper closed the connection.";
  if (closed !== port) return; // a port this module already dropped
  port = null;
  failAll(msg);
}

function openPort(): chrome.runtime.Port {
  if (!port) {
    const p = chrome.runtime.connectNative(HELPER_NAME);
    p.onMessage.addListener(onMessage);
    p.onDisconnect.addListener(() => onDisconnect(p));
    port = p;
  }
  return port;
}

function pump() {
  if (onWire) return;
  const next = waiting.shift();
  if (!next) {
    armIdleClose();
    return;
  }
  if (idleTimer) clearTimeout(idleTimer);
  idleTimer = null;
  onWire = next;
  wireTimer = setTimeout(() => {
    wireTimer = null;
    const p = port;
    port = null;
    failAll(`The helper did not answer within ${REPLY_TIMEOUT_MS / 1000} s.`);
    try {
      p?.disconnect();
    } catch {
      /* already closed */
    }
  }, REPLY_TIMEOUT_MS);
  let p: chrome.runtime.Port;
  try {
    p = openPort();
  } catch (e) {
    failAll(e instanceof Error ? e.message : String(e), true);
    return;
  }
  try {
    p.postMessage(next.message);
  } catch {
    // A host that is not installed closes the port: onDisconnect fails the request with Chrome's reason.
  }
}

function armIdleClose() {
  if (!port || idleTimer) return;
  idleTimer = setTimeout(() => {
    idleTimer = null;
    if (onWire || waiting.length) return;
    const p = port;
    port = null;
    try {
      p?.disconnect();
    } catch {
      /* already closed */
    }
  }, IDLE_CLOSE_MS);
}

/** Ask the helper for a reading. Only works from extension pages and the service worker. */
export function readHelper(opts: ReadOpts = {}): Promise<HelperResult> {
  const message = { cmd: "read" as const, ram: !!opts.ram, apps: !!opts.apps };
  const key = JSON.stringify(message);
  const same = pending.get(key);
  if (same) return same;
  const answer = new Promise<HelperResult>((done) => waiting.push({ key, message, done }));
  pending.set(key, answer);
  pump();
  return answer;
}

/** The apps lists are asked for on some polls only. On the others, keep the lists read last time. */
export function keepAppsFrom(next: HelperReading, prev: HelperReading | null, asked: boolean): HelperReading {
  if (asked || !prev) return next;
  return { ...next, topRam: prev.topRam, gpus: next.gpus.map((g, i) => ({ ...g, apps: prev.gpus[i]?.apps })) };
}

/** The GPU a model would run on: the discrete card with the most VRAM, else the integrated one. */
export function primaryGpu(r: HelperReading | null): HelperGpu | null {
  if (!r || r.gpus.length === 0) return null;
  const discrete = r.gpus.filter((g) => !g.integrated).sort((a, b) => b.dedicatedTotalMib - a.dedicatedTotalMib);
  return discrete[0] ?? r.gpus[0];
}

/** "DDR4-3600", "LPDDR5-6400", "DDR5-4800 (rated 6000)"; null when nothing is known. */
export function ramLabel(r: HelperRam | null | undefined): string | null {
  if (!r || (!r.type && !r.mts)) return null;
  const base = [r.type, r.mts].filter(Boolean).join("-");
  return r.ratedMts && r.mts && r.ratedMts > r.mts ? `${base} (rated ${r.ratedMts})` : base;
}
