// The content script's one port to the service worker, and asking over it.

import type { HeaderError } from "./hfHeader";

let port: chrome.runtime.Port | null = null;
let nextId = 1;
const waiting = new Map<
  number,
  { resolve: (v: any) => void; reject: (e: Error) => void; progress?: (p: any) => void }
>();

function getPort(): chrome.runtime.Port {
  if (port) return port;
  port = chrome.runtime.connect({ name: "lt" });
  port.onMessage.addListener(
    (msg: {
      id: number;
      ok?: boolean;
      result?: unknown;
      error?: string;
      reason?: HeaderError["reason"];
      progress?: unknown;
    }) => {
      const w = waiting.get(msg.id);
      if (!w) return;
      if (msg.progress) return w.progress?.(msg.progress);
      waiting.delete(msg.id);
      if (msg.ok) w.resolve(msg.result);
      else w.reject(Object.assign(new Error(msg.error ?? "failed"), { reason: msg.reason }));
    }
  );
  port.onDisconnect.addListener(() => {
    port = null;
    for (const w of waiting.values()) w.reject(new Error("The extension restarted; try again"));
    waiting.clear();
  });
  return port;
}

/** Closes the port and fails every request still waiting on it with `reason`. */
export function disconnectPort(reason: string) {
  const p = port;
  port = null;
  try {
    p?.disconnect();
  } catch {
    // already closed
  }
  const stale = [...waiting.values()];
  waiting.clear();
  for (const w of stale) w.reject(new Error(reason));
}

// Leaving the page can freeze it in the back/forward cache, which closes the port from under it and makes Chrome
// log "The page keeping the extension port is moved into back/forward cache". Close it ourselves first; the next
// request (after the page is shown again) opens a new one. disconnect() doesn't fire onDisconnect here, so reset by hand.
window.addEventListener("pagehide", () => {
  if (port) disconnectPort("The page was left; try again");
});

// A reply that never comes (a stalled Hugging Face connection, a service worker that went away without closing the
// port) must not leave the check running for ever: it would spin the toaster for good and make clicks do nothing.
// The clock restarts on every progress message, so a slow but moving download is left alone.
const REPLY_IDLE_MS: Record<string, number> = { facts: 120_000 };
const REPLY_IDLE_DEFAULT_MS = 30_000;

export function ask<T>(msg: Record<string, unknown>, progress?: (p: any) => void): Promise<T> {
  const id = nextId++;
  const idleMs = REPLY_IDLE_MS[String(msg.type)] ?? REPLY_IDLE_DEFAULT_MS;
  return new Promise<T>((resolve, reject) => {
    let timer: ReturnType<typeof setTimeout> | undefined;
    const arm = () => {
      clearTimeout(timer);
      timer = setTimeout(() => {
        waiting.delete(id);
        reject(new Error("Hugging Face did not answer in time; click the toaster to try again"));
      }, idleMs);
    };
    waiting.set(id, {
      resolve: (v) => (clearTimeout(timer), resolve(v)),
      reject: (e) => (clearTimeout(timer), reject(e)),
      progress: (p) => (arm(), progress?.(p)),
    });
    arm();
    try {
      getPort().postMessage({ ...msg, id });
    } catch (err) {
      waiting.delete(id);
      clearTimeout(timer);
      reject(err instanceof Error ? err : new Error(String(err)));
    }
  });
}
