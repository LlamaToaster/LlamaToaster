import { primaryGpu, readHelper, type HelperReading } from "./helper";
// Service worker: everything that talks to the network. Content scripts on
// huggingface.co ask it for a repo's file list and for each file's header
// facts over a port, and get progress back on the same port. Facts are cached
// in chrome.storage.local (they are a few KB per file), so a page opened again
// costs no download.

import { HeaderError, readModelFacts, shownError, type ModelFacts } from "./hfHeader";
import type { NotModelKind } from "./headerKind";
import { rateLimitError } from "./rateLimit";
import { readRam, type RamReading } from "./hardware";
import { sidebarAction } from "./platform";
import { getSettings, setSettings } from "./settings";
import { fromExtensionPage, fromHfPage } from "./senders";
import { storedKeys } from "./storageKeys";

// The toolbar button opens the popup, or the side panel once the user has
// docked it there (the popup's "Side panel" button; "Use popup" undoes it).
async function applyDock() {
  try {
    const { sidePanel } = await getSettings();
    await chrome.action.setPopup({ popup: sidePanel ? "" : "popup.html" });
    // Firefox has no such setting: with no popup set, the click arrives at onClicked below.
    if (!sidebarAction()) await chrome.sidePanel.setPanelBehavior({ openPanelOnActionClick: sidePanel });
  } catch (err) {
    console.warn("LlamaToaster: could not set the toolbar button", err);
  }
}
if (sidebarAction()) chrome.action.onClicked.addListener(() => void sidebarAction()?.toggle());
let lastDock: boolean | undefined;
chrome.storage.onChanged.addListener((changes) => {
  const next = (changes.settings?.newValue as { sidePanel?: boolean } | undefined)?.sidePanel;
  if (changes.settings && next !== lastDock) {
    lastDock = next;
    void applyDock();
  }
});
chrome.runtime.onStartup.addListener(() => void applyDock());
chrome.runtime.onInstalled.addListener(() => void applyDock());
void applyDock();

// Bumped when ModelFacts gained mtpLayers: an entry cached without it would read
// as "no MTP head" for a quant that keeps one. 3: the breakdown keeps the MTP
// head and the engram (per_layer_token_embd) apart from the weights it places. 4: the
// breakdown records weights stored with a weight scale. 5: drafts, LoRAs and parts of a model
// are told by the header (headerKind.ts); an older entry may hold one as a model.
// 6: rows a token reads from the n-gram table, separate tables, and DeepSeek-V4.1 files llama.cpp refuses.
const FACTS_VERSION = 6;
const MAX_CACHED = 400;

interface CachedFacts {
  v: number;
  key: string;
  at: number;
  /** Null for a file that is not a model by itself; kind says what it is (headerKind.ts). */
  facts: ModelFacts | null;
  kind?: NotModelKind;
}

const factsKey = (repo: string, file: string, sha: string | null) => `facts:${repo}/${file}@${sha ?? "main"}`;

async function cachedFacts(key: string): Promise<CachedFacts | null> {
  const got = await chrome.storage.local.get(key);
  const c = got[key] as CachedFacts | undefined;
  return c && c.v === FACTS_VERSION ? c : null;
}

async function storeFacts(key: string, facts: ModelFacts | null, kind?: NotModelKind): Promise<void> {
  await chrome.storage.local.set({
    [key]: { v: FACTS_VERSION, key, at: Date.now(), facts, ...(kind ? { kind } : {}) } satisfies CachedFacts,
  });
  const keys = (await storedKeys(chrome.storage.local)).filter((k) => k.startsWith("facts:"));
  if (keys.length > MAX_CACHED) {
    const cached = await chrome.storage.local.get(keys);
    const oldest = keys
      .sort((a, b) => (cached[a] as CachedFacts).at - (cached[b] as CachedFacts).at)
      .slice(0, keys.length - MAX_CACHED);
    await chrome.storage.local.remove(oldest);
  }
}

export interface RepoFile {
  path: string;
  size: number | null;
}

async function listRepo(repo: string): Promise<{ sha: string | null; files: RepoFile[] }> {
  const res = await fetch(`https://huggingface.co/api/models/${repo}?blobs=true`, {
    credentials: "include",
    signal: AbortSignal.timeout(30_000),
  });
  if (res.status === 429) throw new Error(rateLimitError(res.headers));
  if (!res.ok) throw new Error(`Hugging Face API: HTTP ${res.status}`);
  const body = (await res.json()) as { sha?: string; siblings?: { rfilename: string; size?: number }[] };
  return {
    sha: body.sha ?? null,
    files: (body.siblings ?? []).map((s) => ({ path: s.rfilename, size: s.size ?? null })),
  };
}

type Req =
  | { type: "list"; id: number; repo: string }
  | {
      type: "facts";
      id: number;
      repo: string;
      file: string;
      parts?: string[];
      tables?: { path: string; bytes: number }[];
      sha: string | null;
      force?: boolean;
      cacheOnly?: boolean;
      long?: boolean;
    }
  | { type: "hasCached"; id: number; repo: string }
  | { type: "ram"; id: number };

// One helper call every few seconds at most: each one is a request on the helper port (helper.ts).
let helperCache: { at: number; reading: HelperReading | null } | null = null;
async function helperReading(): Promise<HelperReading | null> {
  if (helperCache && Date.now() - helperCache.at < 5000) return helperCache.reading;
  const r = await readHelper();
  helperCache = { at: Date.now(), reading: r.ok ? r.reading : null };
  return helperCache.reading;
}

// The popup reads the helper through here, so the whole extension runs one host process
// (each context that calls readHelper opens its own port, and with it its own host).
chrome.runtime.onMessage.addListener(
  (req: { type?: string; ram?: boolean; apps?: boolean; on?: boolean }, sender, reply) => {
    if (!fromExtensionPage(sender, chrome.runtime.id, chrome.runtime.getURL(""))) return;
    // From Firefox's popup or sidebar, which is gone right after asking.
    if (req?.type === "dock") {
      void setSettings({ sidePanel: !!req.on });
      return;
    }
    if (req?.type !== "helperRead") return;
    void readHelper({ ram: !!req.ram, apps: !!req.apps }).then((r) => {
      if (r.ok) helperCache = { at: Date.now(), reading: r.reading };
      reply(r);
    });
    return true;
  }
);

chrome.runtime.onConnect.addListener((port) => {
  if (port.name !== "lt") return;
  if (!fromHfPage(port.sender, chrome.runtime.id)) {
    port.disconnect();
    return;
  }
  let alive = true;
  port.onDisconnect.addListener(() => {
    alive = false;
  });
  const send = (msg: unknown) => {
    if (alive) port.postMessage(msg);
  };

  port.onMessage.addListener(async (req: Req) => {
    try {
      if (req.type === "list") {
        send({ id: req.id, ok: true, result: await listRepo(req.repo) });
      } else if (req.type === "hasCached") {
        const keys = await storedKeys(chrome.storage.local);
        send({ id: req.id, ok: true, result: keys.some((k) => k.startsWith(`facts:${req.repo}/`)) });
      } else if (req.type === "ram") {
        const [m, h] = await Promise.all([readRam(), helperReading()]);
        const size = m ?? h?.memory ?? null;
        send({
          id: req.id,
          ok: true,
          result: {
            totalMib: size?.totalMib ?? null,
            availableMib: size?.availableMib ?? null,
            helper: primaryGpu(h),
            llamaRamMib: h?.llamaRamMib ?? 0,
          } satisfies RamReading,
        });
      } else if (req.type === "facts") {
        const key = factsKey(req.repo, req.file, req.sha);
        const hit = req.force ? null : await cachedFacts(key);
        if (hit || req.cacheOnly) {
          send({ id: req.id, ok: true, result: { facts: hit?.facts ?? null, kind: hit?.kind, cached: true } });
          return;
        }
        let kind: NotModelKind | undefined;
        const facts = await readModelFacts(req.repo, req.file, {
          revision: req.sha ?? "main",
          parts: req.parts,
          tables: req.tables,
          long: req.long,
          onProgress: (p) => send({ id: req.id, progress: p }),
        }).catch((err) => {
          if (err instanceof HeaderError && err.kind) {
            kind = err.kind;
            return null;
          }
          throw err;
        });
        await storeFacts(key, facts, kind);
        send({ id: req.id, ok: true, result: { facts, kind, cached: false } });
      }
    } catch (err) {
      const message = shownError(err);
      send({ id: req.id, ok: false, error: message, reason: err instanceof HeaderError ? err.reason : "http" });
    }
  });
});
