import { setTimeout as sleepUntil } from "node:timers/promises";
import { log } from "./log.js";

const HF_REPO_PATTERN = /^[A-Za-z0-9][A-Za-z0-9_.-]*\/[A-Za-z0-9][A-Za-z0-9_.-]*$/;

export function validateHfRepo(repo: string): void {
  if (!HF_REPO_PATTERN.test(repo)) throw new Error(`invalid hf_repo: ${repo}`);
}

export function validateHfFile(file: string): void {
  if (!file || file.includes("..") || file.startsWith("/") || file.includes("\0")) {
    throw new Error(`invalid hf_file: ${file}`);
  }
}

export function hfResolveUrl(repo: string, file: string): string {
  const encRepo = repo.split("/").map(encodeURIComponent).join("/");
  const encFile = file.split("/").map(encodeURIComponent).join("/");
  return `https://huggingface.co/${encRepo}/resolve/main/${encFile}`;
}

// --- Hugging Face auth + resolver helpers (mirrors app/server/src/hf-rate-limit.ts) ---

function getWorkerHfToken(): string | undefined {
  const raw =
    process.env.HF_TOKEN ??
    process.env.HF_API_KEY ??
    process.env.HUGGING_FACE_HUB_TOKEN ??
    process.env.HUGGINGFACE_TOKEN ??
    process.env.HUGGINGFACE_HUB_TOKEN;
  const trimmed = raw?.trim();
  return trimmed ? trimmed : undefined;
}

export function getWorkerHfHeaders(extra?: Record<string, string>): Record<string, string> {
  const headers: Record<string, string> = { ...extra };
  const token = getWorkerHfToken();
  if (token && !headers.authorization && !headers.Authorization) {
    headers.authorization = `Bearer ${token}`;
  }
  if (!headers["user-agent"] && !headers["User-Agent"]) headers["user-agent"] = "llamatoaster-worker";
  return headers;
}

// Fetched BEFORE download to obtain expected SHA256 (LFS oid) for verification.
// Same source of truth as app/server/src/hf.ts's listHfGgufFiles: HF's tree API
// (/api/models/{repo}/tree/main?recursive=true) returns a JSON *ARRAY* of
// {type, path, lfs:{oid}} entries paginated via Link headers. There is no
// single-file form of this endpoint -- appending the filename to the path
// (/tree/main/{file}) 404s even for existing root-level files, and parsing
// the response as a lone {lfs} object can never work. Returns null if hash
// can't be determined (non-LFS, API error, timeout) -- callers fall back to
// post-hash index existence check and treat as unknown.
// Uses Bearer token when HF_TOKEN is set -- bumps from anonymous 500->1000 api
// and 3000->5000 resolvers limits per 5-minute window (PRO 2500/12000 etc),
// and handles 429 by respecting the RateLimit t= header.
function parseHfNextLink(header: string | null): string | null {
  if (!header) return null;
  const m = header.match(/<([^>]+)>;\s*rel="next"/i);
  return m?.[1] ?? null;
}

// `signal` ends the lookup early, a rate-limit wait included: it then returns null.
export async function fetchExpectedSha256(
  repoId: string,
  filename: string,
  signal: AbortSignal,
  timeoutMs = 15_000
): Promise<string | null> {
  const requestSignal = () => AbortSignal.any([signal, AbortSignal.timeout(timeoutMs)]);
  try {
    const encRepo = repoId.split("/").map(encodeURIComponent).join("/");
    let url: string | null = `https://huggingface.co/api/models/${encRepo}/tree/main?recursive=true`;
    let pages = 0;
    while (url) {
      let res = await fetch(url, { headers: getWorkerHfHeaders(), signal: requestSignal() });
      if (res.status === 429) {
        const tRaw = res.headers.get("ratelimit") ?? res.headers.get("RateLimit") ?? "";
        const tm = tRaw.match(/t\s*=\s*(\d+)/i) ?? res.headers.get("retry-after")?.match(/(\d+)/);
        const waitSec = tm ? Number(tm[1]) : 15;
        const waitMs = Number.isFinite(waitSec) && waitSec > 0 && waitSec <= 300 ? waitSec * 1000 : 15000;
        log.warn(
          `[hf] fetchExpectedSha256 429 for ${repoId}/${filename} -- retrying after ${Math.ceil(waitMs / 1000)}s`
        );
        await sleepUntil(waitMs, undefined, { signal });
        res = await fetch(url, { headers: getWorkerHfHeaders(), signal: requestSignal() });
      }
      if (!res.ok) return null;
      // A non-array body here means HF changed its response shape or an error
      // object slipped through with a 2xx status -- either way we can't trust it.
      const data = (await res.json()) as Array<{ type?: string; path?: string; lfs?: { oid?: string } }>;
      if (!Array.isArray(data)) return null;
      for (const e of data) {
        // hf_file comes straight from HF's own listings, so exact case should
        // match; the lowercase fallback just tolerates clients that hand us a
        // differently-cased path.
        if (
          (e.type ?? "file") === "file" &&
          e.path != null &&
          (e.path === filename || e.path.toLowerCase() === filename.toLowerCase())
        ) {
          return e.lfs?.oid ?? null;
        }
      }
      url = parseHfNextLink(res.headers.get("link"));
      pages++;
      if (pages > 500) return null; // defensive cap, mirrors app/server/src/hf.ts
    }
    return null;
  } catch {
    return null;
  }
}
