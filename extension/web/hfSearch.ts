// Hugging Face search and a repo's quant table, as the LlamaToaster app's
// Models page has them (app/server/src/hf.ts searchHfGgufModels / listHfGgufFiles,
// app/client/src/modelGrouping.ts groupHfFilesByTier), called straight from the
// browser: the Hub API answers with CORS, Link header included.

import { auxTags } from "../../shared/hfAuxFiles";
import { extraQuant } from "../../shared/quantName";
import { TABLE_TAG, tableFiles, type ChipTag } from "../src/fileMap";
import { rateLimitError } from "../src/rateLimit";
import { hfFetch } from "./hfFetch";

export type HfSortField = "relevance" | "downloads" | "likes" | "newest" | "updated";
export const HF_SORT_OPTIONS: { value: HfSortField; label: string }[] = [
  { value: "relevance", label: "Relevance" },
  { value: "downloads", label: "Downloads" },
  { value: "likes", label: "Likes" },
  { value: "newest", label: "Newest" },
  { value: "updated", label: "Recently updated" },
];
const HF_SORT_SERVER_FIELD: Partial<Record<HfSortField, string>> = {
  downloads: "downloads",
  likes: "likes",
  newest: "createdAt",
  updated: "lastModified",
};
const PAGE_SIZE = 15;

export interface HfSearchResult {
  id: string;
  downloads: number;
  likes: number;
  created_at: string | null;
  last_modified: string | null;
}
export interface HfSearchPage {
  results: HfSearchResult[];
  nextCursor: string | null;
}

export function parseNextLink(linkHeader: string | null): string | null {
  const m = linkHeader?.match(/<([^>]+)>\s*;\s*rel="next"/);
  if (!m) return null;
  try {
    new URL(m[1]);
    return m[1];
  } catch {
    return null;
  }
}

/** One page of GGUF repos. An empty query lists them all (the app's default listing). */
export async function searchHfGgufModels(
  query: string,
  sort: HfSortField,
  dir: "asc" | "desc",
  cursor: string | null,
  signal?: AbortSignal
): Promise<HfSearchPage> {
  const params = new URLSearchParams({ filter: "gguf", limit: String(PAGE_SIZE) });
  if (query.trim()) params.set("search", query.trim());
  const field = HF_SORT_SERVER_FIELD[sort];
  if (field) {
    params.set("sort", field);
    params.set("direction", dir === "asc" ? "1" : "-1");
  }
  if (cursor) params.set("cursor", cursor);
  for (const f of ["downloads", "likes", "createdAt", "lastModified"]) params.append("expand", f);
  const res = await hfFetch(`https://huggingface.co/api/models?${params}`, { signal });
  if (res.status === 429) throw new Error(rateLimitError(res.headers));
  if (!res.ok) throw new Error(`HF search failed: ${res.status}`);
  const data = (await res.json()) as {
    id: string;
    downloads?: number;
    likes?: number;
    createdAt?: string;
    lastModified?: string;
  }[];
  const next = parseNextLink(res.headers.get("link"));
  return {
    results: data.map((m) => ({
      id: m.id,
      downloads: m.downloads ?? 0,
      likes: m.likes ?? 0,
      created_at: typeof m.createdAt === "string" ? m.createdAt : null,
      last_modified: typeof m.lastModified === "string" ? m.lastModified : null,
    })),
    nextCursor: next ? new URL(next).searchParams.get("cursor") : null,
  };
}

export interface HfFileEntry {
  path: string;
  size_bytes: number;
}

/** Every .gguf in the repo, all tree pages walked. */
export async function listHfGgufFiles(repoId: string, signal?: AbortSignal): Promise<HfFileEntry[]> {
  const enc = repoId.split("/").map(encodeURIComponent).join("/");
  let url: string | null = `https://huggingface.co/api/models/${enc}/tree/main?recursive=true`;
  const files: HfFileEntry[] = [];
  for (let pages = 0; url && pages < 50; pages++) {
    const res: Response = await hfFetch(url, { signal });
    if (res.status === 401 || res.status === 403)
      throw new Error(
        "This repository is gated or private. The Chrome extension can read it with your Hugging Face session; a web page can't."
      );
    if (res.status === 404) throw new Error("Repository not found.");
    if (res.status === 429) throw new Error(rateLimitError(res.headers));
    if (!res.ok) throw new Error(`HF tree fetch failed: ${res.status}`);
    const data = (await res.json()) as { type: string; path: string; size?: number; lfs?: { size?: number } }[];
    for (const e of data)
      if (e.type === "file" && e.path.toLowerCase().endsWith(".gguf"))
        files.push({ path: e.path, size_bytes: e.lfs?.size ?? e.size ?? 0 });
    url = parseNextLink(res.headers.get("link"));
  }
  return files;
}

/* ---------- the bit-width table (app/client/src/modelGrouping.ts) ---------- */

const QUANT_PATTERN = /(?:^|[-_.])(UD[-_])?((?:IQ|Q|MXFP)[0-9]+(?:_[A-Z0-9]+)*|F16|F32|BF16)(?=[-_.]|$)/i;

export function extractQuant(filename: string): string | null {
  const m = filename.match(QUANT_PATTERN);
  if (!m) return extraQuant(filename);
  return (m[1] ? "UD-" : "") + m[2].toUpperCase();
}

function quantBitRank(quant: string | null): number {
  if (!quant) return Infinity;
  const code = quant.replace(/^UD-/, "");
  if (/^F32$/i.test(code)) return 32;
  if (/^(F16|BF16)$/i.test(code)) return 16;
  const m = code.match(/^(?:I?Q|TQ|MXFP|NVFP)(\d+)/i);
  return m ? Number(m[1]) : Infinity;
}

export interface HfQuantChip {
  /** Shard 1, or the file itself: what llama.cpp is pointed at. */
  file: string;
  label: string;
  kind: "quant" | "aux" | "mmproj" | "imatrix";
  aux?: ChipTag;
  files: HfFileEntry[];
  sizeBytes: number;
}
export interface HfQuantTier {
  label: string;
  chips: HfQuantChip[];
}

const SHARD_SUFFIX = /-\d{5}-of-\d{5}\.gguf$/i;

export function groupHfFilesByTier(files: HfFileEntry[]): HfQuantTier[] {
  const chips = new Map<string, HfQuantChip>();
  for (const f of [...files].sort((a, b) => a.path.localeCompare(b.path))) {
    const key = f.path.replace(SHARD_SUFFIX, "");
    const name = f.path.split("/").pop() ?? f.path;
    const chip = chips.get(key);
    if (chip) {
      chip.files.push(f);
      chip.sizeBytes += f.size_bytes;
      continue;
    }
    chips.set(key, {
      file: f.path,
      label: extractQuant(name) ?? name.replace(/\.gguf$/i, ""),
      kind: /(^|\/)mmproj/i.test(f.path) ? "mmproj" : /imatrix/i.test(f.path) ? "imatrix" : "quant",
      files: [f],
      sizeBytes: f.size_bytes,
    });
  }
  const rankOf = (chip: HfQuantChip) =>
    chip.kind === "mmproj" || chip.kind === "imatrix"
      ? Infinity
      : quantBitRank(extractQuant(chip.file.split("/").pop() ?? chip.file));
  const table = [...chips.values()].filter((c) => c.kind === "quant" || c.kind === "aux");
  const tags = auxTags(table.map((c) => ({ path: c.file, sizeBytes: c.sizeBytes, level: String(rankOf(c)) })));
  const tables = new Set(tableFiles(files.map((f) => ({ path: f.path, size: f.size_bytes }))));
  const tiers = new Map<number, HfQuantChip[]>();
  for (const chip of chips.values()) {
    const tag = tables.has(chip.file) ? TABLE_TAG : tags.get(chip.file);
    // As big as the models beside it ("…-MTP-Q4_K_M"): badged, and checked like one.
    const checked = tag != null && "role" in tag && tag.role !== "standalone";
    if (tag) Object.assign(chip, { kind: checked ? "quant" : "aux", aux: tag });
    const rank = rankOf(chip);
    tiers.set(rank, [...(tiers.get(rank) ?? []), chip]);
  }
  return [...tiers.entries()]
    .sort(([a], [b]) => a - b)
    .map(([rank, list]) => ({
      label: Number.isFinite(rank) ? `${rank}-bit` : "Other",
      chips: list.sort((a, b) => a.sizeBytes - b.sizeBytes),
    }));
}

export function formatRelativeTime(iso: string | null): string | null {
  if (!iso) return null;
  const t = Date.parse(iso);
  if (!Number.isFinite(t)) return null;
  const s = Math.max(0, (Date.now() - t) / 1000);
  const units: [number, string][] = [
    [31536000, "year"],
    [2592000, "month"],
    [604800, "week"],
    [86400, "day"],
    [3600, "hour"],
    [60, "minute"],
  ];
  for (const [sec, name] of units) {
    const n = Math.floor(s / sec);
    if (n >= 1) return `${n} ${name}${n === 1 ? "" : "s"} ago`;
  }
  return "just now";
}

export function formatBytes(b: number): string {
  if (b >= 1024 ** 3) return `${(b / 1024 ** 3).toFixed(1)} GB`;
  if (b >= 1024 ** 2) return `${(b / 1024 ** 2).toFixed(0)} MB`;
  return `${Math.max(1, Math.round(b / 1024))} KB`;
}

/* ---------- the Parameters filter (app/client/src/components/ParamsRangeSlider.tsx, utils.ts) ---------- */

export const HF_PAGE_SIZE = PAGE_SIZE;
export const PARAMS_STOPS = [0, 1, 3, 6, 9, 12, 24, 32, Infinity];
export const PARAMS_LABELS = ["<1B", "1B", "3B", "6B", "9B", "12B", "24B", "32B", ">32B"];
const PARAM_COUNT_PATTERN = /(?:^|[-_ .])[A-Za-z]?(\d+(?:\.\d+)?)[bB](?:[-_ .]|$)/;

/** "Qwen3-8B-GGUF" -> 8; a repo id only, since files aren't fetched until a row opens. */
export function paramsBFromText(text: string): number | null {
  const match = text.match(PARAM_COUNT_PATTERN);
  return match ? Number(match[1]) : null;
}

/** The whole range means no filter (unknown sizes included); a narrower one leaves unknown sizes out. */
export function paramsInRange(paramsB: number | null, loIndex: number, hiIndex: number): boolean {
  if (loIndex === 0 && hiIndex === PARAMS_STOPS.length - 1) return true;
  if (paramsB === null) return false;
  return paramsB >= PARAMS_STOPS[loIndex] && paramsB <= PARAMS_STOPS[hiIndex];
}
