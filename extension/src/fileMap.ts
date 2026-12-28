// Which GGUF file each of Hugging Face's quant chips stands for.

import { auxKind, auxTags, HF_AUX_KINDS, type AuxTag } from "../../shared/hfAuxFiles";
import type { NotModelKind } from "./headerKind";

function stem(path: string): string {
  const base = path.split("/").pop() ?? path;
  return base.replace(/-\d{5}-of-\d{5}\.gguf$/i, "").replace(/\.gguf$/i, "");
}

// "imatrix.gguf", "m.imatrix.gguf", "m-imatrix.gguf". A quant in the name makes it a
// model made with one: "DeepSeek-V4-Flash-IQ2XXS-…-imatrix.gguf" is 87 GB of model.
const IMATRIX_NAME = /^imatrix|[-_.]imatrix(?:[-_.](?:data|file|legacy|gguf|dat))*\.gguf$/i;
const QUANT_IN_NAME = /(?:^|[-_.])(?:i?q\d|tq\d|bf16|f16|mxfp|nvfp)/i;

/** A projector or an importance matrix by name. The header has the last word (headerKind.ts). */
function notAQuant(path: string): boolean {
  const base = path.split("/").pop() ?? path;
  return /mmproj/i.test(base) || (IMATRIX_NAME.test(base) && !QUANT_IN_NAME.test(base));
}

/** Not a model by name: a projector, an importance matrix, an MTP head or a
 * DFlash/DSpark/EAGLE3 draft. For lists that only show models (web/app.ts). */
export function isAuxiliary(path: string): boolean {
  const kind = auxKind(path);
  // "…-MTP-Q4_K_M" mid-name is a model that keeps its head; a lone head is "mtp-…" or in "MTP/".
  return notAQuant(path) || (kind === "mtp" ? /(^|\/)mtp[-_.]/i.test(path) : kind != null);
}

const LATER_SHARD = /-0000[2-9]-of-|-000[1-9]\d-of-|-00[1-9]\d\d-of-/i;

type RepoFile = { path: string; size?: number | null };

/** Every shard of a split GGUF, else the file itself. */
export function shardNames(file: string): string[] {
  const m = /^(.*)-(\d{5})-of-(\d{5})\.gguf$/i.exec(file);
  if (!m) return [file];
  const total = Number(m[3]);
  if (!(total >= 1 && total <= 1000)) return [file];
  return Array.from({ length: total }, (_, i) => `${m[1]}-${String(i + 1).padStart(5, "0")}-of-${m[3]}.gguf`);
}

/** A badge for a chip that is not a model by itself: a draft's (shared/hfAuxFiles.ts) or TABLE_TAG. */
export type ChipTag = Pick<AuxTag, "label" | "tooltip">;
export const TABLE_TAG: ChipTag = {
  label: "N-GRAM",
  tooltip: "N-gram table: a shared part of this repo's models, not a model itself.",
};

const hfTag = (k: "mtp" | "dflash" | "dspark"): ChipTag => ({
  label: HF_AUX_KINDS[k].label,
  tooltip: HF_AUX_KINDS[k].tooltips.standalone,
});

/** The badge for each kind of file the header shows is not a model (headerKind.ts). */
export const NOT_MODEL_TAGS: Record<NotModelKind, ChipTag> = {
  table: TABLE_TAG,
  mtp: hfTag("mtp"),
  dflash: hfTag("dflash"),
  dspark: hfTag("dspark"),
  eagle3: {
    label: "EAGLE3",
    tooltip:
      "EAGLE3 draft model: an auxiliary model that speeds up inference through speculative decoding, not a standalone model.",
  },
  draft: {
    label: "DRAFT",
    tooltip:
      "Draft model: an auxiliary model that speeds up inference through speculative decoding, not a standalone model.",
  },
  adapter: { label: "LORA", tooltip: "LoRA adapter: changes to a model, loaded on top of it, not a standalone model." },
  cvector: {
    label: "CVEC",
    tooltip: "Control vector: steers a model's answers, loaded on top of it, not a standalone model.",
  },
  mmproj: {
    label: "MMPROJ",
    tooltip: "Multimodal projector: lets a model take images or audio, not a standalone model.",
  },
  imatrix: { label: "IMATRIX", tooltip: "Importance matrix: data used to make quants, not a model." },
  part: { label: "PART", tooltip: "A part of a model: some of its layers or tensors are in other files." },
};

const TABLE_NAME = /(?:^|[-_./])(?:n-?gram|engram|ple)(?:[-_./]|$)/i;

/** Lookup tables a repo stores once for all its quants, largest (closest to the
 * checkpoint) first. ISTA-DASLab's Qwen4 repo has "…-Q4_K_S-00001-of-00002.gguf"
 * with no part 2 beside it: part 2 is the n-gram table, the same for every
 * quant, kept in "ngram/" for the user to link under that name. Only a repo with
 * such a gap has any: elsewhere "ngram" in a name says nothing. */
export function tableFiles(files: RepoFile[]): string[] {
  const have = new Set(files.map((f) => f.path));
  const gap = files.some((f) => /-00001-of-\d{5}\.gguf$/i.test(f.path) && shardNames(f.path).some((s) => !have.has(s)));
  if (!gap) return [];
  return files
    .filter(
      (f) =>
        /\.gguf$/i.test(f.path) &&
        !/-\d{5}-of-\d{5}\.gguf$/i.test(f.path) &&
        !notAQuant(f.path) &&
        TABLE_NAME.test(f.path)
    )
    .toSorted((a, b) => (b.size ?? 0) - (a.size ?? 0))
    .map((f) => f.path);
}

/** Files that may be a separate n-gram table (llama.cpp's --ple), by name; the
 * header has the last word (hfHeader.ts). A split one is given by its part 1,
 * with the size of all its parts. Of 274 separate tables found in Hugging
 * Face's repos, all but one are named so. */
export function tableCandidates(files: RepoFile[]): { path: string; bytes: number }[] {
  return files
    .filter(
      (f) => /\.gguf$/i.test(f.path) && !LATER_SHARD.test(f.path) && !notAQuant(f.path) && TABLE_NAME.test(f.path)
    )
    .map((f) => ({ path: f.path, bytes: modelBytes(f.path, files) ?? 0 }))
    .filter((f) => f.bytes > 0);
}

/** The files a model is made of: its shards, without the one the repo lacks
 * when that is the shared lookup table (tableFiles), a separate file to get. */
export function modelParts(file: string, files: RepoFile[]): string[] {
  const names = shardNames(file);
  const have = new Set(files.map((f) => f.path));
  const missing = names.filter((n) => !have.has(n));
  return missing.length === 1 && tableFiles(files).length > 0 ? names.filter((n) => n !== missing[0]) : names;
}

export interface ChipFiles {
  /** Chip label to the model file it stands for. */
  models: Map<string, string>;
  /** Chip labels that stand for an MTP head or a DFlash/DSpark/EAGLE3 draft
   * Hugging Face shows without a badge, or for a lookup table kept apart
   * (tableFiles): they get our badge (worded like Hugging Face's) instead of a
   * mark and no fit check of their own. */
  drafts: Map<string, ChipTag>;
}

/** Splits a repo's GGUFs into models and drafts (shared/hfAuxFiles.ts) and
 * maps each chip label to one of them. A chip's label (BF16, Q8_0) must never
 * resolve to a projector, an importance matrix or a draft: they share the quant
 * names but are a few hundred MB. Chips Hugging Face badges itself never get
 * here (content.ts skips them). */
export function mapChipFiles(labels: string[], files: { path: string; size?: number | null }[]): ChipFiles {
  const ggufs = files.filter((f) => /\.gguf$/i.test(f.path) && !notAQuant(f.path) && !LATER_SHARD.test(f.path));
  const tags = auxTags(ggufs.map((f) => ({ path: f.path, sizeBytes: f.size ?? 0, level: "" })));
  const tables = tableFiles(files);
  const paths = ggufs.map((f) => f.path).filter((p) => !tables.includes(p));
  const models = matchLabels(
    labels,
    paths.filter((p) => !tags.has(p))
  );
  const drafts = new Map<string, ChipTag>();
  for (const [label, path] of matchLabels(
    labels,
    paths.filter((p) => tags.get(p)?.byHf === false)
  )) {
    if (!models.has(label)) drafts.set(label, tags.get(path)!);
  }
  for (const label of matchLabels(labels, tables).keys()) {
    if (!models.has(label) && !drafts.has(label)) drafts.set(label, TABLE_TAG);
  }
  return { models, drafts };
}

function matches(file: string, label: string): boolean {
  const s = stem(file).toLowerCase();
  const l = label.toLowerCase();
  const folder = file.includes("/") ? file.split("/").slice(-2, -1)[0].toLowerCase() : "";
  return s === l || s.endsWith(`-${l}`) || s.endsWith(`_${l}`) || s.endsWith(`.${l}`) || folder === l;
}

/** Real size of a model: all parts summed for a split one (shard 1 stands for it). */
function modelBytes(path: string, files: { path: string; size?: number | null }[]): number | null {
  const m = /^(.*)-00001-of-(\d{5})\.gguf$/i.exec(path);
  if (!m) return files.find((f) => f.path === path)?.size ?? null;
  const parts = files.filter((f) => f.path.startsWith(`${m[1]}-`) && f.path.endsWith(`-of-${m[2]}.gguf`));
  return parts.some((f) => f.size == null) ? null : parts.reduce((n, f) => n + (f.size ?? 0), 0);
}

/** Several files can end in the same label (…-UD-DW-IQ3_S, …-GSQ-RCO-IQ3_S) and
 * Hugging Face then shows several chips with that label, told apart only by
 * size. Pairs each chip with the file whose size matches the chip's size
 * (Hugging Face rounds to 3 digits, GB = 1e9). Chips without a size or a
 * close-enough file are null: the caller keeps the name-based pick. A chip
 * with Hugging Face's badge pairs only with a file that gets one. */
export function mapChipsBySize(
  chips: {
    label: string;
    gb: number | null;
    /** Hugging Face put its MTP, DFLASH or DSPARK badge on it. */ badged?: boolean;
  }[],
  files: { path: string; size?: number | null }[]
): (string | null)[] {
  const ggufs = files.filter((f) => /\.gguf$/i.test(f.path) && !notAQuant(f.path) && !LATER_SHARD.test(f.path));
  const tags = auxTags(ggufs.map((f) => ({ path: f.path, sizeBytes: f.size ?? 0, level: "" })));
  const tables = tableFiles(files);
  const paths = ggufs.map((f) => f.path).filter((p) => !tables.includes(p) && (!tags.has(p) || tags.get(p)!.byHf));
  const labels = [...new Set(chips.map((c) => c.label))];
  const byLen = [...labels].sort((a, b) => b.length - a.length);
  // A file belongs to the longest label it ends with, else (quant glued to a letter) the longest it ends with plain.
  const owner = (p: string) =>
    byLen.find((l) => matches(p, l)) ?? byLen.find((l) => stem(p).toLowerCase().endsWith(l.toLowerCase()));
  const result: (string | null)[] = chips.map(() => null);
  const used = new Set<string>();
  const pair = (idx: number[], cands: string[]) => {
    const pairs: { i: number; p: string; d: number }[] = [];
    for (const i of idx) {
      for (const p of cands) {
        if (tags.has(p) !== !!chips[i].badged) continue;
        const b = modelBytes(p, files);
        if (b == null) continue;
        const d = Math.abs(b / 1e9 - chips[i].gb!);
        if (d <= 0.06 + 0.01 * chips[i].gb!) pairs.push({ i, p, d });
      }
    }
    pairs.sort((a, b) => a.d - b.d);
    for (const { i, p } of pairs) {
      if (result[i] || used.has(p)) continue;
      result[i] = p;
      used.add(p);
    }
  };
  const open = (label: string) => chips.flatMap((c, i) => (c.label === label && c.gb != null && !result[i] ? [i] : []));
  for (const label of labels)
    pair(
      open(label),
      paths.filter((p) => owner(p) === label)
    );
  // Hugging Face takes the last quant anywhere in the name ("…-F16-chat-v2.gguf" is F16).
  for (const label of byLen)
    pair(
      open(label),
      paths.filter((p) => !used.has(p) && stem(p).toLowerCase().includes(label.toLowerCase()))
    );
  return result;
}

/** Each chip label to one GGUF: the file whose name (or folder) ends with that
 * label. A file goes to the longest label it matches, so "flint-UD-Q4_K_M"
 * is UD-Q4_K_M's and never Q4_K_M's. Shard 1 stands for a split model. */
function matchLabels(labels: string[], ggufs: string[]): Map<string, string> {
  const byLen = [...new Set(labels)].sort((a, b) => b.length - a.length);
  const out = new Map<string, string>();
  const sorted = ggufs.toSorted((a, b) => a.length - b.length);
  for (const f of sorted) {
    const label = byLen.find((l) => matches(f, l));
    if (label && !out.has(label)) out.set(label, f);
  }
  // Second pass, only for labels still without a file: names like "…-PTQ1_0" or
  // "…-PQ2_0" carry the quant glued to a prefix letter (no separator). Hugging
  // Face still shows the chip TQ1_0 / Q2_0 for them. Files already taken by
  // another label are left alone, so "IQ2_S" never becomes "Q2_S".
  const taken = new Set(out.values());
  for (const l of byLen) {
    if (out.has(l)) continue;
    const g = sorted.find((f) => !taken.has(f) && stem(f).toLowerCase().endsWith(l.toLowerCase()));
    if (g) {
      out.set(l, g);
      taken.add(g);
    }
  }
  return out;
}
