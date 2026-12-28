// What a GGUF is, told by its header: a model, or one of the files that only
// work next to a model. Names don't settle it -- "…-imatrix.gguf" and
// "…-MTP-Q4_K_M.gguf" are often whole models, a draft can be called
// "drafter.gguf" -- so the name only picks the wording (DSpark drafts are
// written with DFlash's architecture).

import { rowTableKind } from "../../shared/gguf";

export type NotModelKind =
  "table" | "mtp" | "dflash" | "dspark" | "eagle3" | "draft" | "adapter" | "cvector" | "mmproj" | "imatrix" | "part";

export interface HeaderFacts {
  architecture: string | null;
  /** general.type */
  type: string | null;
  /** <arch>.block_count */
  blocks: number | null;
  /** <arch>.nextn_predict_layers: the MTP head's blocks, the last ones. */
  mtpBlocks: number | null;
  /** Of every part of the file. */
  tensors: { name: string; dims: number[] }[];
}

// More rows than any vocabulary has (the largest are a few hundred thousand
// tokens): only an n-gram hash table is this long. The published ones have
// 40 to 770 million rows. A row holds several numbers: some converters write
// a network's matrix as one long row ([39321600, 1] in SeedVR2).
const NGRAM_ROWS_MIN = 2 ** 21;
// What may lie beside a table: hash primes, offsets, a token map (129 280 entries).
const TABLE_HELPER_MAX = 2 ** 20;
const NETWORK_TENSOR = /^(?:blk\.|output|(?:model\.)?(?:language_model\.)?layers\.)/;

/** Whether a file holds lookup tables and no network: an engram or per-layer
 * embedding table kept apart from its model (llama.cpp's --ple). Some come with
 * the model's token_embd or a few small helper tensors; a model has blocks.
 * Judged by the tensors alone: some tables say general.type "model" and carry
 * its block_count, and the tensor's name differs by converter. */
export function onlyLookupTables(tensors: { name: string; dims: number[] }[]): boolean {
  const isTable = (t: { name: string; dims: number[] }) =>
    rowTableKind(t.name, undefined, undefined) != null ||
    (t.dims.filter((d) => d > 1).length > 1 && Math.max(...t.dims) > NGRAM_ROWS_MIN);
  const besideTable = (t: { name: string; dims: number[] }) =>
    t.name.startsWith("token_embd.") ||
    (!NETWORK_TENSOR.test(t.name) && t.dims.reduce((n, d) => n * d, 1) <= TABLE_HELPER_MAX);
  return tensors.some(isTable) && tensors.every((t) => isTable(t) || besideTable(t));
}

const MTP_TENSOR = /^mtp\.|\.nextn\.|(?:^|\.)eh_proj\./;
// What a head kept in its own file borrows from the model.
const HEAD_HELPER = /^(?:token_embd|output|output_norm|rope_freqs)\./;

// What else a part with no blocks may hold: other embeddings, the output's own tensors.
const EMBEDDING = /^(?:token_embd_norm|token_types|position_embd|per_layer_\w+|output_\w+)\./;

/** The part of a network the file holds when it is not the whole of it: null
 * for a whole model, and for anything this can't tell from one. */
function partKind(h: HeaderFacts): NotModelKind | null {
  const names = h.tensors.map((t) => t.name);
  const inFile = new Set(names.flatMap((n) => /^(?:(?:enc|dec)\.)?blk\.(\d+)\./.exec(n)?.[1] ?? []).map(Number));
  const own = h.blocks != null ? h.blocks - (h.mtpBlocks ?? 0) : null;
  // A lone head: the last blocks and none of the model's own, or nothing but mtp tensors.
  // A file may count its head among the blocks (iquest_q1): blocks with nextn
  // tensors, and no others, are a head all the same.
  const heads = new Set(names.flatMap((n) => /^blk\.(\d+)\.nextn\./.exec(n)?.[1] ?? []).map(Number));
  const onlyHeads = heads.size > 0 && !inFile.has(0) && [...inFile].every((i) => heads.has(i));
  const ownInFile = !onlyHeads && (own == null ? inFile.has(0) : [...inFile].some((i) => i < own));
  if (!ownInFile) {
    if (
      names.some((n) => n.startsWith("dspark.")) &&
      names.every((n) => n.startsWith("dspark.") || HEAD_HELPER.test(n))
    )
      return "dspark";
    const lastBlocks = inFile.size > 0 && (own != null || names.some((n) => MTP_TENSOR.test(n)));
    if (
      lastBlocks ||
      (names.some((n) => MTP_TENSOR.test(n)) && names.every((n) => MTP_TENSOR.test(n) || HEAD_HELPER.test(n)))
    )
      return "mtp";
  }
  // Missing blocks alone prove nothing: a looped model (Inkling 2, SenseNova
  // Loop) stores the blocks it repeats once. A part lacks an end of the network
  // too. Other engines (acestep, VAEs) name tensors their own way: no telling.
  if (own == null || own <= 0 || !(inFile.size > 0 || names.some((n) => n.startsWith("token_embd.")))) return null;
  // token_embd, but the blocks under another name ("layers.0.…").
  if (inFile.size === 0 && names.some((n) => /(?:^|\.)\d+\./.test(n))) return null;
  // Or one set of weights every layer uses, under the architecture's own name (bdh.encoder).
  if (inFile.size === 0 && !names.every((n) => HEAD_HELPER.test(n) || EMBEDDING.test(n))) return null;
  // One block shared by every layer (ALBERT, in Kokoro), or a static embedding
  // model: a table and nothing else.
  if (
    names.some((n) => n.startsWith("token_embd.")) &&
    (inFile.size === 0 ? own === 1 : inFile.size === 1 && inFile.has(0))
  )
    return null;
  let missing = false;
  for (let i = 0; i < own; i++) if (!inFile.has(i)) missing = true;
  const start = names.some((n) => n.startsWith("token_embd."));
  const end = names.some((n) => /(?:^|\.)output(?:_norm)?\./.test(n));
  return missing && (inFile.size === 0 || !(start && end)) ? "part" : null;
}

/** Null for a model (or anything this can't tell from one). */
export function notModelKind(h: HeaderFacts, path = ""): NotModelKind | null {
  const arch = (h.architecture ?? "").toLowerCase();
  const type = (h.type ?? "").toLowerCase();
  if (type === "imatrix" || arch === "imatrix") return "imatrix";
  if (
    /^(?:mmproj|projector|clip-vision)$/.test(type) ||
    arch === "clip" ||
    /(?:^|[-_])(?:mmproj|projector|proj)$|^clipproj$/.test(arch)
  )
    return "mmproj";
  if (type === "adapter" || /[-_]lora$/.test(arch)) return "adapter";
  if (arch === "controlvector") return "cvector";
  if (/dspark/.test(arch)) return "dspark";
  if (/dflash|dfly/.test(arch)) return /dspark/i.test(path) ? "dspark" : "dflash";
  if (/^eagle-?3/.test(arch)) return "eagle3";
  if (/^eagle-?\d/.test(arch)) return "draft";
  if (/[-_]assistant$/.test(arch) && /dflash/i.test(path)) return "dflash";
  if (type === "mtp" || /[-_]mtp(?:[-_]|$)/.test(arch) || /[-_]assistant$/.test(arch)) return "mtp";
  if (type === "drafter" || type === "draft" || /[-_]draft(?:er|[-_]head)?$/.test(arch)) return "draft";
  if (onlyLookupTables(h.tensors)) return "table";
  return partKind(h);
}
