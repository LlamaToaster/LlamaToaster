import { open } from "node:fs/promises";
import { basename, dirname, join } from "node:path";
import { buildTensorLayerBreakdown, parseGgufInfo, rowTablesReadLazily, type GgufInfo } from "../../../shared/gguf.js";

// The GGUF header parser itself lives in shared/gguf.ts (the server also
// reads headers, from Hugging Face).
// This is just the local-file byte source for it.
export { quantLabelFromFileType, type GgufInfo } from "../../../shared/gguf.js";

// Reads a GGUF file's metadata header to find the model's transformer layer
// count and (if present) its MTP/nextn layer count. Returns nulls on any
// parse failure or unrecognized file rather than throwing -- callers treat a
// missing value as "unknown", same fail-soft posture as the rest of
// hardware/model detection in this worker.
export async function readGgufInfo(filePath: string): Promise<GgufInfo> {
  const info = await readOneGgufInfo(filePath);
  return withOtherShards(filePath, info);
}

// Shard 1 of a split GGUF ("name-00001-of-00003.gguf") lists only its own
// tensors; the rest of the model's weights sit in the other shards' headers.
// Their tensors are added to shard 1's breakdown so the fit simulation sees
// the whole model (Qwen4-35B-A3B: the 11 GB engram is shard 2, alone). Any
// shard that cannot be read leaves shard 1's own breakdown as it was.
async function withOtherShards(filePath: string, info: GgufInfo): Promise<GgufInfo> {
  const m = /^(.*)-00001-of-(\d{5})\.gguf$/i.exec(basename(filePath));
  const total = m ? Number(m[2]) : 1;
  if (!m || !(total > 1 && total <= 1000) || info.n_layer == null || !info.tensor_sizes) return info;
  const tensors = [...info.tensor_sizes];
  for (let i = 2; i <= total; i++) {
    const shard = join(dirname(filePath), `${m[1]}-${String(i).padStart(5, "0")}-of-${m[2]}.gguf`);
    const part = await readOneGgufInfo(shard);
    if (!part.tensor_sizes) return info;
    tensors.push(...part.tensor_sizes);
  }
  try {
    return {
      ...info,
      tensor_layer_bytes: buildTensorLayerBreakdown(
        tensors,
        info.n_layer,
        info.mtp_layers ?? 0,
        rowTablesReadLazily(info.architecture),
        info.engram_heads ?? null
      ),
      tensor_sizes: tensors,
    };
  } catch {
    return info;
  }
}

async function readOneGgufInfo(filePath: string): Promise<GgufInfo> {
  let fh;
  try {
    fh = await open(filePath, "r");
  } catch (err) {
    return parseGgufInfo({
      read: () => Promise.reject(err),
      size: () => Promise.reject(err),
    });
  }
  const handle = fh;
  try {
    return await parseGgufInfo({
      read: async (into, length) => (await handle.read(into, 0, length, null)).bytesRead,
      size: async () => (await handle.stat()).size,
    });
  } finally {
    await handle.close().catch(() => {});
  }
}
