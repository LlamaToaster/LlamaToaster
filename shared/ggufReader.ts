// Reads a GGUF file's header bytes one value at a time, with limits against corrupt or hostile files.

// Where the parser's bytes come from -- a local file on a worker
// (worker/src/gguf.ts), or HTTP Range reads of a Hugging Face file on the
// server. Read strictly
// sequentially from byte 0; size() is the whole file's length (needed for
// the last tensor's byte size). Deliberately Node-free (Uint8Array/DataView/
// TextDecoder only) since shared/ is also compiled for the browser.
export interface GgufByteSource {
  // Fills `into` with up to `length` next bytes; returns how many (0 = EOF).
  read(into: Uint8Array, length: number): Promise<number>;
  size(): Promise<number>;
}

// Minimal sequential reader over a GGUF file's metadata section -- just
// enough to resolve <architecture>.block_count (the model's transformer
// layer count) without loading tensor data or the tokenizer vocab arrays
// (often multi-MB) that typically follow it in the file.
// Format: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md

export const GGUF_MAGIC = 0x46554747; // ASCII "GGUF" read as a little-endian uint32
export const READ_CHUNK_BYTES = 64 * 1024;
// Safety cap against corrupt/pathological files -- real llama.cpp-produced
// files resolve architecture + block_count within the first few KB, long
// before this matters.
const MAX_READ_BYTES = 64 * 1024 * 1024;
const MAX_STRING_BYTES = 8 * 1024 * 1024;
const MAX_ARRAY_LEN = 50_000_000;
export const MAX_KV_COUNT = 1_000_000;
// Bounds for the tensor_info walk's own counters -- generous enough for any
// real model (the largest current checkpoints stay in the tens of thousands
// of tensors, each with at most 4-5 dims) but enough to reject a corrupt
// length field that would otherwise drive a wild, potentially multi-GB read.
export const MAX_TENSOR_COUNT = 50_000_000;
export const MAX_TENSOR_DIMS = 8;
// Upper bound on a model's transformer block count. Everything sized per layer
// (tensor_layer_bytes, the KV walk, the client's placement loops) allocates or
// loops this many times, and the value comes straight from the file -- a
// 240-byte header claiming 300M layers took the process down with an
// uncatchable heap OOM (audit 2026-10-18 A1). Real models are in the low
// hundreds; 4096 matches the caps on kv_layout.kinds, probe ngl and fit
// layers_total.
export const MAX_GGUF_LAYERS = 4096;
// Per-layer arrays (head_count_kv, key_length, ...) longer than this can't be
// one value per layer; they're skipped instead of materialised.
const MAX_PER_LAYER_ARRAY = MAX_GGUF_LAYERS;

/** A plausible transformer block count: an integer in [1, MAX_GGUF_LAYERS]. */
export function isPlausibleLayerCount(n: unknown): n is number {
  return typeof n === "number" && Number.isInteger(n) && n >= 1 && n <= MAX_GGUF_LAYERS;
}

export const GGUF_TYPE = {
  UINT8: 0,
  INT8: 1,
  UINT16: 2,
  INT16: 3,
  UINT32: 4,
  INT32: 5,
  FLOAT32: 6,
  BOOL: 7,
  STRING: 8,
  ARRAY: 9,
  UINT64: 10,
  INT64: 11,
  FLOAT64: 12,
} as const;

const FIXED_WIDTH: Record<number, number> = {
  [GGUF_TYPE.UINT8]: 1,
  [GGUF_TYPE.INT8]: 1,
  [GGUF_TYPE.BOOL]: 1,
  [GGUF_TYPE.UINT16]: 2,
  [GGUF_TYPE.INT16]: 2,
  [GGUF_TYPE.UINT32]: 4,
  [GGUF_TYPE.INT32]: 4,
  [GGUF_TYPE.FLOAT32]: 4,
  [GGUF_TYPE.UINT64]: 8,
  [GGUF_TYPE.INT64]: 8,
  [GGUF_TYPE.FLOAT64]: 8,
};

export class GgufReader {
  private buf = new Uint8Array(0);
  private bufPos = 0;
  private totalRead = 0;
  private readonly utf8 = new TextDecoder("utf-8");
  // Logical stream position (bytes actually consumed via bytes(), independent
  // of how far ensure()'s read-ahead has buffered past that point) -- used to
  // locate the tensor data section's start once the tensor_info walk
  // finishes, since GGUF stores each tensor's offset relative to that point
  // rather than to the start of the file.
  pos = 0;

  constructor(
    private source: GgufByteSource,
    private chunkBytes = READ_CHUNK_BYTES
  ) {}

  private async ensure(n: number): Promise<void> {
    const need = n - (this.buf.length - this.bufPos);
    if (need <= 0) return;
    if (this.totalRead > MAX_READ_BYTES) throw new Error("gguf: exceeded read budget");
    const toRead = Math.max(this.chunkBytes, need);
    const chunk = new Uint8Array(toRead);
    const bytesRead = await this.source.read(chunk, toRead);
    if (bytesRead === 0) throw new Error("gguf: unexpected end of file");
    this.totalRead += bytesRead;
    const rest = this.buf.subarray(this.bufPos);
    const merged = new Uint8Array(rest.length + bytesRead);
    merged.set(rest, 0);
    merged.set(chunk.subarray(0, bytesRead), rest.length);
    this.buf = merged;
    this.bufPos = 0;
    if (this.buf.length < n) await this.ensure(n);
  }

  private async bytes(n: number): Promise<Uint8Array> {
    await this.ensure(n);
    const out = this.buf.subarray(this.bufPos, this.bufPos + n);
    this.bufPos += n;
    this.pos += n;
    return out;
  }

  private async view(n: number): Promise<DataView> {
    const b = await this.bytes(n);
    return new DataView(b.buffer, b.byteOffset, n);
  }

  async u8(): Promise<number> {
    return (await this.view(1)).getUint8(0);
  }
  async u16(): Promise<number> {
    return (await this.view(2)).getUint16(0, true);
  }
  async u32(): Promise<number> {
    return (await this.view(4)).getUint32(0, true);
  }
  async u64(): Promise<number> {
    return Number((await this.view(8)).getBigUint64(0, true));
  }
  async i8(): Promise<number> {
    return (await this.view(1)).getInt8(0);
  }
  async i16(): Promise<number> {
    return (await this.view(2)).getInt16(0, true);
  }
  async i32(): Promise<number> {
    return (await this.view(4)).getInt32(0, true);
  }
  async i64(): Promise<number> {
    return Number((await this.view(8)).getBigInt64(0, true));
  }
  async f32(): Promise<number> {
    return (await this.view(4)).getFloat32(0, true);
  }
  async f64(): Promise<number> {
    return (await this.view(8)).getFloat64(0, true);
  }

  async string(): Promise<string> {
    const len = await this.u64();
    if (len < 0 || len > MAX_STRING_BYTES) throw new Error(`gguf: implausible string length ${len}`);
    return this.utf8.decode(await this.bytes(len));
  }

  async numeric(type: number): Promise<number> {
    switch (type) {
      case GGUF_TYPE.UINT8:
        return this.u8();
      case GGUF_TYPE.INT8:
        return this.i8();
      case GGUF_TYPE.UINT16:
        return this.u16();
      case GGUF_TYPE.INT16:
        return this.i16();
      case GGUF_TYPE.UINT32:
        return this.u32();
      case GGUF_TYPE.INT32:
        return this.i32();
      case GGUF_TYPE.FLOAT32:
        return this.f32();
      case GGUF_TYPE.UINT64:
        return this.u64();
      case GGUF_TYPE.INT64:
        return this.i64();
      case GGUF_TYPE.FLOAT64:
        return this.f64();
      default:
        throw new Error(`gguf: value type ${type} is not numeric`);
    }
  }

  // Reads a scalar numeric value normally, or -- when the value is
  // ARRAY-typed -- consumes the whole array and returns its LAST element.
  // Real per-layer hyperparameter arrays (confirmed live on a real Gemma-4
  // GGUF: gemma4.attention.head_count_kv varies 8-per-local-layer/
  // 1-per-global-layer, not the uniform value every other architecture
  // writes as a scalar) can't be discarded the way sliding_window_pattern's
  // per-layer array deliberately is -- unlike that boolean is-local FLAG
  // array, these are the actual per-layer count/dim values
  // shared/vramEstimate.ts's single-scalar-per-model KV formula needs one
  // honest representative of. The array's last element is exactly that
  // representative: llama.cpp's own hybrid-attention layouts (see
  // shared/vramEstimate.ts's swaGlobalLayersInSuffix doc comment) always
  // anchor the global/full-attention layer at the model's LAST transformer
  // block, so index [len-1] is that layer's real, undiscarded value -- not a
  // guess. For a homogeneous (non-SWA) array every element is identical
  // anyway, so this reduces to the same answer a scalar would have given.
  async numericScalarOrArrayLast(type: number): Promise<number | undefined> {
    const all = await this.numericScalarOrArray(type);
    return all.length > 0 ? all[all.length - 1] : undefined;
  }

  // Same read, keeping every element: [v] for a scalar, the whole array
  // otherwise (BOOL elements as 0/1). Feeds KvLayout's per-layer walk.
  async numericScalarOrArray(type: number): Promise<number[]> {
    if (type !== GGUF_TYPE.ARRAY) return [await this.numeric(type)];
    const elemType = await this.u32();
    const len = await this.u64();
    if (len < 0 || len > MAX_ARRAY_LEN) throw new Error(`gguf: implausible array length ${len}`);
    if (len > MAX_PER_LAYER_ARRAY) {
      for (let i = 0; i < len; i++) await this.skip(elemType);
      return [];
    }
    const out: number[] = [];
    for (let i = 0; i < len; i++) {
      if (elemType === GGUF_TYPE.STRING) {
        await this.string(); // not a real case for any numeric hparam key; just don't crash
        continue;
      }
      // numeric() has no BOOL case (nothing scalar needs it) -- read it
      // directly rather than growing that method's contract for this one
      // array-only caller.
      out.push(elemType === GGUF_TYPE.BOOL ? await this.u8() : await this.numeric(elemType));
    }
    return out;
  }

  // Length of an ARRAY value, consuming it (tokenizer.ggml.tokens -> n_vocab).
  async arrayLength(type: number): Promise<number | undefined> {
    if (type !== GGUF_TYPE.ARRAY) {
      await this.skip(type);
      return undefined;
    }
    const elemType = await this.u32();
    const len = await this.u64();
    if (len < 0 || len > MAX_ARRAY_LEN) throw new Error(`gguf: implausible array length ${len}`);
    for (let i = 0; i < len; i++) await this.skip(elemType);
    return len;
  }

  async skip(type: number): Promise<void> {
    const width = FIXED_WIDTH[type];
    if (width !== undefined) {
      await this.bytes(width);
      return;
    }
    if (type === GGUF_TYPE.STRING) {
      await this.string();
      return;
    }
    if (type === GGUF_TYPE.ARRAY) {
      const elemType = await this.u32();
      const len = await this.u64();
      if (len < 0 || len > MAX_ARRAY_LEN) throw new Error(`gguf: implausible array length ${len}`);
      for (let i = 0; i < len; i++) await this.skip(elemType);
      return;
    }
    throw new Error(`gguf: unknown value type ${type}`);
  }
}
