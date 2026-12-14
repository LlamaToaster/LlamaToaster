// LlamaToaster calculator vs llama-fit-params on one backend.
// For every model in models.jsonl: fetch the GGUF header(s) from Hugging Face
// (cached), write a sparse placeholder of the real file size, then at 25/50/100 %
// of the trained context run llama-fit-params twice:
//   1. -ngl 999      → memory of the full placement (weights / KV / compute)
//   2. --fit search   → which layers and experts llama puts on the GPU
// and the calculator (shared/fitSimulate.ts) for the same inputs.
// Headers download on their own, ahead of the llama calls; several models are
// checked at once (a call that gives nothing then is repeated alone). Downloading starts only after BIN ran and listed a GPU.
// Resumable: keys already in OUT are skipped.
//
// env: APP     path to a LlamaToaster checkout (main)            required
//      BIN     path to llama-fit-params(.exe)                     required
//      OUT     results jsonl                                      default results.jsonl
//      HDR     header cache dir                                   default ./headers
//      SPARSE  scratch dir for placeholders (needs sparse files)  default ./sparse
//      SIM     JSON merged into calculator input, e.g. {"maxTensorMib":2048}
//      DEV     extra llama args, e.g. "-dev CUDA0"
//      JOBS    models checked at the same time                    default 4
//      FETCH   models whose headers download at the same time     default 4
//      BUDGET_MIB  fixed fit budget in MiB instead of total - max(1 GiB, 10 %); for preflight.mts
//      HF_TOKEN optional
// args: [--jobs N] [--fetch N] [--limit N] [--arch a,b] [--key substring]
import { readFileSync, appendFileSync, existsSync, mkdirSync, rmSync, writeFileSync, renameSync } from "node:fs";
import { spawn, spawnSync } from "node:child_process";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const APP = process.env.APP, BIN = process.env.BIN;
if (!APP || !BIN) { console.error("set APP and BIN"); process.exit(2); }
const imp = (p: string) => import(pathToFileURL(resolve(APP, p)).href);
const { parseGgufInfo, buildTensorLayerBreakdown, rowTablesReadLazily } = await imp("shared/gguf.ts");
const { simulateFit, simulateFitAt } = await imp("shared/fitSimulate.ts");
const { buildFitArgs, parseFitOutput, keepFitLogLine, cpuExpertBlocks } = await imp("shared/fitParams.ts");
const { writeSparsePlaceholder } = await imp("worker/src/headerFit.ts");

const KIT = new URL(".", import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, "$1");
const OUT = process.env.OUT ?? join(KIT, "results.jsonl");
const HDR = process.env.HDR ?? join(KIT, "headers");
const SPARSE = process.env.SPARSE ?? join(KIT, "sparse");
const SIM = JSON.parse(process.env.SIM ?? "{}");
const DEV = (process.env.DEV ?? "").split(/\s+/).filter(Boolean);
const FREE_TOLERANCE_MIB = 32; // free-memory drift between the two calls that is let through
const MARGIN = 1024; // only if llama printed no device total
// Memory the fit search may use: the whole card minus 1 GiB or 10 %, whichever is more.
// Independent of what else runs on the GPU and of how the backend reports free memory.
const budgetOf = (totalMib: number) => totalMib - Math.max(1024, Math.ceil(totalMib * 0.1));
const arg = (n: string) => { const i = process.argv.indexOf(n); return i > 0 ? process.argv[i + 1] : undefined; };
const limit = Number(arg("--limit") ?? Infinity);
const archs = arg("--arch")?.split(",");
const keyPart = arg("--key");
const JOBS = Math.max(1, Number(arg("--jobs") ?? process.env.JOBS ?? 4) || 1);
const FETCH = Math.max(1, Number(arg("--fetch") ?? process.env.FETCH ?? 4) || 1);
const auth: Record<string, string> = process.env.HF_TOKEN ? { authorization: `Bearer ${process.env.HF_TOKEN}` } : {};

const models = readFileSync(join(KIT, "models.jsonl"), "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l))
  .filter((m) => (!archs || archs.includes(m.arch)) && (!keyPart || m.key.includes(keyPart) || m.repo.includes(keyPart)));
const done = new Set(existsSync(OUT) ? readFileSync(OUT, "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l).key) : []);

const url = (repo: string, f: string) => `https://huggingface.co/${repo}/resolve/main/${f}`;
// Retries rate limits and server errors; Hugging Face names the wait in Retry-After
// or in the `t=` part of RateLimit.
async function hf(u: string, init: RequestInit): Promise<Response> {
  for (let attempt = 0; ; attempt++) {
    const r = await fetch(u, init).catch((e) => { if (attempt >= 5) throw e; return null; });
    if (r && r.status !== 429 && r.status < 500) return r;
    if (r && attempt >= 5) return r;
    const said = Number(r?.headers.get("retry-after") ?? /t=(\d+)/.exec(r?.headers.get("ratelimit") ?? "")?.[1]);
    await r?.body?.cancel().catch(() => {});
    await new Promise((res) => setTimeout(res, 1000 * (said > 0 ? Math.min(said, 300) : 2 ** attempt * 2)));
  }
}
async function sizeOf(repo: string, f: string): Promise<number> {
  const r = await hf(url(repo, f), { method: "HEAD", redirect: "manual", headers: auth });
  const v = Number(r.headers.get("x-linked-size") ?? r.headers.get("content-length"));
  if (!(v > 0)) throw new Error(`size ${repo}/${f}: http ${r.status}`);
  return v;
}
async function parseBuf(buf: Buffer, size: number) {
  let pos = 0;
  return parseGgufInfo({ size: async () => size, read: async (into: Uint8Array, n: number) => {
    if (pos >= buf.length) return 0; const k = Math.min(n, buf.length - pos); into.set(buf.subarray(pos, pos + k), 0); pos += k; return k; } }, 2 << 20);
}
// Header bytes: cached file, else ranged GETs starting at 8 MiB and doubling until it parses.
// parseGgufInfo does not throw on a short buffer: it returns empty info with
// debugReason "parse threw: ... unexpected end of file". Treat that as too short
// (large vocabularies push the metadata past 16 MiB), for the cache too.
let tmpNo = 0;
const truncated = (info: any) => /parse threw/.test(info?.debugReason ?? "");
async function header(repo: string, f: string, size: number): Promise<{ buf: Buffer; info: any }> {
  const dir = join(HDR, repo.replace("/", "__")); const p = join(dir, `${f.split("/").pop()}.hdr`);
  let want = 8 << 20;
  if (existsSync(p)) {
    const buf = readFileSync(p); const info = await parseBuf(buf, size);
    if (!truncated(info) || buf.length >= size) return { buf, info };
    want = buf.length * 2;
  }
  let last: unknown;
  while (want <= 512 << 20) {
    const r = await hf(url(repo, f), { headers: { ...auth, range: `bytes=0-${Math.min(want, size) - 1}` } });
    if (r.status !== 206 && r.status !== 200) throw new Error(`header ${repo}/${f}: http ${r.status}`);
    const buf = Buffer.from(await r.arrayBuffer());
    try {
      const info = await parseBuf(buf, size);
      if (truncated(info) && want < size) { last = info.debugReason; want *= 2; continue; }
      mkdirSync(dir, { recursive: true }); const tmp = `${p}.${++tmpNo}.part`; writeFileSync(tmp, buf); renameSync(tmp, p); return { buf, info };
    } catch (e) { last = e; if (want >= size) break; want *= 2; }
  }
  throw new Error(`header ${repo}/${f}: ${String((last as Error)?.message ?? last)}`);
}
function callFit(args: string[]): Promise<{ stdout: string; log: string; code: number | null; ms: number }> {
  return new Promise((res) => {
    const t0 = Date.now(); const p = spawn(BIN!, args, { stdio: ["ignore", "pipe", "pipe"], windowsHide: true });
    let stdout = "", pend = ""; const kept: string[] = [];
    p.stdout.on("data", (d) => { if (stdout.length < 64000) stdout += d; });
    p.stderr.on("data", (d) => { pend += d; let i; while ((i = pend.indexOf("\n")) !== -1) { const l = pend.slice(0, i).replace(/\r$/, ""); if (keepFitLogLine(l)) kept.push(l); pend = pend.slice(i + 1); } });
    const t = setTimeout(() => p.kill(), 180_000);
    p.on("close", (code) => { clearTimeout(t); res({ stdout, log: kept.join("\n"), code, ms: Date.now() - t0 }); });
  });
}

// llama and a GPU first: nothing is downloaded for a machine that cannot run the check.
const probe = spawnSync(BIN, ["--list-devices"], { encoding: "utf8" });
if (probe.error || !/MiB, \d+ MiB free/.test(`${probe.stdout}\n${probe.stderr}`)) {
  console.error(`BIN does not run or lists no GPU: ${probe.error?.message ?? `${probe.stdout}\n${probe.stderr}`.trim().slice(-300)}`);
  process.exit(2);
}

type Got = { m: any; sizes?: number[]; error?: string };
const todo = models.filter((m) => !done.has(m.key)).slice(0, limit);
// Downloaded and waiting for a checker. Only sizes are held here; the header
// bytes stay in the HDR cache, so the downloader can run as far ahead as it likes.
const ready: Got[] = [];
const waiting: (() => void)[] = [];
let next = 0, fetching = FETCH, fetched = 0;
const wake = () => waiting.splice(0).forEach((f) => f());

async function fetcher() {
  while (next < todo.length) {
    const m = todo[next++];
    try {
      const sizes = [];
      for (const s of m.shards) { const size = s.size > 0 ? s.size : await sizeOf(m.repo, s.name); await header(m.repo, s.name, size); sizes.push(size); }
      ready.push({ m, sizes });
    } catch (e) { ready.push({ m, error: String((e as Error).message ?? e).slice(0, 300) }); }
    fetched++;
    wake();
  }
  if (--fetching === 0) wake();
}

let n = 0;
async function check(got: Got, dir: string) {
  const m = got.m;
  const row: any = { key: m.key, repo: m.repo, file: m.file, arch: m.arch, points: [] };
  rmSync(dir, { recursive: true, force: true }); mkdirSync(dir, { recursive: true });
  try {
    if (got.error) throw new Error(got.error);
    const parts = [];
    for (const [i, s] of m.shards.entries()) parts.push({ name: s.name, size: got.sizes![i], ...(await header(m.repo, s.name, got.sizes![i])) });
    const info = parts[0].info;
    const breakdown = parts.length > 1 ? buildTensorLayerBreakdown(parts.flatMap((p) => p.info.tensor_sizes ?? []), info.n_layer, info.mtp_layers ?? 0, rowTablesReadLazily(info.architecture)) : info.tensor_layer_bytes;
    if (!info.n_layer || !info.kv_layout || !info.trained_ctx || !breakdown) throw new Error("header lacks layers / kv layout / trained ctx");
    row.shard_sizes = Object.fromEntries(parts.map((p) => [p.name, p.size]));
    row.n_layer = info.n_layer; row.trained_ctx = info.trained_ctx; row.file_gib = +(parts.reduce((a, p) => a + p.size, 0) / 2 ** 30).toFixed(2);
    for (const p of parts) await writeSparsePlaceholder(join(dir, p.name.split("/").pop()!), p.buf, p.size);
    const path = join(dir, parts[0].name.split("/").pop()!);
    for (const pct of [25, 50, 100]) {
      const ctx = Math.max(512, Math.floor((info.trained_ctx * pct) / 100 / 256) * 256);
      const simIn = { breakdown, layout: info.kv_layout, nLayer: info.n_layer, ctx, ...SIM };
      const pt: any = { pct, ctx };
      const fa = [...buildFitArgs({ modelPath: path, ctx, fa: "on", kvProbe: true, deviceArgs: DEV })]; fa[fa.indexOf("99")] = "999";
      const f = await callFit(fa); const fp = parseFitOutput(f.stdout, f.log); const fb = fp.breakdowns[0];
      const fs = simulateFitAt(simIn, { output: true, blocks: info.n_layer, movedBlocks: 0 });
      pt.full = {
        llama: fb ? { free: fb.devices[0]?.freeMib, dev: fb.devices[0]?.selfMib, model: fb.devices[0]?.modelMib, ctx: fb.devices[0]?.contextMib, compute: fb.devices[0]?.computeMib, hostModel: fb.host?.modelMib, hostCtx: fb.host?.contextMib, hostCompute: fb.host?.computeMib } : null,
        sim: fs ? { dev: fs.dev_used_mib, kv: fs.kv_mib, compute: fs.compute_mib, host: fs.host_used_mib } : null,
        code: f.code, ms: f.ms, err: fb ? undefined : (fp.error ?? f.log.split("\n").filter((l) => /error|failed/i.test(l)).slice(-2).join(" | ")).slice(0, 300),
      };
      // Fixed budget instead of the free memory the driver reports: llama plans against
      // free - margin, so margin = free - budget (negative when the card is busy) makes it
      // plan against the budget. The calculator gets the same budget with no margin.
      const total = fb?.devices[0]?.totalMib ?? null, free0 = fb?.devices[0]?.freeMib ?? null;
      const budget = process.env.BUDGET_MIB ? Number(process.env.BUDGET_MIB) : total != null ? budgetOf(total) : null;
      const margin = budget != null && free0 != null ? free0 - budget : MARGIN;
      let used = margin, s = await callFit(buildFitArgs({ modelPath: path, ctx, fa: "on", marginMib: used, deviceArgs: DEV }));
      let sp = parseFitOutput(s.stdout, s.log);
      // margin was computed from the first call's free reading. If the search saw a
      // different one (another job or program), its budget was off: search again.
      for (let again = 0; again < 3 && budget != null; again++) {
        const seen = sp.chosen?.devices[0]?.freeMib;
        if (seen == null || Math.abs(seen - budget - used) <= FREE_TOLERANCE_MIB) break;
        used = seen - budget;
        s = await callFit(buildFitArgs({ modelPath: path, ctx, fa: "on", marginMib: used, deviceArgs: DEV }));
        sp = parseFitOutput(s.stdout, s.log);
      }
      const ss = budget != null ? simulateFit({ ...simIn, freeMib: budget, marginMib: 0 }) : null;
      pt.search = {
        budget, margin: used, free_search: sp.chosen?.devices[0]?.freeMib ?? null,
        llama: { ngl: sp.ngl, ctx: sp.ctx, cpu_expert_blocks: cpuExpertBlocks(sp.ot), ot_len: sp.ot?.length ?? 0, dev: sp.chosen?.devices[0]?.selfMib ?? sp.finalDevices[0]?.usedMib ?? null, err: sp.error ?? undefined },
        sim: ss ? { verdict: ss.verdict, ngl: ss.layers_gpu, total: ss.layers_total, overflow: ss.overflow_layers, dev: ss.dev_used_mib, host: ss.host_used_mib } : null,
        code: s.code, ms: s.ms,
      };
      row.points.push(pt);
      if (!fb && pct === 25) break;
    }
  } catch (e) { row.error = String((e as Error).message ?? e).slice(0, 300); }
  return row;
}

function write(row: any) {
  appendFileSync(OUT, JSON.stringify(row) + "\n");
  console.log(`${++n}/${todo.length} (headers ${fetched}) ${row.key} ${row.error ?? row.points.map((p: any) => `${p.pct}%:${p.full.llama?.dev ?? "x"}/${p.full.sim?.dev ?? "x"} ngl ${p.search.llama.ngl}/${p.search.sim?.ngl}`).join(" ")}`);
}

// A llama call that gave nothing while others ran beside it may only have run out
// of memory, so that model is checked again alone before its row is written.
const silent = (row: any) => !row.error && row.points.some((p: any) => !p.full.llama || p.search.llama.ngl == null);
const alone: Got[] = [];

async function checker(job: number) {
  const dir = join(SPARSE, `job${job}`);
  for (;;) {
    const got = ready.shift();
    if (got) {
      const row = await check(got, dir);
      if (JOBS > 1 && silent(row)) alone.push(got); else write(row);
      continue;
    }
    if (fetching === 0) break;
    await new Promise<void>((res) => waiting.push(res));
  }
  rmSync(dir, { recursive: true, force: true });
}

console.log(`${todo.length} models to check, ${JOBS} at a time; headers download ${FETCH} at a time`);
await Promise.all([...Array.from({ length: FETCH }, fetcher), ...Array.from({ length: JOBS }, (_, i) => checker(i))]);
if (alone.length) console.log(`${alone.length} models had a call without an answer: checking them again one at a time`);
for (const got of alone) write(await check(got, join(SPARSE, "alone")));
rmSync(SPARSE, { recursive: true, force: true });
console.log("done");
