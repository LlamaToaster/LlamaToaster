// Rerun only the calculator over stored results: no GPU, no llama calls.
// Reads the rows run.mts wrote, reparses each model from the header cache and
// replaces every `sim` field with what the current calculator says.
// Use it to check a calculator change against everything measured so far.
//
// env: APP  path to a LlamaToaster checkout (the one with your change)  required
//      HDR  header cache dir used by run.mts                           default ./headers
//      SIM  JSON merged into calculator input, same as for run.mts
//      HF_TOKEN optional; only used when a shard size is not known
// args: <in.jsonl> <out.jsonl>
//
// Then: python summary.py out.jsonl, and compare with the summary of in.jsonl.
import { readFileSync, writeFileSync, existsSync } from "node:fs";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const APP = process.env.APP;
const [IN, OUTF] = process.argv.slice(2);
if (!APP || !IN || !OUTF) { console.error("usage: APP=... npx tsx resim.mts <in.jsonl> <out.jsonl>"); process.exit(2); }
const imp = (p: string) => import(pathToFileURL(resolve(APP, p)).href);
const { parseGgufInfo, buildTensorLayerBreakdown, rowTablesReadLazily } = await imp("shared/gguf.ts");
const { simulateFit, simulateFitAt } = await imp("shared/fitSimulate.ts");

const KIT = new URL(".", import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, "$1");
const HDR = process.env.HDR ?? join(KIT, "headers");
const SIM = JSON.parse(process.env.SIM ?? "{}");
const MARGIN = 1024; // same as run.mts
const auth: Record<string, string> = process.env.HF_TOKEN ? { authorization: `Bearer ${process.env.HF_TOKEN}` } : {};
const models = new Map(readFileSync(join(KIT, "models.jsonl"), "utf8").split("\n").filter(Boolean).map((l) => { const m = JSON.parse(l); return [m.key, m]; }));

async function sizeOf(repo: string, f: string): Promise<number> {
  const r = await fetch(`https://huggingface.co/${repo}/resolve/main/${f}`, { method: "HEAD", redirect: "manual", headers: auth });
  const v = Number(r.headers.get("x-linked-size") ?? r.headers.get("content-length"));
  if (!(v > 0)) throw new Error(`size ${repo}/${f}: http ${r.status}`);
  return v;
}
async function parseCached(repo: string, f: string, size: number) {
  const p = join(HDR, repo.replace("/", "__"), `${f.split("/").pop()}.hdr`);
  if (!existsSync(p)) throw new Error(`no cached header ${p}`);
  const buf = readFileSync(p); let pos = 0;
  return parseGgufInfo({ size: async () => size, read: async (into: Uint8Array, n: number) => {
    if (pos >= buf.length) return 0; const k = Math.min(n, buf.length - pos); into.set(buf.subarray(pos, pos + k), 0); pos += k; return k; } }, 2 << 20)
    .then((info: any) => { if (/parse threw/.test(info?.debugReason ?? "")) throw new Error(`truncated cached header ${p}`); return info; });
}

const out: string[] = []; let redone = 0, kept = 0;
for (const line of readFileSync(IN, "utf8").split("\n").filter(Boolean)) {
  const row = JSON.parse(line);
  const m = models.get(row.key);
  if (row.error || !m || !row.points?.length) { out.push(line); kept++; continue; }
  try {
    const infos = [];
    for (const s of m.shards) {
      const size = row.shard_sizes?.[s.name] ?? (s.size > 0 ? s.size : await sizeOf(m.repo, s.name));
      infos.push(await parseCached(m.repo, s.name, size));
    }
    const info = infos[0];
    const breakdown = infos.length > 1 ? buildTensorLayerBreakdown(infos.flatMap((i) => i.tensor_sizes ?? []), info.n_layer, info.mtp_layers ?? 0, rowTablesReadLazily(info.architecture)) : info.tensor_layer_bytes;
    for (const pt of row.points) {
      const simIn = { breakdown, layout: info.kv_layout, nLayer: info.n_layer, ctx: pt.ctx, ...SIM };
      const fs = simulateFitAt(simIn, { output: true, blocks: info.n_layer, movedBlocks: 0 });
      pt.full.sim = fs ? { dev: fs.dev_used_mib, kv: fs.kv_mib, compute: fs.compute_mib, host: fs.host_used_mib } : null;
      const budget = pt.search.budget ?? null, free = pt.full.llama?.free ?? null; // rows from before the fixed budget have none
      const ss = budget != null ? simulateFit({ ...simIn, freeMib: budget, marginMib: 0 })
        : free != null ? simulateFit({ ...simIn, freeMib: free, marginMib: MARGIN }) : null;
      pt.search.sim = ss ? { verdict: ss.verdict, ngl: ss.layers_gpu, total: ss.layers_total, overflow: ss.overflow_layers, dev: ss.dev_used_mib, host: ss.host_used_mib } : null;
    }
    redone++;
  } catch (e) { row.resim_error = String((e as Error).message ?? e).slice(0, 300); kept++; }
  out.push(JSON.stringify(row));
}
writeFileSync(OUTF, out.join("\n") + "\n");
console.log(`resimulated ${redone}, unchanged ${kept}`);
