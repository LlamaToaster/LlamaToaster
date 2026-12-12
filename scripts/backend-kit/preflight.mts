// Preflight: can llama's fit search on this machine plan against a budget larger
// than the free memory the backend reports? run.mts relies on it (see AGENTS.md).
//
// Picks a dense model 1.5-2.5x the card's memory, runs run.mts on it twice:
//   A. the normal budget (total - max(1 GiB, 10 %));
//   B. BUDGET_MIB = reported free + half the card, so llama's --fit-target is negative.
// PASS when in B the target is negative, llama plans more device memory than the
// reported free, and puts more layers on the GPU than in A.
//
// env: the same as run.mts (APP, BIN, HDR, SPARSE, DEV, HF_TOKEN); OUT is a directory
//      for the two result files (default ./preflight).
// exit code 0 = PASS, 1 = FAIL, 2 = could not run.
import { spawnSync } from "node:child_process";
import { readFileSync, mkdirSync, rmSync, existsSync } from "node:fs";
import { join } from "node:path";

const APP = process.env.APP, BIN = process.env.BIN;
if (!APP || !BIN) { console.error("set APP and BIN"); process.exit(2); }
const KIT = new URL(".", import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, "$1");
const OUTD = process.env.OUT ?? join(KIT, "preflight");
const DEV = (process.env.DEV ?? "").split(/\s+/).filter(Boolean);

// 1. Device: total and reported free, from llama itself.
const ld = spawnSync(BIN, ["--list-devices"], { encoding: "utf8" });
const devs = [...`${ld.stdout}\n${ld.stderr}`.matchAll(/^\s+(\S+): (.+?) \((\d+) MiB, (\d+) MiB free\)/gm)]
  .map((m) => ({ id: m[1], name: m[2], total: +m[3], free: +m[4] }));
const want = DEV[DEV.indexOf("-dev") + 1];
const dev = DEV.includes("-dev") ? devs.find((d) => d.id === want) : devs[0];
if (!dev) { console.error("no GPU device in --list-devices:\n" + ld.stdout + ld.stderr); process.exit(2); }
console.log(`device ${dev.id}: ${dev.name}, ${dev.total} MiB total, ${dev.free} MiB reported free`);

// 2. A dense single-file model that does not fit: 1.5-2.5x the card.
const MiB = 2 ** 20;
const model = readFileSync(join(KIT, "models.jsonl"), "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l))
  .filter((m) => ["qwen3", "llama"].includes(m.arch) && m.shards.length === 1 && m.shards[0].size > 0)
  .map((m) => ({ ...m, mib: m.shards[0].size / MiB }))
  .filter((m) => m.mib >= 1.5 * dev.total && m.mib <= 2.5 * dev.total)
  .sort((a, b) => a.mib - b.mib)[0];
if (!model) { console.error("no suitable model in models.jsonl"); process.exit(2); }
console.log(`model ${model.key} (${Math.round(model.mib)} MiB)`);

// 3. Two runs.
mkdirSync(OUTD, { recursive: true });
function run(tag: string, budget?: number) {
  const out = join(OUTD, `${tag}.jsonl`); rmSync(out, { force: true });
  const env = { ...process.env, OUT: out, ...(budget != null ? { BUDGET_MIB: String(budget) } : {}) };
  const r = spawnSync(process.execPath, [...process.execArgv, join(KIT, "run.mts"), "--key", model.key, "--limit", "1"], { env, encoding: "utf8", stdio: ["ignore", "pipe", "pipe"] });
  if (!existsSync(out)) { console.error(`run.mts ${tag} wrote nothing:\n${r.stdout}\n${r.stderr}`); process.exit(2); }
  const row = JSON.parse(readFileSync(out, "utf8").split("\n")[0]);
  if (row.error || !row.points?.length) { console.error(`run.mts ${tag}: ${row.error ?? "no points"}`); process.exit(2); }
  return row.points as any[];
}
const A = run("normal");
const B = run("over-free", dev.free + Math.round(dev.total / 2));

// 4. Verdict.
const ngl = (p: any) => (p.search.llama.ngl === -1 ? Infinity : p.search.llama.ngl ?? null);
const show = (v: any) => (v === -1 ? "all" : v ?? "—");
console.log("\n run        ctx%  free   budget  target  llama ngl  llama MiB  calc ngl  calc MiB");
for (const [tag, pts] of [["normal", A], ["over-free", B]] as const)
  for (const p of pts) {
    const s = p.search;
    console.log(` ${tag.padEnd(10)} ${String(p.pct).padStart(4)}  ${String(p.full.llama?.free ?? "—").padStart(5)}  ${String(s.budget).padStart(6)}  ${String(s.margin).padStart(6)}  ${String(show(s.llama.ngl)).padStart(9)}  ${String(s.llama.dev ?? "—").padStart(9)}  ${String(s.sim?.ngl ?? "—").padStart(8)}  ${String(s.sim?.dev ?? "—").padStart(8)}`);
  }
const checks = B.map((b, i) => {
  const a = A[i], s = b.search, free = b.full.llama?.free;
  return { pct: b.pct, negative: s.margin < 0, overFree: s.llama.dev != null && free != null && s.llama.dev > free, more: ngl(b) != null && ngl(a) != null && ngl(b) > ngl(a) };
});
const pass = checks.some((c) => c.negative && c.overFree && c.more) && checks.every((c) => c.negative);
console.log("\n" + checks.map((c) => `${c.pct}%: target<0 ${c.negative ? "yes" : "NO"}, planned over reported free ${c.overFree ? "yes" : "no"}, more GPU layers ${c.more ? "yes" : "no"}`).join("\n"));
console.log(pass
  ? "\nPASS: llama plans against a budget above the reported free memory; run.mts results on this machine are valid."
  : "\nFAIL: llama does not plan beyond the reported free memory with a negative --fit-target. Do not start the full run; report this output.");
process.exit(pass ? 0 : 1);
