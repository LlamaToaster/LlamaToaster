// Records the replay fixtures (src/replay/fixtures.json) from real Hugging Face
// headers, and checks that the header reader still gives the same facts.
//
// Run through scripts/record-replay.mjs, which bundles this file with esbuild:
//
//   npm run record-replay          re-record every model (pins each repo's current commit)
//   npm run record-replay -- --check   re-read each pinned commit and compare the facts
//
// What is recorded per model: the facts readModelFacts() gives for the file (the
// tensor breakdown and the attention layout, not the header bytes), and what
// evaluateFit() answers for every memory picture and context in src/replay/cases.ts.
// The replay test then re-runs those calls on the current code.

import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { evaluateFit } from "../src/fit";
import { readModelFacts, type ModelFacts } from "../src/hfHeader";
import { CTX_PRESETS, MEMORY_PRESETS, replaySettings, snapshot, type ReplayExpectation } from "../src/replay/cases";

const MODELS: { repo: string; file: string; note: string }[] = [
  { repo: "unsloth/Qwen3-0.6B-GGUF", file: "Qwen3-0.6B-Q4_K_M.gguf", note: "small dense model" },
  {
    repo: "bartowski/Llama-3.2-1B-Instruct-GGUF",
    file: "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
    note: "dense, output tied to the token embedding",
  },
  {
    repo: "unsloth/gemma-3-1b-it-GGUF",
    file: "gemma-3-1b-it-Q4_K_M.gguf",
    note: "sliding-window attention on most layers",
  },
  { repo: "LiquidAI/LFM2-1.2B-GGUF", file: "LFM2-1.2B-Q4_K_M.gguf", note: "hybrid: convolution and attention layers" },
  { repo: "unsloth/Qwen3-30B-A3B-GGUF", file: "Qwen3-30B-A3B-Q4_K_M.gguf", note: "mixture of experts" },
  {
    repo: "ggml-org/gpt-oss-20b-GGUF",
    file: "gpt-oss-20b-MXFP4.gguf",
    note: "mixture of experts, sliding-window layers, MXFP4",
  },
  {
    repo: "unsloth/gpt-oss-120b-GGUF",
    file: "Q4_K_M/gpt-oss-120b-Q4_K_M-00001-of-00002.gguf",
    note: "split into two shards",
  },
];

export interface ReplayCall {
  memory: string;
  ctx: number;
  expect: ReplayExpectation;
}

export interface ReplayModel {
  repo: string;
  /** The file as readModelFacts takes it: for a split model, its first shard. */
  file: string;
  note: string;
  /** The Hugging Face commit the header was read from. */
  revision: string;
  facts: ModelFacts;
  calls: ReplayCall[];
}

export interface Fixtures {
  about: string;
  models: ReplayModel[];
}

const FIXTURES_PATH = ["src", "replay", "fixtures.json"];

/** JSON round trip: what the fixture file holds, so fresh and stored facts compare alike. */
function plain<T>(value: T): T {
  return JSON.parse(JSON.stringify(value)) as T;
}

async function commitOf(repo: string): Promise<string> {
  const res = await fetch(`https://huggingface.co/api/models/${repo}`);
  if (!res.ok) throw new Error(`${repo}: HTTP ${res.status}`);
  const body = (await res.json()) as { sha?: string };
  if (!body.sha) throw new Error(`${repo}: no commit id in the API reply`);
  return body.sha;
}

function callsFor(facts: ModelFacts): ReplayCall[] {
  const calls: ReplayCall[] = [];
  for (const [memory, mem] of Object.entries(MEMORY_PRESETS)) {
    for (const ctx of CTX_PRESETS) {
      calls.push({ memory, ctx, expect: plain(snapshot(evaluateFit(facts, mem, replaySettings(ctx)))) });
    }
  }
  return calls;
}

async function headerFacts(repo: string, file: string, revision: string): Promise<ModelFacts> {
  return plain(await readModelFacts(repo, file, { revision }));
}

/** Two-space JSON, but arrays of numbers on one line: the tensor breakdown stays readable. */
function format(value: unknown, indent = ""): string {
  if (Array.isArray(value)) {
    if (value.every((x) => x === null || typeof x !== "object"))
      return `[${value.map((x) => JSON.stringify(x)).join(", ")}]`;
    const items = value.map((x) => `${indent}  ${format(x, indent + "  ")}`);
    return `[\n${items.join(",\n")}\n${indent}]`;
  }
  if (value !== null && typeof value === "object") {
    const entries = Object.entries(value).filter(([, v]) => v !== undefined);
    if (entries.length === 0) return "{}";
    const items = entries.map(([k, v]) => `${indent}  ${JSON.stringify(k)}: ${format(v, indent + "  ")}`);
    return `{\n${items.join(",\n")}\n${indent}}`;
  }
  return JSON.stringify(value);
}

async function record(root: string): Promise<void> {
  const models: ReplayModel[] = [];
  for (const spec of MODELS) {
    const revision = await commitOf(spec.repo);
    const facts = await headerFacts(spec.repo, spec.file, revision);
    models.push({ repo: spec.repo, file: spec.file, note: spec.note, revision, facts, calls: callsFor(facts) });
    console.log(
      `recorded ${spec.repo} @ ${revision.slice(0, 7)}: ${facts.nLayer} layers, ${facts.fetchedBytes} header bytes read`
    );
  }
  const fixtures: Fixtures = {
    about:
      "Recorded by scripts/record-replay.ts from real Hugging Face headers. Do not edit by hand: run npm run record-replay.",
    models,
  };
  writeFileSync(join(root, ...FIXTURES_PATH), format(fixtures) + "\n");
  console.log(`wrote ${models.length} models, ${models.reduce((n, m) => n + m.calls.length, 0)} calls`);
}

async function check(root: string): Promise<boolean> {
  const stored = JSON.parse(readFileSync(join(root, ...FIXTURES_PATH), "utf8")) as Fixtures;
  let ok = true;
  for (const model of stored.models) {
    const label = `${model.repo} ${model.file} @ ${model.revision.slice(0, 7)}`;
    const fresh = await headerFacts(model.repo, model.file, model.revision);
    const stale = plain(model.facts) as unknown as Record<string, unknown>;
    const freshByKey = fresh as unknown as Record<string, unknown>;
    const keys = [...new Set([...Object.keys(stale), ...Object.keys(freshByKey)])].filter(
      (k) => JSON.stringify(freshByKey[k]) !== JSON.stringify(stale[k])
    );
    if (keys.length === 0) {
      console.log(`same     ${label}`);
    } else {
      ok = false;
      console.log(`DIFFERS  ${label}: ${keys.join(", ")}`);
    }
  }
  return ok;
}

export async function main({ root, checkOnly }: { root: string; checkOnly: boolean }): Promise<boolean> {
  if (checkOnly) return check(root);
  await record(root);
  return true;
}
