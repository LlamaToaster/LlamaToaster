// Bundles app/scripts/record-replay.ts with esbuild (as build.mjs does) and runs it.
//
//   node app/scripts/record-replay.mjs           re-record src/replay/fixtures.json
//   node app/scripts/record-replay.mjs --check   compare the header facts with the fixtures
//
// Needs the network: it asks Hugging Face for each repo's current commit and reads
// the header bytes of its files (never the weights).

import * as esbuild from "esbuild";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const root = join(here, "..");
const dir = mkdtempSync(join(tmpdir(), "llamatoaster-replay-"));
try {
  const outfile = join(dir, "record-replay.mjs");
  await esbuild.build({
    entryPoints: [join(here, "record-replay.ts")],
    bundle: true,
    platform: "node",
    format: "esm",
    outfile,
    logLevel: "warning",
  });
  const { main } = await import(pathToFileURL(outfile).href);
  const ok = await main({ root, checkOnly: process.argv.includes("--check") });
  process.exitCode = ok ? 0 : 1;
} finally {
  rmSync(dir, { recursive: true, force: true });
}
