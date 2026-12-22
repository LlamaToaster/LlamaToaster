// Copies the Chrome native-messaging VRAM helper from the LlamaToaster/extension
// repo (helper/) into worker/chrome-host/, so every worker install/update ships
// the exact same up-to-date helper as the standalone extension installer.
//
//   node scripts/sync-chrome-host.mjs <path to a LlamaToaster/extension checkout>
//
// Change the helper in LlamaToaster/extension (helper/), then sync here.
// The "Sync chrome-host" workflow runs this daily and opens a PR when anything changed.

import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const FILES = [
  "vram-host.ps1",
  "vram-host.bat",
  "vram-host.mjs",
  "register.ps1",
  "register.sh",
];

const here = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const upstreamArg = process.argv[2];
if (!upstreamArg) {
  console.error("usage: node scripts/sync-chrome-host.mjs <path to LlamaToaster/extension checkout>");
  process.exit(2);
}

const upstream = resolve(upstreamArg);
const upHelper = join(upstream, "helper");
if (!existsSync(join(upHelper, "vram-host.mjs")) || !existsSync(join(upHelper, "vram-host.ps1"))) {
  console.error(`${upHelper} does not look like LlamaToaster/extension's helper/ folder`);
  process.exit(2);
}

const outDir = join(here, "worker", "chrome-host");
mkdirSync(outDir, { recursive: true });

let changed = 0;
for (const name of FILES) {
  const src = join(upHelper, name);
  if (!existsSync(src)) throw new Error(`Missing ${src}`);
  const raw = readFileSync(src, "utf8");
  // Keep LF on POSIX scripts and JS modules so sh/node never choke on CRLF.
  const text = name.endsWith(".sh") || name.endsWith(".mjs") ? raw.replace(/\r\n/g, "\n") : raw;
  const dest = join(outDir, name);
  if (existsSync(dest) && readFileSync(dest, "utf8") === text) continue;
  writeFileSync(dest, text);
  console.log(`updated worker/chrome-host/${name}`);
  changed++;
}

console.log(changed ? `${changed} file(s) changed` : `worker/chrome-host/ is up to date (${FILES.length} files)`);
