// Copies the browser extension's local VRAM helper (extension/helper/) into
// app/worker/chrome-host/, so every worker install/update ships the same
// helper as the standalone helper installer. Worker installs check out only
// app/worker and shared, so the worker needs its own copy.
//
//   npm run sync-chrome-host
//
// Change the helper in extension/helper/, then run this. A test
// (app/worker/chromeHostCopy.test.ts) fails while the two differ.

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

const repoRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..", "..");
const upHelper = join(repoRoot, "extension", "helper");
if (!existsSync(join(upHelper, "vram-host.mjs")) || !existsSync(join(upHelper, "vram-host.ps1"))) {
  console.error(`${upHelper} does not look like the extension's helper/ folder`);
  process.exit(2);
}

const outDir = join(repoRoot, "app", "worker", "chrome-host");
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
  console.log(`updated app/worker/chrome-host/${name}`);
  changed++;
}

console.log(changed ? `${changed} file(s) changed` : `app/worker/chrome-host/ is up to date (${FILES.length} files)`);
