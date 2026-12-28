#!/usr/bin/env node
/**
 * LlamaToaster — pitch deck builder.
 * Renders a pitch-deck Markdown source to a dark 1280x720 PDF via headless Edge/Chrome.
 * Zero npm dependencies.
 *
 * Usage:
 *   node app/scripts/pitch-to-pdf.mjs [--variant full|combined|notrust] <in.md> <out.pdf>
 *   node app/scripts/pitch-to-pdf.mjs --html-only <in.md> <out.html>
 *   node app/scripts/pitch-to-pdf.mjs --shots <in.md> <outDir> [slide numbers...]
 *
 * Same design system as v2 (Bahnschrift display + Segoe UI body, one violet
 * accent, green reserved for "verified" semantics) but a 10-slide blueprint:
 * v2's overloaded slide 2 is split into Catalog / Configuration, and two new
 * slides carry what the earlier decks never showed — what is already built,
 * and where the product sits against the tools people already use.
 *
 *  1 Cover        centered; hero "≈4 000 000 · 14 · 1"
 *  2 Catalog      50/50; big catalog numbers left, cell-grid + hot cell right
 *  3 Configuration 52/48; the 14 axes as a chip field + 3 numbered pains
 *  4 Missing Half 50/50; quality bars scored nightly vs a giant "0"
 *  5 Why Now      46/54; three ✗ traps left, the crossed line right
 *  6 Fix          42/58; INTENT -> 3-stage chain -> 4 profile cards
 *  7 Already Built full-width 3x3 capability grid, "runs today" stamp
 *  8 Trust        54/46; 4 method checks + a mock card with a rejected row
 *  9 Where It Sits full-width 5-row comparison table
 * 10 Ask          centered; "1" command, URL pills, audience strip
 */

import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { basename, join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { spawnSync } from "node:child_process";
import { tmpdir } from "node:os";
import { extract, parseSlides } from "./pitch/markdown.mjs";
import { CSS } from "./pitch/styles.mjs";
import { RENDERERS, VARIANTS, coverSlide } from "./pitch/slides.mjs";

function buildHtml(mdText, renderers) {
  const rr = renderers || RENDERERS;
  const slides = parseSlides(mdText);
  const body = slides
    .map((raw, i) => {
      const o = extract(raw);
      const fn = rr[i] || coverSlide;
      return fn(o, i, slides.length);
    })
    .join("\n");
  return `<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>LlamaToaster — pitch deck</title>
<style>${CSS}</style>
</head><body>
${body}
<script>
(function () {
  // #slide-N renders that one slide alone at exactly 1280x720, which is what
  // the --shots path screenshots. Without the hash every slide stacks, which
  // is what the print-to-PDF path needs.
  if (location.hash && location.hash.indexOf("slide-") === 1) {
    document.body.classList.add("preview");
  }
})();
</script>
</body></html>`;
}

const BROWSER_CANDIDATES = [
  "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
  "C:/Program Files/Microsoft/Edge/Application/msedge.exe",
  "C:/Program Files/Google/Chrome/Application/chrome.exe",
  "C:/Program Files (x86)/Google/Chrome/Application/chrome.exe",
];

function findBrowser() {
  return BROWSER_CANDIDATES.find((p) => existsSync(p)) ?? null;
}

function launch(browser, profile, extra, url) {
  const args = [
    "--headless",
    "--disable-gpu",
    "--disable-extensions",
    "--no-first-run",
    "--no-default-browser-check",
    "--hide-scrollbars",
    ...extra,
    url,
    `--user-data-dir=${profile}`,
  ];
  return spawnSync(browser, args, { stdio: ["ignore", "pipe", "pipe"], encoding: "utf8", timeout: 120_000 });
}

function runBrowser(extra, url) {
  const browser = findBrowser();
  if (!browser) {
    console.error("No Edge/Chrome found. Install Microsoft Edge or edit BROWSER_CANDIDATES.");
    process.exit(1);
  }
  const profile = join(tmpdir(), `lt-pitch-v3-${Date.now()}-${Math.round(Math.random() * 1e6)}`);
  const res = launch(browser, profile, extra, url);
  try {
    rmSync(profile, { recursive: true, force: true });
  } catch {}
  if (res.error) {
    console.error(`browser spawn failed (${res.error.code}): ${browser}`);
    process.exit(1);
  }
  if (res.status !== 0) {
    console.error((res.stderr || res.stdout || "browser failed").slice(0, 2000));
    process.exit(res.status ?? 1);
  }
}

function printPdf(htmlPath, outPdf) {
  if (existsSync(outPdf)) {
    try {
      rmSync(outPdf, { force: true });
    } catch (e) {
      console.error(`WARN: cannot replace ${outPdf} — it may be open in a PDF viewer.`);
      console.error(String(e.message || e));
      process.exit(2);
    }
  }
  runBrowser(
    ["--no-pdf-header-footer", "--print-to-pdf-no-header", `--print-to-pdf=${resolve(outPdf)}`],
    pathToFileURL(htmlPath).href
  );
  if (!existsSync(outPdf)) {
    console.error("PDF was not produced.");
    process.exit(1);
  }
}

function screenshotSlide(htmlPath, outPng, n) {
  runBrowser(
    ["--window-size=1280,720", "--virtual-time-budget=1500", `--screenshot=${resolve(outPng)}`],
    `${pathToFileURL(htmlPath).href}#slide-${n}`
  );
  if (!existsSync(outPng)) {
    console.error(`Screenshot not produced: ${outPng}`);
    process.exit(1);
  }
}

function writeTempHtml(mdText, renderers) {
  const tmpHtml = join(tmpdir(), `lt-pitch-v3-${Date.now()}.html`);
  writeFileSync(tmpHtml, buildHtml(mdText, renderers));
  return tmpHtml;
}

function main() {
  const args = process.argv.slice(2);
  const vIdx = args.indexOf("--variant");
  const variant = vIdx !== -1 && args.length > vIdx + 1 ? args[vIdx + 1] : "full";
  if (vIdx !== -1) args.splice(vIdx, 2);
  const renderers = VARIANTS[variant] || RENDERERS;

  if (args[0] === "--html-only" && args.length >= 3) {
    const mdText = readFileSync(resolve(args[1]), "utf8");
    writeFileSync(resolve(args[2]), buildHtml(mdText, renderers));
    console.log(`HTML written: ${resolve(args[2])}`);
    return;
  }

  if (args[0] === "--shots" && args.length >= 3) {
    const mdText = readFileSync(resolve(args[1]), "utf8");
    const tmpHtml = writeTempHtml(mdText, renderers);
    const outDir = resolve(args[2]);
    mkdirSync(outDir, { recursive: true });
    const total = parseSlides(mdText).length;
    const picks = args
      .slice(3)
      .filter((a) => /^\d+$/.test(a))
      .map(Number);
    const shots = picks.length ? picks : Array.from({ length: total }, (_, i) => i + 1);
    for (const n of shots) {
      if (n < 1 || n > total) continue;
      const png = join(outDir, `slide-${String(n).padStart(2, "0")}.png`);
      screenshotSlide(tmpHtml, png, n);
      console.log(`shot: ${png}`);
    }
    try {
      rmSync(tmpHtml, { force: true });
    } catch {}
    console.log(`slides rendered: ${total}`);
    return;
  }

  if (args.length >= 2) {
    const inPath = resolve(args[0]);
    const outPdf = resolve(args[1]);
    const mdText = readFileSync(inPath, "utf8");
    const tmpHtml = writeTempHtml(mdText, renderers);
    console.log(
      `Rendering ${basename(inPath)} -> ${outPdf} (${parseSlides(mdText).length} slides, variant ${variant})`
    );
    printPdf(tmpHtml, outPdf);
    try {
      rmSync(tmpHtml, { force: true });
    } catch {}
    console.log(`PDF written: ${outPdf}`);
    return;
  }

  console.log(`Usage:
  node scripts/pitch-to-pdf.mjs [--variant full|combined|notrust] <in.md> <out.pdf>
  node scripts/pitch-to-pdf.mjs --html-only <in.md> <out.html>
  node scripts/pitch-to-pdf.mjs --shots <in.md> <outDir> [slide numbers...]`);
}

main();
