// Saves the "Hardware compatibility" box of a few Hugging Face GGUF repos for
// hfPage.test.ts (src/__fixtures__/hf-pages). Run it when Hugging Face may have
// changed its page, then run the tests: a failure means the markup moved.
//
//   npm run capture-hf-pages
//
// Needs the network. It reads each repo's public page as the server sends it and
// parses it with jsdom, which runs none of the page's scripts. The box is the same
// markup the page has once Hugging Face's own scripts have run, but for the log-in
// link's ?next= (compared in Chromium on 2026-12-28).

import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { JSDOM } from "jsdom";

const here = dirname(fileURLToPath(import.meta.url));
const out = join(here, "..", "src", "__fixtures__", "hf-pages");

// Each repo shows the chips a different way.
const HF_PAGES = {
  "unsloth/Qwen3-8B-GGUF": "quants only, at eight bit levels",
  "unsloth/gemma-4-E4B-it-GGUF": "MTP heads with Hugging Face's MTP badge beside the models",
  "z-lab/Qwen3.8-27B-DFlash2-GGUF": "drafts only: Hugging Face puts no badge on any chip",
};

mkdirSync(out, { recursive: true });
const day = new Date().toISOString().slice(0, 10);
for (const [repo, what] of Object.entries(HF_PAGES)) {
  const url = `https://huggingface.co/${repo}`;
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const { document } = new JSDOM(await res.text()).window;
  const chip = document.querySelector('div[class*="group/gguf"] button');
  if (!chip) throw new Error(`${url}: no GGUF quant chips on the page; has Hugging Face changed it?`);
  // The smallest part of the page with both the chips and their heading, found without
  // hfPage.ts's own idea of where the heading is, so a test can tell if that moved.
  let box = chip;
  while (box && !box.textContent.includes("Hardware compatibility")) box = box.parentElement;
  if (!box) throw new Error(`${url}: no "Hardware compatibility" heading above the chips`);
  writeFileSync(
    join(out, `${repo.replace("/", "__")}.html`),
    `<!-- ${url}: ${what}. Saved ${day} by scripts/capture-hf-pages.mjs. -->\n${box.outerHTML}\n`
  );
  console.log(`${repo}: ${box.querySelectorAll('div[class*="group/gguf"] button').length} chips`);
}
