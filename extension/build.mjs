// Builds the LlamaToaster Chrome extension into dist/ (load that
// folder with chrome://extensions -> "Load unpacked").
//
//   npm run build           one build
//   npm run watch           rebuild on change
//   npm run build:firefox   the Firefox build, into dist-firefox/ (load its manifest.json
//                           with about:debugging -> This Firefox -> "Load Temporary Add-on")
//
// The fit logic is the app's own: the repository's shared/ (../shared), the
// files the app builds from too, so the extension, the web UI and the app give
// the same answer for the same header and memory.

import * as esbuild from "esbuild";
import { cpSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { svgTree } from "./svgTree.mjs";

const here = dirname(fileURLToPath(import.meta.url));
const firefox = process.argv.includes("--firefox");
const out = join(here, firefox ? "dist-firefox" : "dist");
const watch = process.argv.includes("--watch");

rmSync(out, { recursive: true, force: true });
mkdirSync(join(out, "icons"), { recursive: true });
mkdirSync(join(out, "fonts"), { recursive: true });

// One manifest.json is kept, Chrome's; Firefox's is made from it. The code is the same (src/platform.ts).
function firefoxManifest(m) {
  // "key" pins the Chrome extension's ID; Firefox takes gecko.id below instead.
  const { key: _chromeKey, side_panel, ...rest } = m;
  return {
    ...rest,
    // Firefox runs the background as an event page: it has no extension service workers.
    background: { scripts: [m.background.service_worker], type: "module" },
    sidebar_action: {
      default_panel: side_panel.default_path,
      default_title: m.name,
      default_icon: m.action.default_icon,
      open_at_install: false,
    },
    permissions: m.permissions.filter((p) => !["system.memory", "system.cpu", "sidePanel"].includes(p)),
    browser_specific_settings: {
      gecko: {
        // The local helper lets in this ID (helper/register.*). Never change it once the add-on is published.
        id: "extension@llamatoaster.com",
        strict_min_version: "140.0",
        data_collection_permissions: { required: ["none"] },
      },
    },
  };
}
const manifest = JSON.parse(readFileSync(join(here, "manifest.json"), "utf8"));
writeFileSync(
  join(out, "manifest.json"),
  JSON.stringify(firefox ? firefoxManifest(manifest) : manifest, null, 2) + "\n"
);
for (const f of ["popup.html", "popup.css", "content.css"]) cpSync(join(here, f), join(out, f));
// The side panel is the popup page, marked so it fills the panel's width.
writeFileSync(
  join(out, "panel.html"),
  readFileSync(join(here, "popup.html"), "utf8").replace("<body>", '<body class="panel">')
);
for (const s of [16, 32, 48, 128]) cpSync(join(here, "icons", `icon-${s}.png`), join(out, "icons", `icon-${s}.png`));
// The toolbar button shows the toaster with flames (the app's toaster_favicon:
// 16 and 32 are its hand-made sizes, 48 is scaled from the 55px art); the
// extension's own icon (chrome://extensions, the store) stays the llama.
for (const s of [16, 32, 48]) cpSync(join(here, "icons", `toolbar-${s}.png`), join(out, "icons", `toolbar-${s}.png`));
cpSync(join(here, "icons", "llama.png"), join(out, "icons", "llama.png"));
// The popup header's llama, cut from the original at 1x, 2x and 3x so the browser never resamples it.
for (const s of [44, 88, 132]) cpSync(join(here, "icons", `llama-${s}.png`), join(out, "icons", `llama-${s}.png`));
cpSync(join(here, "icons", "wordmark.png"), join(out, "icons", "wordmark.png"));

const fontDir = join(here, "node_modules", "@fontsource");
const fonts = {
  "barlow-400.woff2": "barlow/files/barlow-latin-400-normal.woff2",
  "barlow-500.woff2": "barlow/files/barlow-latin-500-normal.woff2",
  "barlow-600.woff2": "barlow/files/barlow-latin-600-normal.woff2",
  "barlow-condensed-600.woff2": "barlow-condensed/files/barlow-condensed-latin-600-normal.woff2",
  "plex-mono-400.woff2": "ibm-plex-mono/files/ibm-plex-mono-latin-400-normal.woff2",
};
for (const [name, src] of Object.entries(fonts)) cpSync(join(fontDir, src), join(out, "fonts", name));

// The toaster drawn on Hugging Face pages: the "Option 1 minimal" 32x32 icon
// (icons/toaster.svg embeds it as PNG, cut from the design sheet); its dial is a
// circle-clipped copy in the .lt-knob group, which turns while headers are read.
function toasterSvg() {
  const svg = readFileSync(join(here, "icons", "toaster.svg"), "utf8");
  if (!svg.includes('class="lt-knob"')) throw new Error('toaster.svg: the dial must be a <g class="lt-knob">');
  return svgTree(svg);
}
const virtualPlugin = {
  name: "lt-virtual",
  setup(b) {
    b.onResolve({ filter: /^virtual:toaster-svg$/ }, (a) => ({ path: a.path, namespace: "lt-virtual" }));
    b.onLoad({ filter: /.*/, namespace: "lt-virtual" }, () => ({
      contents: `export default ${JSON.stringify(toasterSvg())};`,
      loader: "js",
    }));
  },
};

const options = {
  entryPoints: {
    background: join(here, "src", "background.ts"),
    content: join(here, "src", "content.ts"),
    popup: join(here, "src", "popup.ts"),
    theme: join(here, "src", "themeBoot.ts"),
  },
  outdir: out,
  bundle: true,
  format: "esm",
  target: firefox ? "firefox140" : "chrome120",
  sourcemap: "linked",
  logLevel: "info",
  plugins: [virtualPlugin],
};

// Content scripts are classic scripts: no top-level import/export allowed.
// The theme boot script runs in <head> before the page paints: classic too.
const contentOptions = {
  ...options,
  entryPoints: { content: options.entryPoints.content, theme: options.entryPoints.theme },
  format: "iife",
};
const moduleOptions = {
  ...options,
  entryPoints: { background: options.entryPoints.background, popup: options.entryPoints.popup },
};

if (watch) {
  const a = await esbuild.context(contentOptions);
  const b = await esbuild.context(moduleOptions);
  await Promise.all([a.watch(), b.watch()]);
} else {
  await esbuild.build(contentOptions);
  await esbuild.build(moduleOptions);
}
