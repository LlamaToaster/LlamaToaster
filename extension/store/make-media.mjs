// Renders the Chrome Web Store images from store/media/source/* and the live dist/popup.html.
//   node store/make-media.mjs     (needs `npm run build` first; uses Chrome headless)
//
// The store shows a screenshot at about half its size. Each slide has one headline, whole pieces of the real interface at 1.2 to 1.6 times their size
// (enough context to see where things are, still readable), and short notes of 25px or more.
//
// Sources, all @4x:
//   hf-panel.png           unsloth/gemma-4-12b-it-GGUF at 32k (store/capture-hf.mjs), with hf-panel.json: where each chip is
//   hf-panel-moe.png       unsloth/gemma-4-26B-A4B-it-GGUF at 128k: the "experts in RAM" and "not enough memory" marks
//   hf-panel-whatif.png    the first page again, with "What if I had more?" set to 64 GB of RAM and 24 GB of VRAM
//   hf-panel-8k.png, hf-panel-128k.png   the first page again, at CTX=8192 and CTX=131072
//   hf-panel-page.png      the top of that model page, 1100 px wide @2x (PAGE=1)
//   hf-panel-before.png, hf-panel-after.png   the "Hardware compatibility" card of that page without the extension and with it (PLAIN=1)
//   hf-panel-moe-tip.png   the MoE panel with the breakdown open on UD-Q4_K_M (TIP=UD-Q4_K_M)
//   popup-machine.png      auto-rendered from dist/popup.html (real hardware figures)
//   popup-whatif.png       auto-rendered from dist/popup.html ("What if I had more?" mode)
// The images made before 0.3.3 are kept in store/media/archive-0.3.2.
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { createServer } from "node:http";
import { mkdirSync, readFileSync, writeFileSync, rmSync, existsSync } from "node:fs";
import { basename, dirname, extname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const execFileAsync = promisify(execFile);

const here = dirname(fileURLToPath(import.meta.url));
const root = join(here, "..");
const dist = join(root, "dist");
const media = join(here, "media");
const sourceDir = join(media, "source");
const src = (f) => pathToFileURL(join(sourceDir, f)).href;
const fonts = pathToFileURL(join(dist, "fonts")).href;
const icons = pathToFileURL(join(root, "icons")).href;
const chrome = process.env.CHROME ?? "C:/Program Files/Google/Chrome/Application/chrome.exe";
const tmp = join(here, "build", "media-tmp");
mkdirSync(tmp, { recursive: true });
mkdirSync(sourceDir, { recursive: true });

// ---------------------------------------------------------------------------
// 1. Render real popup captures from dist/popup.html over localhost HTTP
//    (ES modules in popup.js require HTTP, not file://)
// ---------------------------------------------------------------------------
const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".png": "image/png",
  ".svg": "image/svg+xml",
  ".woff2": "font/woff2",
};

function startDistServer(htmlOverrides) {
  return new Promise((resolve) => {
    const srv = createServer((req, res) => {
      const p = (req.url ?? "/").split("?")[0];
      if (htmlOverrides[p]) {
        res.writeHead(200, { "Content-Type": MIME[".html"] });
        res.end(htmlOverrides[p]);
        return;
      }
      const file = join(dist, p.replace(/^\/+/, ""));
      if (!existsSync(file)) {
        res.writeHead(404);
        res.end("Not found");
        return;
      }
      res.writeHead(200, { "Content-Type": MIME[extname(file)] ?? "application/octet-stream" });
      res.end(readFileSync(file));
    });
    srv.listen(0, "127.0.0.1", () => resolve(srv));
  });
}

function buildPopupHtml({ whatIf, firefox = false }) {
  const rawHtml = readFileSync(join(dist, "popup.html"), "utf8");
  const mockSettings = {
    mode: "manual",
    ctx: 32768,
    marginMode: "preset",
    marginMib: 2560,
    ramMarginMode: "current",
    ramMarginMib: 4096,
    unifiedOverride: null,
    cpuOnly: false,
    sidePanel: false,
    whatIf,
    whatIfRamMib: whatIf ? 65536 : null,
    whatIfVramMib: whatIf ? 24576 : null,
    moreDetails: true,
    hideNotices: false,
  };
  const mockStore = {
    settings: mockSettings,
    theme: "dark",
    ui: { legendOpen: false },
    gpu: {
      name: "AMD Radeon RX 6600 XT",
      vendor: "amd",
      architecture: "rdna2",
      unified: false,
      noGpu: false,
      vramMib: 8192,
      detectedAt: Date.now(),
    },
    ramInfo: { type: "DDR4", mts: 3733, ratedMts: 3733, modules: 2 },
  };
  const mockHelper = {
    ok: true,
    reading: {
      os: "windows",
      gpus: [
        {
          name: "AMD Radeon RX 6600 XT",
          vendor: "amd",
          vendorId: 0x1002,
          deviceId: 0x73ff,
          integrated: false,
          dedicatedTotalMib: 8192,
          sharedTotalMib: 16332,
          dedicatedUsedMib: 2150,
          sharedUsedMib: 310,
          llamaDedicatedMib: 0,
          llamaSharedMib: 0,
          apps: [
            { name: "Chrome", mib: 1120 },
            { name: "Windows Desktop", mib: 640 },
          ],
        },
      ],
      ram: { type: "DDR4", mts: 3733, ratedMts: 3733, modules: 2 },
      memory: { totalMib: 31.9 * 1024, availableMib: 17.6 * 1024 },
      llamaRamMib: 0,
      topRam: [
        { name: "Chrome", mib: 5200 },
        { name: "VS Code", mib: 2400 },
      ],
      readAt: Date.now(),
    },
  };
  const mockScript = `<script>
  (() => {
    const store = ${JSON.stringify(mockStore)};
    const helperRes = ${JSON.stringify(mockHelper)};
    const noop = () => {};
    window.chrome = {
      storage: {
        local: {
          get: async (k) => {
            if (k == null) return { ...store };
            if (typeof k === "string") return { [k]: store[k] };
            if (Array.isArray(k)) return Object.fromEntries(k.map((x) => [x, store[x]]));
            return Object.fromEntries(Object.entries(k).map(([x, d]) => [x, store[x] ?? d]));
          },
          set: async (obj) => { Object.assign(store, obj); },
          remove: async (k) => { delete store[k]; },
        },
        onChanged: { addListener: noop },
      },
      system: {
        memory: {
          getInfo: async () => ({
            capacity: 31.9 * 1024 * 1024 * 1024,
            availableCapacity: 17.6 * 1024 * 1024 * 1024,
          }),
        },
        cpu: {
          getInfo: async () => ({
            modelName: "AMD Ryzen 5 5600X 6-Core Processor",
            numOfProcessors: 12,
          }),
        },
      },
      runtime: {
        sendMessage: async (msg) => (msg && msg.type === "helperRead" ? helperRes : null),
        getManifest: () => ({ version: "0.0.0" }),
        onMessage: { addListener: noop },
      },
      tabs: { create: async () => ({}) },
      windows: { getCurrent: async () => ({ id: 1 }) },
      sidePanel: { open: async () => {}, setPanelBehavior: async () => {} },
    };
    if (${firefox}) {
      // What Firefox gives an extension: no RAM or CPU figures (the helper has the RAM's), a sidebar.
      delete window.chrome.system;
      window.chrome.sidebarAction = {};
      Object.defineProperty(navigator, "userAgent", { value: "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:140.0) Gecko/20100101 Firefox/140.0" });
      Object.defineProperty(navigator, "hardwareConcurrency", { value: 12 });
    }
  })();
  </script>`;
  return rawHtml
    .replace("<head>", `<head>\n    ${mockScript}`)
    .replace("</head>", `<style>html,body{overflow:hidden !important}footer{display:none !important}.logo-rule{display:none !important}#legendSec{display:none !important}#memory{border-bottom:0 !important}</style>\n  </head>`);
}

const srv = await startDistServer({
  "/__popup_machine.html": buildPopupHtml({ whatIf: false }),
  "/__popup_whatif.html": buildPopupHtml({ whatIf: true }),
  "/__popup_firefox.html": buildPopupHtml({ whatIf: false, firefox: true }),
});
const port = srv.address().port;
const shoot = (out, url, w, h, scale, budget) =>
  execFileAsync(chrome, [
    "--headless=new",
    "--disable-gpu",
    "--hide-scrollbars",
    `--force-device-scale-factor=${scale}`,
    `--window-size=${w},${h}`,
    `--user-data-dir=${join(tmp, "profile-" + basename(out, ".png"))}`, // one each: they run side by side
    `--screenshot=${out}`,
    `--virtual-time-budget=${budget}`,
    url,
  ]);
await Promise.all(
  [
    ["popup-machine", "/__popup_machine.html", 618],
    ["popup-whatif", "/__popup_whatif.html", 590],
    ["popup-firefox", "/__popup_firefox.html", 618],
  ].map(async ([name, route, height]) => {
    await shoot(join(sourceDir, name + ".png"), `http://127.0.0.1:${port}${route}`, 400, height, 4, 3000);
    console.log("captured", name, `400x${height}@4x`);
  })
);
srv.closeAllConnections?.();
srv.close();

// ---------------------------------------------------------------------------
// 2. Exact bread-slice SVG marks (matching shared/breadMarks.ts)
// ---------------------------------------------------------------------------
const SLICE =
  "M2,13 L2,6.4 C0.4,5.8 0.3,1.2 6,1.2 C11.7,1.2 11.6,5.8 10,6.4 L10,13 Q10,13.7 9.3,13.7 L2.7,13.7 Q2,13.7 2,13 Z";
const SHADES = {
  1: { fill: "#FBF3DF", crust: "#D4B880" },
  2: { fill: "#EDD29B", crust: "#BE9450" },
  3: { fill: "#DBA457", crust: "#A06C2A" },
  4: { fill: "#F39A0E", crust: "#9A5A0C" },
  0: { fill: "#2A1C14", crust: "#B8865E" },
};
const DARK_SCALE = { 1: 0.9, 2: 0.94, 3: 0.97 };
const round = (n) => Math.round(n * 100) / 100;
function breadSvg(shades, px = 26, dark = true) {
  const n = shades.length;
  const step = 3.5;
  const falloff = 0.8;
  const off = [0];
  if (n >= 2) {
    const k = n - 1;
    const weights = Array.from({ length: k }, (_, i) => Math.pow(falloff, k - 1 - i));
    const scale = (step * k) / weights.reduce((a, b) => a + b, 0);
    for (const w of weights) off.push(off[off.length - 1] + w * scale);
  }
  const last = off[n - 1];
  const body = shades
    .map((s, i) => {
      const c = SHADES[s];
      const shrink = dark ? (DARK_SCALE[s] ?? 1) : 1;
      const sc = shrink !== 1 ? ` translate(6,7.8) scale(${shrink}) translate(-6,-7.8)` : "";
      let extra = "";
      if (s === 4) {
        extra = `<path d="M3.4,4.2 Q4.4,2.7 6.6,2.6" fill="none" stroke="#FFF6D8" stroke-width="1" stroke-linecap="round"/>`;
      } else if (s === 0) {
        // Doesn't fit: a light cross on the burnt slice (reads like ✖️).
        extra = `<path d="M3.2,5.8 L8.8,11.4 M8.8,5.8 L3.2,11.4" fill="none" stroke="#F4EFE6" stroke-width="1.7" stroke-linecap="round"/>`;
      }
      return `<g transform="translate(${round(off[i])},0)${sc}"><path d="${SLICE}" fill="${c.fill}" stroke="${c.crust}" stroke-width="1.25" stroke-linejoin="round"/>${extra}</g>`;
    })
    .join("");
  const vbW = round(12 + last + 0.6);
  const vbH = 14.6;
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="-0.3 0 ${vbW} ${vbH}" height="${px}" width="${round((px * vbW) / vbH)}" style="display:block;flex:none">${body}</svg>`;
}

// A part of a source image (x, y, w, h in the source page's css px), enlarged `scale` times.
function crop(file, pageWidth, { x, y, w, h, scale, radius = 18, style = "" }) {
  const px = (n) => round(n * scale) + "px";
  return `<div class="shot" style="width:${px(w)};height:${px(h)};border-radius:${radius}px;${style}"><img src="${src(file)}" style="width:${px(pageWidth)};margin:${px(-y)} 0 0 ${px(-x)}"></div>`;
}
const panels = Object.fromEntries(["hf-panel", "hf-panel-moe", "hf-panel-whatif", "hf-panel-8k", "hf-panel-128k"].map((n) => [n, JSON.parse(readFileSync(join(sourceDir, n + ".json"), "utf8"))]));
/** One quant chip as Hugging Face draws it, with our mark. `slices` is the mark the slide is about: a new capture that grades the quant otherwise must not go unnoticed. */
function chip(panel, quant, slices, scale) {
  const c = panels[panel].chips.find((q) => q.text.startsWith(quant + " "));
  if (!c || c.slices !== slices) throw new Error(`${panel}: ${quant} has ${c?.slices} slices, the slide says ${slices}`);
  return crop(panel + ".png", panels[panel].width, { ...c, scale, radius: 6 * scale, style: "border:0;box-shadow:none;flex:none" });
}
/** The rows from 4-bit to 8-bit: the same files on both machines, whichever way their chips wrap. */
function quants(panel) {
  const at = (q) => panels[panel].chips.find((c) => c.text.startsWith(q + " "));
  const y = at("IQ4_XS").y - 7, last = at("Q8_0");
  return crop(panel + ".png", panels[panel].width, { x: 9, y, w: 480, h: last.y + last.h + 6 - y, scale: 568 / 480 });
}
const popup = (file, y, h, scale = 2.92) => crop(file, 400, { x: 0, y, w: 400, h, scale, style: "background:#14110d;border:0;outline:2px solid #4c3b27" });

// ---------------------------------------------------------------------------
// 3. Shared CSS & Chrome Web Store slide layouts (1280x800, 440x280, 1400x560)
// ---------------------------------------------------------------------------
const css = `
@font-face{font-family:Barlow;font-weight:400;src:url(${fonts}/barlow-400.woff2)}
@font-face{font-family:Barlow;font-weight:500;src:url(${fonts}/barlow-500.woff2)}
@font-face{font-family:Barlow;font-weight:600;src:url(${fonts}/barlow-600.woff2)}
@font-face{font-family:"Barlow Condensed";font-weight:600;src:url(${fonts}/barlow-condensed-600.woff2)}
*{box-sizing:border-box;margin:0}
html,body{width:100%;height:100%;background:#13100c;color:#f4efe6;font:500 32px/1.3 Barlow,system-ui,sans-serif;-webkit-font-smoothing:antialiased;overflow:hidden}
.stage{position:relative;width:100%;height:100%;background:radial-gradient(1100px 620px at 82% -8%,#32210c 0%,#13100c 62%)}
.slide{position:absolute;inset:0;padding:24px 56px 26px;display:flex;flex-direction:column}
h1{font:600 78px/1.04 "Barlow Condensed",Barlow,sans-serif;text-transform:uppercase;letter-spacing:.01em;color:#f4efe6;white-space:nowrap}
h1 b{color:#f5a623;font-weight:600}
.sub{color:#e2d9ca;font-size:36px;line-height:1.25;margin-top:4px}
.fill{flex:1;display:flex;flex-direction:column;justify-content:center;gap:22px}
.shot{position:relative;border:1px solid #47392b;box-shadow:0 22px 60px rgba(0,0,0,.62);overflow:hidden;background:#fff}
.shot img{display:block;max-width:none}
.rows{gap:16px}
.row{background:rgba(28,22,16,.9);border:1px solid #3d3022;border-radius:18px;height:108px;padding:0 24px;display:flex;align-items:center}
.cols{display:flex;gap:32px;align-items:center}
.cols>*{flex:none}
.cols>.legend,.cols>.notes{flex:1;min-width:0;display:flex;flex-direction:column;gap:14px}
.legend .row{height:auto;min-height:114px;padding:12px 18px}
.legend .m{width:92px;flex:none}
.legend .row b{font-size:31px}
.legend p,.notes p{font-size:25px;line-height:1.25;color:#cfc5b5;margin-top:4px}
.cols>.notes{gap:40px}
.notes b{font:600 36px/1.15 Barlow,sans-serif;color:#f5a623}
.notes p{font-size:29px;color:#f4efe6}
.cols ul{list-style:none;padding:0;margin-top:26px;width:568px}
.cols li{position:relative;padding-left:28px;margin-top:14px;font-size:28px;line-height:1.25;color:#e2d9ca}
.cols li:before{content:"";position:absolute;left:0;top:11px;width:13px;height:13px;border-radius:3px;background:#f5a623}
.cols li b{font-weight:600;color:#f4efe6}
.ba p{font-size:29px;color:#e2d9ca;margin-bottom:10px}
.ba p b{font-weight:600;color:#f5a623}
.row .c{width:484px;flex:none}
.row b{font:600 44px/1.1 Barlow,sans-serif;color:#f4efe6}
.row i{font-style:normal;color:#f5a623}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:24px}
.card{background:linear-gradient(160deg,rgba(36,28,19,.92),rgba(22,17,12,.92));border:1px solid #443525;border-radius:20px;padding:38px 36px;height:268px}
.card b{display:block;font:600 76px/1 "Barlow Condensed",sans-serif;color:#f5a623;letter-spacing:.01em;text-transform:uppercase}
.card p{font-size:38px;line-height:1.22;color:#f4efe6;margin-top:18px}
.logo{display:flex;align-items:center}
.pills{display:flex;gap:10px;margin-top:12px}
.pill{display:flex;align-items:center;gap:8px;background:#faf8f5;color:#2c2520;border-radius:9px;padding:8px 11px;font:600 20px/1 Barlow,sans-serif}
`;

const page = (body) =>
  `<!doctype html><html><head><meta charset="utf-8"><style>${css}</style></head><body><div class="stage">${body}</div></body></html>`;
const slide = (title, body) => [1280, 800, page(`<div class="slide"><h1>${title}</h1>${body}</div>`)];

const jobs = {
  // 1: the whole model page as Hugging Face shows it, and its panel enlarged on top
  "screenshot-1-hf-page": slide(
    `Will this model run <b>on your machine?</b>`,
    `<p class="sub">Reads the GGUF file itself, right on the model page.</p>
     <div class="fill"><div style="position:relative">
       ${crop("hf-panel-page.png", 1100, { x: 0, y: 0, w: 1100, h: 540, scale: 1168 / 1100, style: "filter:brightness(.96)" })}
       ${crop("hf-panel.png", panels["hf-panel"].width, { x: 9, y: 0.5, w: 480, h: 244, scale: 1.45, style: "position:absolute;right:-22px;bottom:-14px;border:3px solid #f5a623" })}
     </div></div>`
  ),

  // 2: the whole list of quants, and what each mark means
  "screenshot-2-marks": slide(
    `Every quant, <b>marked at a glance</b>`,
    `<div class="fill"><div class="cols">
      ${crop("hf-panel.png", panels["hf-panel"].width, { x: 9, y: 0.5, w: 480, h: 477, scale: 1.34 })}
      <div class="legend">
      ${[
        [[1, 2, 3, 4], "<i>Runs fully on the GPU</i>", "The whole model fits in VRAM"],
        [[1, 2, 3], "MoE experts in RAM", "All layers stay on the GPU"],
        [[1, 2], "Half or more on the GPU", "The other layers go to RAM"],
        [[1], "Under half on the GPU", "Mostly in RAM, slower"],
        [[0], "Not enough memory", "Known before you download"],
      ]
        .map(([shades, text, note]) => `<div class="row"><div class="m">${breadSvg(shades, 46)}</div><div><b>${text}</b><p>${note}</p></div></div>`)
        .join("")}
      </div>
    </div></div>`
  ),

  // 3: the breakdown that opens on a mark
  "screenshot-3-breakdown": slide(
    `Hover a mark <b>for the exact split</b>`,
    `<div class="fill"><div class="cols">
      ${crop("hf-panel-moe-tip.png", panels["hf-panel-moe"].width, { x: 9, y: 0.5, w: 480, h: 350, scale: 1.6 })}
      <div class="notes">
        <div><b>Layers and experts</b><p>How many go to VRAM and how many to RAM</p></div>
        <div><b>Every GiB</b><p>Weights, KV cache, compute and buffers</p></div>
        <div><b>0.18% median error</b><p>Memory, checked against llama.cpp on 2,602 files</p></div>
      </div>
    </div></div>`
  ),

  // 4: the popup, its two halves side by side
  "screenshot-4-machine": slide(
    `Counts your <b>real free memory</b>`,
    `<div class="fill"><div class="cols">
      <div>${popup("popup-machine.png", 0, 232, 1.42)}
        <ul><li>Calculators assume an <b>empty card</b></li><li>Slide to set <b>how much a model may use</b></li><li>Live free VRAM comes from an <b>optional local helper</b></li><li><b>No account, no tracking</b></li></ul>
      </div>
      ${popup("popup-machine.png", 234, 384, 1.42)}
    </div></div>`
  ),

  // 4 for addons.mozilla.org: Firefox's popup, where the helper reads the RAM too
  "firefox-4-machine": slide(
    `Counts your <b>real free memory</b>`,
    `<div class="fill"><div class="cols">
      <div>${popup("popup-firefox.png", 0, 232, 1.42)}
        <ul><li>Calculators assume an <b>empty card</b></li><li>Slide to set <b>how much a model may use</b></li><li>Live free RAM and VRAM come from an <b>optional local helper</b></li><li><b>No account, no tracking</b></li></ul>
      </div>
      ${popup("popup-firefox.png", 234, 384, 1.42)}
    </div></div>`
  ),

  // 5: the same files at a short and at a long context
  "screenshot-5-context": slide(
    `How well it fits <b>at your context</b>`,
    `<p class="sub">Move the slider and the marks update on the spot.</p>
     <div class="fill"><div class="cols ba">
      ${[["hf-panel-8k", "8k"], ["hf-panel-128k", "128k"]]
        .map(([panel, ctx]) => `<div><p>8 GiB card, <b>${ctx} tokens</b></p>${crop(panel + ".png", panels[panel].width, { x: 9, y: 47, w: 480, h: 390, scale: 568 / 480 })}</div>`)
        .join("")}
    </div></div>`
  ),

  // Spare: the popup's imagined machine, and the same quants on both machines
  "spare-whatif": slide(
    `<b>What if</b> you had more memory?`,
    `<p class="sub">The marks on open Hugging Face pages follow the sliders.</p>
     <div class="fill"><div class="cols">
      ${popup("popup-whatif.png", 234, 356, 1.42)}
      <div class="ba">
        <p>Your machine: <b>8 GiB of VRAM</b></p>
        ${quants("hf-panel")}
        <p style="margin-top:20px">What if: <b>24 GiB of VRAM</b></p>
        ${quants("hf-panel-whatif")}
      </div>
    </div></div>`
  ),

  // Spare: the same card of the same page without the extension and with it
  "spare-before-after": slide(
    `The same page, <b>with the answer</b>`,
    `<div class="fill"><div class="cols ba" style="align-items:flex-start">
      ${[["hf-panel-before", 356, "Hugging Face as usual: <span>names and sizes</span>"], ["hf-panel-after", 475, "<b>With LlamaToaster: what runs, and how</b>"]]
        .map(([name, h, text]) => `<div><p>${text}</p>${crop(name + ".png", 481, { x: 0, y: 0, w: 481, h, scale: 568 / 481 })}</div>`)
        .join("")}
    </div></div>`
  ),

  // Spare: privacy
  "spare-privacy": slide(
    `Private. <b>Nothing is sent to us.</b>`,
    `<div class="fill"><div class="grid">
      <div class="card"><b>A few MB</b><p>Reads the file header, never the whole model</p></div>
      <div class="card"><b>100% local</b><p>Runs in your browser, settings stay there</p></div>
      <div class="card"><b>No tracking</b><p>No account, no analytics</p></div>
      <div class="card"><b>Open source</b><p>MIT license, code on GitHub</p></div>
    </div></div>`
  ),

  // Small promo tile (440x280): brand, headline, three marks
  "promo-small-440x280": [
    440,
    280,
    page(`
      <div style="position:absolute;left:24px;top:14px;right:20px">
        <div class="logo" style="gap:12px"><img src="${icons}/llama.png" style="width:64px;height:64px"><img src="${icons}/wordmark.png" style="height:36px"></div>
        <h1 style="font-size:47px;line-height:1.02;margin-top:8px">Will this local<br>model <b>run?</b></h1>
        <p style="font-size:21px;line-height:1.2;color:#e2d9ca;margin-top:5px">See it right on Hugging Face</p>
        <div class="pills">
          <div class="pill">${breadSvg([1, 2, 3, 4], 21, false)}Q4_K_M</div>
          <div class="pill">${breadSvg([1, 2], 21, false)}Q6_K</div>
          <div class="pill">${breadSvg([0], 21, false)}Q8_0</div>
        </div>
      </div>
    `),
  ],

  // Marquee promo tile (1400x560): brand, headline, the model page with its panel enlarged on top
  "promo-marquee-1400x560": [
    1400,
    560,
    page(`
      <div style="position:absolute;left:56px;top:44px;width:560px">
        <div class="logo" style="gap:20px"><img src="${icons}/llama.png" style="width:96px;height:96px"><img src="${icons}/wordmark.png" style="height:52px"></div>
        <h1 style="font-size:82px;margin-top:20px">Will this model<br>run <b>on your<br>machine?</b></h1>
        <p class="sub" style="font-size:32px;margin-top:14px">Reads the GGUF file itself,<br>right on Hugging Face.</p>
      </div>
      ${crop("hf-panel-page.png", 1100, { x: 38, y: 82, w: 600, h: 240, scale: 1.17, style: "position:absolute;left:624px;top:28px;filter:brightness(.96)" })}
      ${crop("hf-panel.png", panels["hf-panel"].width, { x: 9, y: 0.5, w: 480, h: 244, scale: 1.52, style: "position:absolute;right:28px;bottom:26px;border:3px solid #f5a623" })}
    `),
  ],
};

const queue = Object.entries(jobs);
async function renderNext() {
  for (let job; (job = queue.shift()); ) {
    const [name, [w, h, html]] = job;
    const f = join(tmp, name + ".html");
    writeFileSync(f, html);
    await shoot(join(media, name + ".png"), pathToFileURL(f).href, w, h, 1, 4000);
    console.log("rendered", name, w + "x" + h);
  }
}
await Promise.all([renderNext(), renderNext(), renderNext(), renderNext()]);
rmSync(tmp, { recursive: true, force: true });
