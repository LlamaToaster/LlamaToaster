// Captures the real Hugging Face model page with the built extension's content script (dist/content.js + content.css)
// run on it against a mocked chrome.* API (and web security off, standing in for the extension's host permissions) (headless Chrome will not run an unpacked extension's content scripts),
// for the Chrome Web Store screenshots. Writes store/media/source/<NAME>.png (hf-panel): the GGUF panel alone, @4x so that a
// slide can show a part of it two or three times larger and still sharp, and <NAME>.json: where its parts are, css px.
//   npm run build && node store/capture-hf.mjs
//   NAME=hf-panel-moe HF_URL=https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF CTX=131072 PORT=9334 node store/capture-hf.mjs
//   PAGE=1 also writes <NAME>-page.png: the top of the whole model page (@2x). TIP=<quant> also writes <NAME>-tip.png and .json: the panel with
//   "More details" on and the pointer on that quant's mark, so the breakdown is open.
//   PLAIN=1 also writes <NAME>-before.png and <NAME>-after.png (and .json): Hugging Face's whole "Hardware compatibility"
//   card without the extension and with it, and <NAME>-page-before.png / <NAME>-page-after.png: the first screen of the model page (1477x1105 @2x), both ways.
//   NAME=hf-panel-whatif WHATIF=1 node store/capture-hf.mjs     (after hf-panel: it reuses the header facts that run read)
import { spawn } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const dist = join(here, "..", "dist");
const out = join(here, "media", "source");
const profile = join(here, "build", `hf-profile-${process.env.PORT ?? 9333}`);
const chrome = process.env.CHROME ?? "C:/Program Files/Google/Chrome/Application/chrome.exe";
const URL_ = process.env.HF_URL ?? "https://huggingface.co/unsloth/gemma-4-12b-it-GGUF";
const PORT = Number(process.env.PORT ?? 9333);
const CTX = Number(process.env.CTX ?? 32768);
// The header facts read from the network, kept between runs: reading them is most of a run (about a minute).
const WHATIF = !!process.env.WHATIF; // the popup's "What if I had more?": 64 GB of RAM, 24 GB of VRAM
const NAME = process.env.NAME ?? "hf-panel";
const factsFile = join(here, "build", `facts-${URL_.split("/").pop()}.json`);
const factsCache = existsSync(factsFile) ? JSON.parse(readFileSync(factsFile, "utf8")) : {};
rmSync(profile, { recursive: true, force: true });
mkdirSync(profile, { recursive: true });
mkdirSync(out, { recursive: true });

const proc = spawn(
  chrome,
  [
    "--headless=new",
    `--remote-debugging-port=${PORT}`,
    `--user-data-dir=${profile}`,
    "--window-size=1477,1105",
    "--hide-scrollbars",
    "--disable-web-security",
    "--disable-extensions",
    "--disable-component-update",
    "--no-first-run",
    "about:blank",
  ],
  { stdio: "ignore" }
);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function json(path) {
  for (let i = 0; i < 60; i++) {
    try {
      return await (await fetch(`http://127.0.0.1:${PORT}${path}`)).json();
    } catch {
      await sleep(250);
    }
  }
  throw new Error("Chrome did not start");
}
function connect(wsUrl) {
  const ws = new WebSocket(wsUrl);
  let id = 0;
  const pending = new Map();
  ws.onmessage = (m) => {
    const d = JSON.parse(m.data);
    if (
      process.env.DEBUG_CDP &&
      (d.method === "Runtime.exceptionThrown" ||
        d.method === "Runtime.executionContextCreated" ||
        d.method === "Runtime.consoleAPICalled")
    )
      console.log(d.method, JSON.stringify(d.params).slice(0, 700));
    if (d.id && pending.has(d.id)) {
      const { res, rej } = pending.get(d.id);
      pending.delete(d.id);
      if (d.error) rej(new Error(JSON.stringify(d.error)));
      else res(d.result);
    }
  };
  const ready = new Promise((r) => (ws.onopen = r));
  return {
    ready,
    close: () => ws.close(),
    send: (method, params = {}) =>
      new Promise((res, rej) => {
        const i = ++id;
        pending.set(i, { res, rej });
        ws.send(JSON.stringify({ id: i, method, params }));
      }),
  };
}
const MOCK = {
  settings: {
    mode: "manual",
    ctx: CTX,
    marginMode: "preset",
    marginMib: 1024,
    ramMarginMode: "preset",
    ramMarginMib: 2048,
    unifiedOverride: null,
    cpuOnly: false,
    sidePanel: false,
    whatIf: WHATIF,
    whatIfRamMib: WHATIF ? 65536 : null,
    whatIfVramMib: WHATIF ? 24576 : null,
    moreDetails: false,
    hideNotices: !!process.env.PLAIN,
  },
  theme: "light",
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
  ...factsCache,
};
try {
  const page = (await json("/json/list")).find((t) => t.type === "page");
  const c = connect(page.webSocketDebuggerUrl);
  await c.ready;
  if (process.env.DEBUG_CDP) c.on = true;
  const ev = async (expression) =>
    (await c.send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true })).result.value;
  await c.send("Page.enable");
  await c.send("Runtime.enable");
  await c.send("Emulation.setDeviceMetricsOverride", {
    width: 1477,
    height: 1105,
    deviceScaleFactor: 4,
    mobile: false,
  });
  await c.send("Page.setBypassCSP", { enabled: true });
  const MOCK_API = `(() => {
    const store = (window.__ltStore = ${JSON.stringify(MOCK)});
    const pick = (k) => k == null ? { ...store } : typeof k === "string" ? { [k]: store[k] } : Array.isArray(k) ? Object.fromEntries(k.map((x) => [x, store[x]])) : Object.fromEntries(Object.entries(k).map(([x, d]) => [x, store[x] ?? d]));
    const GiB = 1024 ** 3;
    const noopEv = () => ({ addListener() {}, removeListener() {} });
    const connectors = [];
    const mkPort = (name) => { const msg = [], dis = []; return { name, onMessage: { addListener: (f) => msg.push(f) }, onDisconnect: { addListener: (f) => dis.push(f) }, _msg: msg, _dis: dis }; };
    const connect = ({ name } = {}) => {
      // A page-side port and a background-side port, joined: what one posts, the other receives.
      const a = mkPort(name), b = mkPort(name);
      a.postMessage = (m) => setTimeout(() => b._msg.forEach((f) => f(structuredClone(m), b)), 0);
      b.postMessage = (m) => setTimeout(() => a._msg.forEach((f) => f(structuredClone(m), a)), 0);
      a.disconnect = b.disconnect = () => {};
      b.sender = { url: location.href };
      setTimeout(() => connectors.forEach((f) => f(b)), 0);
      return a;
    };
    window.chrome = {
      storage: { local: { get: async (k) => pick(k), set: async (o) => { Object.assign(store, o); }, remove: async (k) => { delete store[k]; } }, sync: { get: async (k) => pick(k) }, onChanged: noopEv() },
      system: { memory: { getInfo: async () => ({ capacity: 31.9 * GiB, availableCapacity: 29 * GiB }) }, cpu: { getInfo: async () => ({ modelName: "AMD Ryzen 5 5600X 6-Core Processor", numOfProcessors: 12 }) } },
      runtime: { sendMessage: async () => null, getURL: (p) => p, getManifest: () => ({ version: "0.0.0" }), connect, onConnect: { addListener: (f) => connectors.push(f) }, onMessage: noopEv(), onStartup: noopEv(), onInstalled: noopEv() },
      action: { setPopup: async () => {} }, sidePanel: { setPanelBehavior: async () => {} },
    };
  })();`;
  await c.send("Page.addScriptToEvaluateOnNewDocument", { source: MOCK_API });
  await c.send("Page.navigate", { url: URL_ });
  for (let i = 0; i < 120 && !(await ev(`!!document.querySelector('div[class*="group/gguf"] button')`)); i++)
    await sleep(500);
  await sleep(1500);
  // Hugging Face's "Hardware compatibility" card, whole, and the first screen of the page, as they are at this moment.
  const block = async (name) => {
    await ev(`document.activeElement?.blur(); window.scrollTo(0, 0)`);
    const b = await ev(
      `(() => { const rows = [...document.querySelectorAll('div[class*="group/gguf"]')]; let e = rows[0]; while (!rows.every((r) => e.contains(r))) e = e.parentElement; const r = e.parentElement.getBoundingClientRect(); return { x: r.x, y: r.y, w: r.width, h: r.height }; })()`
    );
    const clip = { x: b.x, y: b.y, width: b.w, height: b.h, scale: 1 };
    writeFileSync(
      join(out, `${name}.png`),
      Buffer.from(
        (await c.send("Page.captureScreenshot", { format: "png", clip, captureBeyondViewport: true })).data,
        "base64"
      )
    );
    writeFileSync(
      join(out, `${name}.json`),
      JSON.stringify({ url: URL_, width: +clip.width.toFixed(1), height: +clip.height.toFixed(1) }, null, 1) + "\n"
    );
    writeFileSync(
      join(out, `${name.replace(NAME, NAME + "-page")}.png`),
      Buffer.from(
        (
          await c.send("Page.captureScreenshot", {
            format: "png",
            clip: { x: 0, y: 0, width: 1477, height: 1105, scale: 0.5 },
          })
        ).data,
        "base64"
      )
    );
    console.log("captured", name, clip.width, clip.height);
  };
  if (process.env.PLAIN) await block(`${NAME}-before`);
  const css = readFileSync(join(dist, "content.css"), "utf8");
  await ev(
    `(() => { const s = document.createElement("style"); s.textContent = ${JSON.stringify(css)}; document.head.append(s); })()`
  );
  // The page-side stand-in for the extension's service worker (it answers the content script's port), then the content script.
  await ev(readFileSync(join(dist, "background.js"), "utf8"));
  await ev(readFileSync(join(dist, "content.js"), "utf8"));
  for (let i = 0; i < 120 && !(await ev(`!!document.querySelector(".lt-toaster")`)); i++) await sleep(500);
  if (!(await ev(`!!document.querySelector(".lt-toaster")`))) {
    console.log(
      await ev(
        `[document.querySelectorAll('div[class*="group/gguf"]').length, document.querySelectorAll('div[class*="group/gguf"] button').length, [...document.querySelectorAll('[class*=gguf]')].slice(0,5).map(e=>e.tagName+"."+String(e.className).slice(0,80)).join(" ;; ")].join(" | ")`
      )
    );
    writeFileSync(
      join(out, "_debug.png"),
      Buffer.from((await c.send("Page.captureScreenshot", { format: "png" })).data, "base64")
    );
    throw new Error("toaster did not appear");
  }
  await sleep(1000);
  if (process.env.DEBUG_CDP)
    console.log(
      "FETCH",
      await ev(
        `fetch('https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/main/gemma-4-26B-A4B-it-UD-IQ2_M.gguf', {headers:{range:'bytes=0-1023'},credentials:'omit'}).then(r=>r.status+' '+r.headers.get('content-range')).catch(e=>'ERR '+e)`
      )
    );
  await ev(`document.querySelector(".lt-toaster").click()`);
  // The marks come all at once, when the last file is read: say how far it got if that does not happen.
  const barText = () => ev(`document.querySelector(".lt-bar")?.innerText`);
  let marked = false;
  for (let i = 0; i < 180 && !(marked = await ev(`document.querySelectorAll(".lt-mark").length > 5`)); i++) {
    if (process.env.DEBUG_CDP && i % 8 === 0) console.log("BAR", (Date.now() % 1e6) / 1000, await barText());
    await sleep(500);
  }
  if (!marked) throw new Error(`no marks after 90 s: ${await barText()}`);
  writeFileSync(
    factsFile,
    JSON.stringify(
      await ev(`Object.fromEntries(Object.entries(window.__ltStore).filter(([k]) => k.startsWith("facts:")))`)
    )
  );
  await sleep(2500);
  if (process.env.DEBUG_CDP)
    console.log(
      "STATE",
      await ev(
        `[document.querySelectorAll('.lt-mark').length, document.querySelector('.lt-bar')?.textContent, document.querySelector('.lt-warn')?.textContent].join(' | ')`
      )
    );
  await ev(`document.activeElement?.blur(); window.scrollTo(0, 0)`);
  if (process.env.PLAIN) await block(`${NAME}-after`);
  // The panel's parts, from the toaster line to the last row of quants.
  const parts = await ev(`(() => {
    const box = (e) => { const r = e.getBoundingClientRect(); return { x: r.x, y: r.y, w: r.width, h: r.height }; };
    const bar = document.querySelector(".lt-bar"), slider = document.querySelector('.lt-info input[type=range], input[type=range]');
    const chips = [...document.querySelectorAll('div[class*="group/gguf"] button')].filter((b) => b.querySelector(".lt-mark"));
    return { bar: box(bar), slider: slider && box(slider), chips: chips.map((b) => ({ text: b.innerText.replace(/\\s+/g, " ").trim(), mark: b.querySelector(".lt-mark").getAttribute("aria-label") ?? b.querySelector(".lt-mark").title, slices: b.querySelectorAll(".lt-mark svg g").length, ...box(b) })) };
  })()`);
  if (process.env.LIST) console.log(JSON.stringify(parts.chips.map((q) => [q.text, q.slices, q.mark])));
  const all = [parts.bar, ...parts.chips];
  const x0 = Math.min(...all.map((b) => b.x)) - 24,
    y0 = parts.bar.y - 16;
  const x1 = Math.max(...all.map((b) => b.x + b.w)) + 24,
    y1 = Math.max(...all.map((b) => b.y + b.h)) + 16;
  if (!process.env.LIST || process.env.SHOT) {
    const clip = { x: x0, y: y0 + (await ev("scrollY")), width: x1 - x0, height: y1 - y0, scale: 1 };
    writeFileSync(
      join(out, `${NAME}.png`),
      Buffer.from(
        (await c.send("Page.captureScreenshot", { format: "png", clip, captureBeyondViewport: true })).data,
        "base64"
      )
    );
    const rel = (b) =>
      b && { x: +(b.x - x0).toFixed(1), y: +(b.y - y0).toFixed(1), w: +b.w.toFixed(1), h: +b.h.toFixed(1) };
    writeFileSync(
      join(out, `${NAME}.json`),
      JSON.stringify(
        {
          url: URL_,
          ctx: CTX,
          scale: 4,
          width: +(x1 - x0).toFixed(1),
          height: +(y1 - y0).toFixed(1),
          slider: rel(parts.slider),
          chips: parts.chips.map((q) => ({ text: q.text, slices: q.slices, ...rel(q) })),
        },
        null,
        1
      ) + "\n"
    );
    console.log("captured", NAME);
    if (process.env.TIP) {
      await ev(
        `document.querySelector(".lt-info-more input").checked || document.querySelector(".lt-info-more input").click()`
      );
      await sleep(400);
      const at = await ev(
        `(() => { const b = [...document.querySelectorAll('div[class*="group/gguf"] button')].find((b) => b.innerText.replace(/\\s+/g, " ").trim().startsWith(${JSON.stringify(process.env.TIP + " ")})); const r = b.querySelector(".lt-mark").getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2]; })()`
      );
      await c.send("Input.dispatchMouseEvent", { type: "mouseMoved", x: at[0] - 40, y: at[1] + 12 });
      await sleep(150);
      await c.send("Input.dispatchMouseEvent", { type: "mouseMoved", x: at[0], y: at[1] });
      await sleep(700);
      const tip = await ev(
        `(() => { const e = document.querySelector(".lt-tip"); if (!e) return null; const r = e.getBoundingClientRect(); return { text: e.innerText, x: r.x, y: r.y, w: r.width, h: r.height }; })()`
      );
      if (!tip?.w) throw new Error("the breakdown did not open");
      writeFileSync(
        join(out, `${NAME}-tip.png`),
        Buffer.from(
          (await c.send("Page.captureScreenshot", { format: "png", clip, captureBeyondViewport: false })).data,
          "base64"
        )
      );
      writeFileSync(
        join(out, `${NAME}-tip.json`),
        JSON.stringify(
          {
            width: +(x1 - x0).toFixed(1),
            height: +(y1 - y0).toFixed(1),
            quant: process.env.TIP,
            tip: { ...rel(tip), text: tip.text },
          },
          null,
          1
        ) + "\n"
      );
      console.log("captured", `${NAME}-tip`);
    }
    if (process.env.PAGE) {
      const [w, h] = [1100, 760]; // the narrowest page that still has the model card and the panel side by side
      await c.send("Emulation.setDeviceMetricsOverride", { width: w, height: h, deviceScaleFactor: 2, mobile: false });
      await sleep(1500);
      writeFileSync(
        join(out, `${NAME}-page.png`),
        Buffer.from((await c.send("Page.captureScreenshot", { format: "png" })).data, "base64")
      );
      console.log("captured", `${NAME}-page`);
    }
  }
  c.close();
} finally {
  // Remove the profile once Chrome has let go of it: the extensions Chrome installs there bring test files that `npm test` would pick up.
  const exited = new Promise((res) => proc.once("exit", res));
  proc.kill();
  await exited;
  rmSync(profile, { recursive: true, force: true, maxRetries: 20, retryDelay: 250 });
}
