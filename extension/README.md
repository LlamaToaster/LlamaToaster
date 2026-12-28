<p align="center">
  <a href="https://chromewebstore.google.com/detail/llamatoaster/lmgiomdgkifkclhigbnagcafibbegjmg"><img src="store/media/readme-header.png" alt="The LlamaToaster popup: fit check mode and context size" width="560"></a>
</p>

<p align="center">
  <a href="https://chromewebstore.google.com/detail/llamatoaster/lmgiomdgkifkclhigbnagcafibbegjmg"><img src="https://img.shields.io/badge/Chrome%20Web%20Store-Chrome%2C%20Edge%2C%20Brave-4285F4" alt="Install from the Chrome Web Store: Chrome, Edge, Brave"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://github.com/LlamaToaster/LlamaToaster/blob/main/DONATE.md"><img src="https://img.shields.io/badge/support-the%20project-C2410C" alt="Support the project"></a>
</p>

# LlamaToaster browser extension

Part of [LlamaToaster](../README.md). To measure real speed on your machine, see the [web app & worker](../app/README.md).

A browser extension that answers **"will this local model run on my machine?"** on Hugging Face model pages, before you download anything: how many layers fit in VRAM, what goes to RAM, and what context you can afford. It uses the LlamaToaster web app's own fit logic and marks (the repository's [`shared/`](../shared)), so the extension and the Models page give the same answer for the same file.

https://github.com/user-attachments/assets/7f0d5680-284f-4be6-88f5-9a000e5706ce

Works in Chromium browsers (Chrome, Edge, Brave) and in [Firefox](#firefox) 140 or newer on a computer. It runs only on `https://huggingface.co/*`, has no server and sends nothing anywhere: see the [privacy policy](store/PRIVACY_POLICY.md).

**Try it before installing:** the [demo](https://huggingface.co/spaces/evgen105/LlamaToaster-FitCalculator) on Hugging Face Spaces runs the same check as a web page, in any browser: search for a model or paste a Hugging Face GGUF repository, and set whatever about your machine the browser can't read. Its source is [`web/`](web).

## What you get

### On Hugging Face model pages

The "Hardware compatibility" heading above the GGUF quants becomes **"Will it fit? Click the toaster to check."** in Hugging Face's own style, with the toaster icon next to it.

- Three modes, set with the knob in the popup: **Manual** (default) reads nothing until you click the toaster, **Auto** checks every GGUF page as it opens, and **Off** leaves Hugging Face pages alone (no toaster, no marks, nothing read).
- In Manual mode, a repo you checked before shows its marks again when you reload the page, straight from the cache: nothing is downloaded, and files not read yet wait for the toaster.
- While the headers are read, the line says how far it is ("Toasting… read 2 of 26 quants"). When done it reads "Checked for this machine. Click to check again." If Hugging Face's rate limit stops the reads, the line says so and how long to wait ("Hugging Face rate limit hit. Try again in about 5 min.").
- Under it: what the model is (`Dense` or `MoE`, layer count, **max context**, from the header) and a **context slider** on the page. It is the same setting as the popup's slider; moving either moves the other, and every chip is re-marked at once. A **More details** checkbox (the same setting as the popup's) turns the hover text from a one-line headline into every figure of the fit.
- Each quant chip gets a **bread mark** in place of Hugging Face's icon. Hover it for the verdict (Full GPU offload, Partial GPU offload, Fits in memory, Not enough memory). With **More details** on, a table follows: layers and experts on the GPU and in RAM, then the memory in GB, split into weights, KV cache, compute buffer and other buffers, with each device's total used against its limit. On unified memory, or with no GPU, it is one Memory column. Notes under Model and Context name what the fit also counts: an MTP head the file keeps, an engram (a lookup table read row by row: the fit counts the rows one batch needs, and an integrated GPU loads the table whole unless llama.cpp runs with `--lazy-mode on`), and a warning when the model needs a separate n-gram table, with the ones the repo has. MTP heads and DFlash, DSpark and EAGLE3 drafts are not models: they get Hugging Face-style badges instead of a mark. Where Hugging Face shows no badge, the file's own header tells what it is, not its name: an n-gram (engram) table in a file of its own (N-GRAM), an MTP head, a draft, a LoRA adapter, a control vector, a vision or audio projector, an importance matrix, or a part of a model split by layer (PART). The other way round, a whole model with "MTP" or "imatrix" in its name is still checked. A file the fit can't size (an architecture llama.cpp doesn't know, or a GGUF written for another engine) says "Not supported by LlamaToaster/llama.cpp"; the exact cause goes to the browser console.
- **A memory notice** under the quant list says how far to trust the marks, in one of three colours: green when the memory used for the fit is free right now, yellow when only part of it is (or when free VRAM can't be read, so the whole card counts as free), red when no safety margin is kept. It stays hidden until the memory has been read. **Hide** on the notice, or "Hide memory notices" in the popup, turns it off.

### The marks

The scale depends on the machine, and the context is the one you picked in the popup. A mark never asks whether the model's maximum context would also fit.

A GPU with its own VRAM is graded 0 to 4:

| Grade | Meaning |
|---|---|
| 4 | All layers on the GPU (golden toast) |
| 3 | All layers on the GPU, MoE experts in RAM (MoE models only) |
| 2 | Partial offload: half the layers or more on the GPU |
| 1 | Partial offload: under half the layers on the GPU |
| 0 | Not enough memory (a burnt slice with a cross) |

Fast unified memory (Apple silicon, Strix Halo, GB10) has three grades (four where the GPU loads n-gram tables whole), because the GPU can take most of the one pool: a split never leaves less than half the layers on it, and "experts in RAM" is not a separate case. Its marks are their own, so you can tell the machine class at a glance.

| Mark | Meaning |
|---|---|
| Golden toast over slice 2 | All layers on the GPU |
| Slice 2 alone | Partial offload: some layers on the CPU |
| Pale slice 1 alone | Fits, but not the whole n-gram table (models with n-gram tables only; not on a Mac): run it with `--lazy-mode on` |
| Burnt slice with a cross | Not enough memory |

An integrated GPU on ordinary DDR (Intel, Radeon 780M, Snapdragon X) barely helps decoding, so placement is not graded: one golden slice means it fits, a pale slice that it fits without the whole n-gram table (`--lazy-mode on`), a cross means it does not. With no GPU, one slice 3 means it fits in RAM, a cross means it does not. A model that has not been checked yet gets a faint outline with a question mark. The popup has a **What the marks mean** legend that shows the scale of the machine in use.

![Quant chips with their marks](store/media/screenshot-2-marks.png)

### The popup

Click the toolbar button. The **Side panel** button docks the same page in Chrome's side panel (the toolbar button then opens the panel); **Hide sidebar** undoes it. The header's theme button switches between night (default) and day.

- **Fit check**: the **Off / Manual / Auto** knob (click it to turn one stop, or click a word; hover a word for what it does), the context slider (1k to 10M tokens, capped at each model's maximum), and **More details**.
- **This machine**:
  - CPU and thread count; RAM free and total, with its **type and speed** (e.g. `DDR4-3733`) when the local helper reports them.
  - GPU name and VRAM size, with **Auto / Manual** under it, remembered per card. Auto names the source it uses (see [What a browser can't see](#what-a-browser-cant-see)); Manual uses the size you type over every source, live ones included. Switching back loses nothing. Then the **memory type**: Auto (shows what it detected), Dedicated VRAM, Unified (shared memory), or CPU only. On unified memory one Memory bar shows the whole RAM, with the part the GPU can use striped, and one Keep free lever.
  - **VRAM** (free of total) and a bar for RAM and for VRAM. On unified memory the row is called **Memory** and its one bar covers all of RAM. With the local helper, the bars split into the apps holding the memory: an app's processes together, helper processes under the app's own name ("Brave Browser Helper (Renderer)" counts as Brave Browser).
  - **Keep free**: a lever under each bar sets how much memory the model must leave alone. The line under the bar shows both sides, what the model may **use** and what is **kept free**, and ticks mark every eighth of the bar. Any amount from 0 to everything usable, in 0.1 GB steps, with a pull onto the presets (RAM 0 / 2 / 4 / 6 / 8 GB, VRAM 0 / 0.5 / 1 / 1.5 / 2 GB), every whole GB, and **in use now**: what all apps hold when a check starts, captured once so the marks don't move afterwards.
  - **What if I had more?** replaces the bars with sliders for an imagined RAM and VRAM size, so you can see which quants a bigger machine would run.
  - Without the local helper the browser cannot see what other apps use, so the whole card counts as free. The memory notice on the Hugging Face page says so, and the popup shows the helper install command (**See free VRAM live**, beside the legend).
- **What the marks mean**: the legend.
- **Hide memory notices**: a checkbox that turns the memory notice on Hugging Face pages off (and back on).
- A footer note says these are estimates from the model file, and that the LlamaToaster app, coming soon, will measure speed and memory on your machine.

![The popup, "This machine" panel](store/media/screenshot-4-machine.png)

## How it sizes a model

1. It lists the repo's files and matches each chip to its `.gguf`. For a split model, that is shard 1 plus every other part. When a repo keeps the last part once for all its quants, as an n-gram table in a folder of its own (`ngram/`), that table is a separate file to get: the quant's note names it (or says how many there are, and their sizes), and its own chip gets an "N-GRAM" badge instead of a mark.
2. It reads only the GGUF header (metadata and tensor list) with HTTP range requests, **2 MB per request**, and stops where the header ends. That is about 6 MB for a typical file and never touches the weights. Headers are cached in `chrome.storage.local`, so a page you open again shows its marks straight away.
3. It runs the same code as the app, the repository's [`shared/`](../shared): `shared/gguf.ts` parses the header, `shared/fitSimulate.ts` places the model the way `llama-fit-params` does (output layer and blocks onto the GPU, MoE experts moved to the CPU first), `shared/fitLevel.ts` picks the level and `shared/fitGrade.ts` the bread grade.

The KV cache is sized as **f16**, and the context is capped at the model's own maximum (the header's `context_length`). Requests carry your Hugging Face cookies, so gated repositories you can open are readable too.

## What a browser can't see

- **Free VRAM.** No browser API reports how much VRAM is free. The card's total is read automatically from WebGPU's memory heaps when Chrome's "WebGPU Developer Features" flag is on (`chrome://flags` or `brave://flags`). The order is: the local helper's measured total, then that browser reading, then the GPU your Hugging Face hardware settings list (read when you are signed in to Hugging Face and open one of its pages), then a size you type. That is the order in **Auto**; in **Manual** the typed size wins. Every size is remembered per GPU, so it is still there when its source is gone. While the size is still unknown, hovering the field shows three ways to get it: install the local helper, turn on the flag, or pick your hardware on Hugging Face (the size is read the next time you open a Hugging Face page). The free figure comes only from the optional local helper (see below). Without it, "available" is the whole card.
- **Unified memory** is detected from the GPU name: Apple, Intel iGPU, Radeon integrated graphics (Strix Halo included), NVIDIA GB10. Override the memory type in the popup.
- **How much of a Mac's memory the GPU may use.** On Apple silicon, Metal caps the GPU's working set (`recommendedMaxWorkingSetSize`) below the installed RAM, and Apple publishes no formula. The extension estimates it from the RAM size and the macOS version, fitted to community measurements and one M1 Pro: before macOS 26 about 2/3 of RAM under 36 GB and 3/4 from 36 GB up; on macOS 26 and later about 74% up to 24 GB, 78% for 32 to 48 GB and 81% from 64 GB. A browser can't see the macOS version, so it uses the older, smaller shares and the popup says the figure is an estimate (hover **GPU can use** in the legend). With the local helper, the limit is read from Metal itself (or from the `iogpu.wired_limit_mb` setting when it is set), and only the macOS version is used when neither is available. To raise the limit: `sudo sysctl iogpu.wired_limit_mb=N`.

## Firefox

The Firefox build has the same code and the same marks. Firefox tells an extension less about the machine, so the [local helper](#measured-vram-through-the-local-helper) matters more there:

- **RAM**: Firefox gives no figure at all. With the helper it is read as in Chrome; without it, the size comes from your Hugging Face hardware settings (the RAM picked with your processor, or your Mac's memory, when you are signed in), or you type it in the popup; a typed size wins. All of it counts as free.
- **GPU**: Firefox replaces the card's name with a stand-in of its class (an RTX 3070 reads as "GeForce GTX 980, or similar"). The extension shows only what that does tell, e.g. "NVIDIA graphics card". The helper reads the real name and size; without it, type the VRAM size, or pick the card in your Hugging Face hardware settings (used when it is the only GPU of that maker on the list, or the primary one). Some integrated GPUs can't be told from cards this way: set the memory type in the popup if it is wrong.
- **CPU**: only the thread count.
- The page docks in Firefox's **sidebar** instead of the side panel.

Marks stay off until both sizes are known. It is not on addons.mozilla.org yet: build it with `npm run build:firefox`, open `about:debugging#/runtime/this-firefox`, click **Load Temporary Add-on** and pick `dist-firefox/manifest.json` (Firefox drops it when it closes). If the helper was installed before it knew Firefox, run its install command again.

## Measured VRAM through the local helper

Chrome reads VRAM internally, and with the "WebGPU Developer Features" flag it gives the card's total (see above) but not what other apps use. The optional standalone helper in [`helper/`](helper) registers a read-only Chrome native-messaging host (`com.llamatoaster.vram`) on your machine: completely offline, no account, no background service, no admin rights. The browser starts it on demand over `stdio` whenever the extension asks and stops it when idle. (If you also use the LlamaToaster worker, its installer and updater register the same helper automatically: `app/worker/chrome-host/` is a copy that `npm run sync-chrome-host` refreshes and a test keeps identical.)

**Windows (PowerShell):**

```powershell
irm https://llamatoaster.com/helper.ps1 | iex
```

**macOS / Linux (Terminal, requires Node.js):**

```sh
curl -fsSL https://llamatoaster.com/helper.sh | sh
```

Both short URLs are 302 redirects to [`helper/install.ps1`](helper/install.ps1) and [`helper/install.sh`](helper/install.sh) on `raw.githubusercontent.com` (which also work directly).

| OS | Source | GPUs |
|---|---|---|
| Windows | DXGI (total per adapter) + `GPU Adapter Memory` counters (live usage, all processes) | Intel, AMD, NVIDIA, Qualcomm, any WDDM GPU |
| Linux | DRM sysfs (`mem_info_vram_*`, xe tile VRAM, i915 `lmem_*`), `nvidia-smi` | AMD, Intel Arc, NVIDIA |
| macOS | `sysctl hw.memsize` + `vm_stat`; the Metal working-set limit, else `iogpu.wired_limit_mb`; `sw_vers` for the estimate | Apple silicon (unified) |

Only the extension's ID may call the host. The same host reports the installed RAM's type and speed (Windows: `Win32_PhysicalMemory`; macOS: `system_profiler`; Linux: `dmidecode`, which usually needs root, so Linux shows no type) and the apps using the most memory, shown in the popup's bars and never stored: the GPU memory each app holds where the driver names processes (Windows, and NVIDIA on Linux), and the RAM each app holds (Windows: private working set, as in Task Manager; macOS: memory footprint, as in Activity Monitor, read with `top`; Linux: resident size). With it, the popup marks VRAM as **measured**, and "free" is the total minus what every app on that GPU uses right now. Integrated GPUs (512 MB carve-out or less) are treated as unified memory. Without the helper, everything falls back to the estimate, and the popup shows the terminal command to install it. See [`helper/README.md`](helper/README.md) for uninstall instructions.

## Install

Install it from the [Chrome Web Store](https://chromewebstore.google.com/detail/llamatoaster/lmgiomdgkifkclhigbnagcafibbegjmg); Edge and Brave can install from the same page.

To build it yourself instead, load it unpacked:

```bash
cd extension
npm install
npm run build      # -> dist/
```

Open `chrome://extensions`, turn on Developer mode, click **Load unpacked**, and pick `dist/`. To pick up a rebuild, click the reload icon on the extension's card.

The unpacked build carries a `key` in `manifest.json`, which fixes its ID so the native-messaging host accepts it. The local helper (and the LlamaToaster worker, which registers the same helper) accepts both this ID and the Web Store build's.

## Develop

From `extension/`:

```bash
npm run watch        # rebuild on change
npm run typecheck
npm test             # vitest
npm run package      # Web Store zip -> store/build/llamatoaster-chromium-<version>.zip
npm run build:firefox    # -> dist-firefox/
npm run package:firefox  # addons.mozilla.org zip -> store/build/llamatoaster-firefox-<version>.zip
npm run package:source   # its source, for the reviewers -> store/build/llamatoaster-<version>-source.zip
npm run build:web    # the Space's page -> dist-web/ (serve:web to try it locally)
```

- The fit logic is in the repository's `shared/`, edited in one place for the app and the extension. A change there runs both test suites (the app's from the repository root, this one from here).
- The **Extension** workflow runs typecheck, tests, `npm run package`, `npm run package:firefox` and `npm run build:web` on every push and pull request.
- What the content script reads from Hugging Face's page (the repo, the quant chips, their badges and sizes) is in `src/hfPage.ts`. Its tests run on saved copies of the page's "Hardware compatibility" box in `src/__fixtures__/hf-pages/`; `npm run capture-hf-pages` saves them again from huggingface.co, so a failing test there means Hugging Face changed its markup.
- `manifest.json` is Chrome's; `build.mjs --firefox` makes Firefox's from it. Differences at run time go through `src/platform.ts`.
- `npm run package` builds the store package: no `key`, no source maps, forward-slash paths, and a check that every file the manifest and pages refer to is in the zip.

### Release

Bump `version` in `manifest.json` on `main`, then tag it `extension-v<version>` and push the tag. The **Release extension** workflow checks that the two match, builds, and attaches the Chrome, Firefox and source zips to a GitHub release; with an `HF_TOKEN` secret it also updates the demo Space. Submitting to the stores stays a manual step: [`store/LISTING.md`](store/LISTING.md), [`store/AMO.md`](store/AMO.md).

### Rebuilding the Firefox package (for add-on reviewers)

The code is TypeScript, bundled with esbuild and not minified. Any OS with Node.js 22 or newer ([nodejs.org](https://nodejs.org)) and its npm will do; nothing else has to be installed.

The source zip holds `extension/` and `shared/` as they sit in the repository (the build imports the fit logic from `../shared`). From the unpacked zip:

```bash
cd extension
npm ci
npm run package:firefox
```

The add-on's files are then in `store/build/llamatoaster-firefox-<version>.zip`, the same as in the uploaded package. `package-lock.json` pins every version, and no dependency's code ends up in the add-on except the fonts (`@fontsource/*`, SIL Open Font License).

## Firefox Add-ons

[`store/AMO.md`](store/AMO.md): the text, images and answers for addons.mozilla.org.

## Chrome Web Store

Everything for the submission is in [`store/`](store):

- [LISTING.md](store/LISTING.md): store text, permission justifications, data-usage answers, reviewer notes, and the extension-ID steps (the store assigns its own ID, so the native-messaging host has to learn it).
- [PRIVACY_POLICY.md](store/PRIVACY_POLICY.md): the privacy policy.
- `media/`: icon, screenshots and promo tiles. The screenshots are real captures (`media/source/`) laid out by `node store/make-media.mjs` (needs `npm run build` for the fonts and a local Chrome). `media/archive-0.3.2/` keeps the previous set.

## Support the project

The extension is free. If it helped you, you can
[chip in by card, PayPal or crypto](https://github.com/LlamaToaster/LlamaToaster/blob/main/DONATE.md).

## License

MIT, see [LICENSE](LICENSE).
