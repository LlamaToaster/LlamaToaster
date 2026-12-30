# Firefox Add-ons submission: LlamaToaster

Text and answers to paste at [addons.mozilla.org](https://addons.mozilla.org/developers/addon/submit/) (AMO), in the order the form asks. The Chrome Web Store has its own file, [LISTING.md](LISTING.md).

## 1. Files

```bash
npm run package:firefox   # the add-on  -> store/build/llamatoaster-firefox-<version>.zip
npm run package:source    # its source  -> store/build/llamatoaster-<version>-source.zip
```

Make both from the same commit: every version needs its matching source, because the code is bundled.

## 2. Upload

1. **How to distribute this version:** On this site.
2. **Upload** `llamatoaster-firefox-<version>.zip`. The validator should show no errors. The warnings are explained in the notes for reviewers below.
3. **Compatible platforms:** Firefox for desktop only. Untick **Firefox for Android**: the phone layout was never tested, and there is no local helper there.
4. **Do you need to submit your source code?** Yes: upload `llamatoaster-<version>-source.zip`.

The add-on's ID, `extension@llamatoaster.com`, is fixed from the first upload on. The local helper lets in exactly this ID.

## 3. Describe the add-on

**Name:** `LlamaToaster`  **Add-on URL:** `llamatoaster`

**Summary** (limit 250 characters):

```
Will this local AI model run on your computer? Marks every GGUF quant on Hugging Face model pages: fits on the GPU, partly in RAM, or not enough memory. Know before you download tens of gigabytes.
```

**Description** (Markdown):

```
**Will this local AI model actually run on your computer?** Find out on the Hugging Face model page, before you download a single gigabyte.

- Every GGUF quant gets a fit mark: all on the GPU, partial offload, or not enough memory
- See how many layers fit in your VRAM and how much goes to RAM, MoE experts included
- Move the context slider and every mark updates at once
- Reads only a few megabytes per quant. No account, no tracking

**How to use it**

1. Open the popup and enter your RAM and VRAM sizes. Firefox doesn't tell add-ons either. You can skip this if you are signed in to Hugging Face and have picked your hardware in its settings, or if you install the optional local helper.
2. Open a GGUF model page and click the toaster.
3. Hover a mark for the verdict. Tick **More details** to see where the memory goes: layers and experts on the GPU and in RAM, weights, KV cache and buffers.

**How it works**

LlamaToaster reads only the model file's header, never the model itself, and places it on your GPU and RAM the way llama.cpp's own fit logic does, including the KV cache for your context and MoE layouts. For a model with an n-gram (engram) table on an integrated GPU or other shared memory (not a Mac), it also says when the model fits only if llama.cpp runs with `--lazy-mode on`.

We compared it with llama.cpp's own llama-fit-params on 2,602 GGUF files from about 100 model families, at three context lengths on five machines: the median memory error is 0.18%. A few models are further off.

**Settings**

- **Off, Manual or Auto:** in Manual (the default) nothing is read until you click the toaster. Auto checks every model page as it opens.
- **Keep free:** choose how much memory to leave for other apps.
- **What if I had more?** Slide an imagined RAM and VRAM size to see what a bigger machine would run.
- **Sidebar:** dock the popup next to the page.

**Optional local helper**

Without it, all of your memory counts as free. The helper is a small open-source program you install yourself with one terminal command, shown in the popup. It works offline and only reads: the exact GPU, free VRAM and RAM, and which apps hold the memory. The add-on works without it.

**What it sends**

Nothing to us: there is no server, no analytics and no tracking. On a model page it asks huggingface.co for the list of the model's files and the first few megabytes of each, with your Hugging Face cookies, so gated models you can open work too. It runs only on huggingface.co.

Open source (MIT): [github.com/LlamaToaster/LlamaToaster/tree/main/extension](https://github.com/LlamaToaster/LlamaToaster/tree/main/extension)

LlamaToaster is an independent project, not affiliated with Hugging Face.
```

| Field | Answer |
|---|---|
| Experimental | No |
| Requires payment, non-free services or additional hardware | No |
| Category | Other. None of the rest fits, and Mozilla advises against adding a second one for reach |
| Support website | `https://github.com/LlamaToaster/LlamaToaster/issues` |
| Support email | Optional and public. Leave it empty or use a project address, not a personal one |
| Homepage (Edit Product Page, later) | `https://llamatoaster.com` |
| License | MIT |
| Privacy policy | Tick it and paste the text of [PRIVACY_POLICY.md](PRIVACY_POLICY.md) |

**Notes for reviewers:**

```
No login is needed to test.
1. Open the popup and type a RAM size (e.g. 32) and a VRAM size (e.g. 8).
2. Open https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF and click the toaster above the list of quants on the right.
3. After some seconds each quant shows a bread-slice mark. Hover one for the verdict.

SOURCE: TypeScript bundled with esbuild, not minified. The zip holds two folders: extension/ (the add-on) and shared/ (fit logic the build imports). Node.js 22 or newer: "cd extension", "npm ci", then "npm run package:firefox". The result is extension/store/build/llamatoaster-firefox-<version>.zip. See extension/README.md, "Rebuilding the Firefox package". The same code is public at https://github.com/LlamaToaster/LlamaToaster/tree/main/extension.

DATA: "none" is declared. The add-on has no server. Its only requests go to huggingface.co and its file hosts (*.hf.co), for the model page the user has open: the repository's file list, and the first megabytes of its .gguf files. If the user is signed in and has set their hardware on Hugging Face, the memory sizes are read from the open page's own data; no request is made for that and nothing is sent.

NATIVE MESSAGING is optional. The host com.llamatoaster.vram is an open-source, offline, read-only program (folder extension/helper/ of the source) that the user installs with a command shown in the popup. The add-on never downloads or starts an installer. It sends the host only which readings it wants, and gets memory figures and the names of the apps using the most memory, shown in the popup and never sent anywhere.

VALIDATOR WARNINGS
- system.memory, system.cpu and sidePanel are Chrome's: the same code runs in both browsers. They are not used in Firefox (src/platform.ts, and readRam/readCpu in src/hardware.ts, which fall back when they are missing).
- No innerHTML: the popup, the side panel and the content script build their DOM with createElement, createElementNS and textContent (shared/markup.ts). The extension pages also run under require-trusted-types-for 'script' with no policy, so any markup sink throws.
- The Android warning: the add-on is offered for desktop only.
```

## 4. Images

1280×800, uploaded after the submission under **Edit Product Page → Images**, in this order. Icon: `media/icon-128.png`.

| File | Caption |
|---|---|
| `media/screenshot-1-hf-page.png` | The marks on a Hugging Face model page, with the context slider above them |
| `media/screenshot-2-marks.png` | What each mark means, from fully on the GPU to not enough memory |
| `media/screenshot-3-breakdown.png` | Hover a mark: layers, experts and every GiB, on the GPU and in RAM |
| `media/firefox-4-machine.png` | The popup, with free memory read by the optional local helper |
| `media/screenshot-5-context.png` | The same quants at a short and at a long context |

`firefox-4-machine.png` replaces the Chrome store's fourth image: Firefox has a sidebar and doesn't name the processor.

## 5. Before each upload

- [ ] The version is new: AMO rejects a repeat.
- [ ] `npm test`, then both packages from the same commit on `main`.
- [ ] `npx addons-linter store/build/llamatoaster-firefox-<version>.zip` shows no errors.
- [ ] If the add-on starts to send anything new, change `data_collection_permissions` in `build.mjs`, the notes above and the privacy policy first.
