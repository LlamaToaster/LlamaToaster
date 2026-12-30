# Chrome Web Store submission: LlamaToaster

Ready-to-paste text for the Developer Dashboard ([chrome.google.com/webstore/devconsole](https://chrome.google.com/webstore/devconsole)). Microsoft Edge Add-ons accepts the same package and text.

Live listing: <https://chromewebstore.google.com/detail/llamatoaster/lmgiomdgkifkclhigbnagcafibbegjmg>. The text below is the text for the dashboard: paste a change in the dashboard whenever it changes here, since editing this file does not update the store.

Package: `npm run package` → `store/build/llamatoaster-chromium-<version>.zip`.
Images: `store/media/` (regenerate with `node store/make-media.mjs`).

---

## 1. Store listing

**Name** (from the manifest; keep as is): `LlamaToaster`

**Summary** (taken from the manifest `description`; limit 132 characters, this one is 130):

```
Checks GGUF model files on Hugging Face against your rig and context. Know which quant fits before you download tens of gigabytes.
```

**Category:** Productivity → Tools (a general-audience category; Developer Tools undersells it). If the dashboard lists categories differently, pick "Tools".  **Language:** English

**Detailed description:**

```
Will this local AI model actually run on your computer? Find out on the Hugging Face model page, before you download a single gigabyte.

• Every GGUF quant gets a fit mark: all on the GPU, partial offload, or not enough memory
• See how many layers fit in your VRAM and how much goes to RAM, MoE experts included
• Move the context slider and every mark updates at once
• Reads only a few megabytes per quant. No account, no tracking

Stop downloading 20 GB to find out it crashes with out-of-memory, or quietly slows down because part of the model spilled from VRAM into RAM.

▶ THE MARKS, FROM BEST TO WORST
• All layers on the GPU
• All layers on the GPU, with the MoE experts in RAM
• Partial offload: half or more of the layers on the GPU
• Partial offload: under half of the layers on the GPU
• Not enough memory

Open a model page, click the toaster, and hover a mark for the verdict. Tick More details to see where the memory goes: layers and MoE experts on the GPU and in RAM, then weights, KV cache and buffers, each against your VRAM and RAM limits.

▶ HOW IT WORKS
LlamaToaster reads only the model's own header (a few megabytes per quant, with small HTTP range requests; never the model itself) and places it on your GPU and RAM the way llama.cpp's own fit logic does, including the KV cache for your chosen context and MoE layouts. For a model with an n-gram (engram) table on an integrated GPU or other shared memory (not a Mac), it also says when the model fits only if llama.cpp runs with --lazy-mode on. It covers the architectures llama.cpp supports and works with Windows, macOS and Linux machines.

▶ HOW ACCURATE IS IT
We compared it with llama.cpp's own llama-fit-params on 2,602 GGUF files from about 100 model families, at three context lengths on five machines: the median memory error is 0.18%. A few models are further off. Measured speed and memory on your own hardware will come from the LlamaToaster app (coming soon, llamatoaster.com).

▶ THIS MACHINE
The popup shows your CPU, RAM (with type and speed when known) and GPU. Choose how much memory to keep free, or use what your apps hold right now. Override the VRAM size or the memory type (dedicated, unified, CPU only) if the detection is wrong. On a Mac with Apple silicon, one Memory bar shows all of RAM and the part the GPU can use.

▶ WHAT IF I HAD MORE?
Slide an imagined RAM and VRAM size to see which quants a bigger machine would run.

▶ HOW FAR TO TRUST THE MARKS
A notice under the quant list says whether the memory used for the fit is free right now, and warns when no safety margin is kept or free VRAM can't be read. You can hide it.

▶ MEASURED VRAM (OPTIONAL)
Browsers cannot report free VRAM. Chromium browsers with the "WebGPU Developer Features" flag turned on report the card's total automatically. If you install the optional local helper from the popup (one terminal command, open source, offline, no account or background service), the extension reads the real figure locally (AMD, Intel, NVIDIA and Apple silicon): free VRAM, the apps holding the memory, and on a Mac the limit Metal gives the GPU. Without it, the popup uses the size the browser, your Hugging Face hardware settings or you give it, and the whole card counts as free.

▶ OFF, MANUAL OR AUTO
A knob in the popup sets the mode. Manual: nothing is read until you click the toaster, and a page you checked before shows its marks again when you reload it. Auto: every model page is checked as it opens. Off: Hugging Face pages are left alone. You can dock the popup as a side panel.

▶ PRIVATE BY DESIGN
No account, no analytics, no tracking, no servers of ours. Everything runs in your browser and your settings stay on your device. The extension only runs on huggingface.co.

Open source (MIT): github.com/LlamaToaster/LlamaToaster/tree/main/extension
```

**Official URL / Homepage URL:** `https://llamatoaster.com` (or the GitHub repository if you prefer)
**Support URL:** `https://github.com/LlamaToaster/LlamaToaster/issues`
**Privacy policy URL:** needs a public address. Simplest: push `store/PRIVACY_POLICY.md` to GitHub and use
`https://github.com/LlamaToaster/LlamaToaster/blob/main/extension/store/PRIVACY_POLICY.md`
(or publish the same text on llamatoaster.com).

## 2. Images (Store listing tab)

| Slot | File | Size |
|---|---|---|
| Store icon | `media/icon-128.png` | 128×128 |
| Screenshots (1–5) | `media/screenshot-1-hf-page.png` … `screenshot-5-context.png` | 1280×800 |
| Small promo tile (required) | `media/promo-small-440x280.png` | 440×280 |
| Marquee promo tile (optional) | `media/promo-marquee-1400x560.png` | 1400×560 |

Screenshot order and what each shows: 1 the model page of `unsloth/gemma-4-12b-it-GGUF` with its GGUF panel enlarged on top; 2 the whole list of quants and what each mark means; 3 the breakdown that opens on a mark (`unsloth/gemma-4-26B-A4B-it-GGUF`, `UD-Q4_K_M`: layers, experts, GiB); 4 the whole popup (free VRAM measured by the local helper); 5 the same quants at 8k and at 128k tokens. The store takes five screenshots at most, so three more are kept as spares: `media/spare-before-after.png` (the same Hugging Face card without the extension and with it), `media/spare-whatif.png` ("What if I had more?") and `media/spare-privacy.png`.

The store shows screenshots at about half their size, so each slide has one headline and whole pieces of the real interface at 1.2 to 1.6 times their size. Regenerate everything with `npm run build && node store/make-media.mjs`; the Hugging Face captures come from `node store/capture-hf.mjs` (see its first lines). The images used up to version 0.3.2 are kept in `media/archive-0.3.2/`.

## 3. Privacy practices tab

**Single purpose:**

```
Show, on Hugging Face GGUF model pages, whether each quantized model fits the memory (RAM and VRAM) of the user's computer.
```

**Permission justifications:**

| Permission | Justification to paste |
|---|---|
| `storage` | Saves the user's settings (mode, context size, memory to keep free) and caches the model file facts read from GGUF headers so a page opened again shows its marks immediately. |
| `system.memory` | Reads the computer's total and available RAM, which is compared with the memory a model needs. |
| `system.cpu` | Reads the CPU model name and thread count, shown in the popup. |
| `nativeMessaging` | Optional. Lets the extension talk to the standalone local helper (`com.llamatoaster.vram`, in `extension/helper/` of the LlamaToaster repository), which reads the GPU's real VRAM total and usage, the Metal limit on a Mac, the installed RAM's type and speed, and which apps hold the most memory (shown in the popup, never stored). Browsers do not expose VRAM to extensions. The helper only answers this extension's ID, is read-only and offline, and the extension works without it. |
| `sidePanel` | Lets the user dock the popup as Chrome's side panel (the "Side panel" button). |
| Host permissions `https://huggingface.co/*`, `https://*.huggingface.co/*`, `https://*.hf.co/*` | Reads a model repository's file list and the first part of each `.gguf` file (the header) with HTTP range requests. File downloads are redirected to Hugging Face's own file hosts (`*.hf.co`). |
| Content script on `https://huggingface.co/*` | Replaces the "Hardware compatibility" heading with the toaster and adds the fit mark to each quant chip. |

**Remote code:** No, I am not using remote code. (All code is in the package; `fetch` only retrieves data from Hugging Face.)

**Data usage:**
- Tick **Website content** only (the model file list and GGUF headers of the Hugging Face page; processed on the device, never sent anywhere). Leave every other category unticked: no personally identifiable information, health, financial, authentication, personal communications, location, web history or user activity is collected.
- Tick all three certifications: not sold to third parties; not used or transferred for purposes unrelated to the single purpose; not used or transferred to determine creditworthiness or for lending.

## 4. Notes for the reviewer (Test instructions field)

```
No login is needed. Install, open https://huggingface.co/unsloth/gemma-3-12b-it-GGUF and click the toaster icon next to "Will it fit?" in the GGUF section (it takes up to about a minute because each of the ~26 files' headers is read). Each quant chip then gets a bread-slice mark; hover or use the toolbar popup to change the context size. Mark "Auto" in the popup to check pages as they open.

The "nativeMessaging" permission is optional: it is used only to reach a standalone, offline local helper (`extension/helper/` in the LlamaToaster repository) that the user can optionally install via a terminal command in the popup. Without it everything still works and the popup shows VRAM as estimated. The source code is at https://github.com/LlamaToaster/LlamaToaster/tree/main/extension.
```

## 5. Extension IDs

The Web Store build has the ID `lmgiomdgkifkclhigbnagcafibbegjmg`. The unpacked build keeps `odghfahbjacleniojhemnojbiabfebon` (the `key` in `manifest.json`; `npm run package` leaves it out). The local native-messaging helper accepts both (`helper/register.ps1` and `helper/register.sh`), so nothing needs doing on a later upload unless the store ID changes.

## 6. Before each upload

- [ ] Bump `version` (the store rejects a repeat) and run `npm run package`.
- [ ] Read the detailed description above against what changed since the live version, and update it here and in the dashboard.
- [ ] If the popup changed a lot, retake the popup screenshots (4 and `spare-whatif`).
- [ ] If the extension starts reading or showing a new kind of data, update [PRIVACY_POLICY.md](PRIVACY_POLICY.md) first: the store links to it on `main`.
- [ ] Optional: submit the same zip to Microsoft Edge Add-ons (free) at partner.microsoft.com/dashboard/microsoftedge.
