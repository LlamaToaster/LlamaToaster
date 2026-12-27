# LlamaToaster browser extension: Privacy Policy

Last updated: 25 December 2026

LlamaToaster ("the extension") tells you whether a GGUF model on a Hugging Face model page fits your computer's memory. It runs entirely in your browser. **The extension has no server of its own: it does not send any data to the developer or to any analytics, advertising or tracking service.**

## What the extension reads, and why

| Data | Where it comes from | Why | Where it goes |
|---|---|---|---|
| The model page you are on (repository name, list of files and their sizes) | `huggingface.co` | To match each quant chip to its `.gguf` file | Stays in your browser |
| The GGUF file header (metadata and tensor list, about 6 MB per file, read with HTTP range requests; never the model weights) | `huggingface.co` and its file hosts (`*.hf.co`) | To compute the memory a quant needs | Stays in your browser; cached locally |
| RAM size and free RAM, CPU model and thread count | Chrome's `system.memory` and `system.cpu` APIs. In Firefox: the local helper, if installed, or the RAM size you type or set in your Hugging Face hardware settings; the browser gives the thread count only | To compare against the model's size | Stays in your browser |
| GPU name | The browser's WebGL/WebGPU interface | To look up the GPU's VRAM size | Stays in your browser |
| VRAM size and usage, the memory limit the GPU has on a Mac, installed RAM type and speed, and the names of the apps using the most memory (GPU memory or RAM) | **Optional.** The standalone local "native messaging" helper (`extension/helper/` in the LlamaToaster repository; completely offline, no account or background service), only if you choose to install it | To measure free VRAM instead of estimating it, and to show in the popup which apps hold the memory | Shown in the popup only; never stored beyond the RAM type and speed, never transmitted |
| Your settings (mode, context size, amounts of memory to keep free) | You | To remember your choices | Stored locally in `chrome.storage` |
| The hardware list from your Hugging Face hardware settings, while you are signed in to Hugging Face in this browser | The Hugging Face page you have open: the site puts your list into its pages itself. The extension sends no request for it | To know the GPU's memory (and in Firefox the RAM size) when neither the local helper nor the browser gives it | The sizes found are stored locally in `chrome.storage`; nothing is sent |
| The VRAM size of each GPU, from the local helper, the browser, your Hugging Face profile, or a size you typed | The source named | So the size is still known next time, when that source isn't there | Stored locally in `chrome.storage`, per GPU name |

Requests to `huggingface.co` for model files are sent with your browser's existing Hugging Face cookies, exactly as if you had opened the page yourself. This lets the extension read the files of gated or private repositories you already have access to. The extension does not read, store or forward those cookies.

## What the extension does not do

- It does not collect, store or transmit personal information, browsing history, page contents, or any account details. From a Hugging Face page it reads only what the table above lists.
- It does not use analytics, telemetry, crash reporting, advertising or fingerprinting.
- It does not sell or share data with third parties, and does not use data for anything unrelated to the fit check.
- It does not run remotely hosted code.
- It only runs on `https://huggingface.co/*`.

## Storage and deletion

Settings and cached header facts are kept in `chrome.storage.local` on your device. Removing the extension deletes them. The popup's own controls reset your choices at any time.

## Website (`llamatoaster.com`), `/app`, and email updates

The sections above apply to the browser extension. If you also visit `llamatoaster.com` or opt in to the LlamaToaster web app or update emails:

- **No tracking cookies or analytics:** Neither the landing page (`llamatoaster.com`) nor the browser extension sets tracking cookies or runs analytics, ad pixels, or third-party trackers.
- **Strictly necessary cookies in `/app` only:** Signing in to the closed-beta LlamaToaster app (`llamatoaster.com/app`) with GitHub sets only two `HttpOnly`, `SameSite=Lax` technical cookies required for authentication: `oauth_state` (short-lived CSRF protection during sign-in) and `lt_session` (your active login session).
- **What the app stores:** your GitHub account's numeric ID, login and avatar, plus the data about your machines and tests listed under [What is collected](https://github.com/LlamaToaster/LlamaToaster/blob/main/app/README.md#what-is-collected-and-what-isnt) in the app's README. If you try to sign in and are not on the closed-beta list, no account is created, but we keep your GitHub ID, login, avatar address and the time and number of attempts, so we can approve you later.
- **Optional email updates (double opt-in):** If you submit your email address in the updates form on the landing page, we use it only to send LlamaToaster release updates and closed-beta invites. Nothing but the confirmation email is sent until you open the link in it. Your address is never sold, and is shared only with the email service that sends the messages and keeps the mailing list. The confirmation email has an unsubscribe link. After you unsubscribe, we keep the address marked as unsubscribed and send nothing to it unless you sign up again.

## Links

The popup links to `llamatoaster.com` and to the project's GitHub page. These are ordinary links that open in a new tab when you click them; the extension sends nothing to them.

## Contact and source code

The extension is open source (MIT): <https://github.com/LlamaToaster/LlamaToaster/tree/main/extension>. For questions about this policy, open an issue there.

## Changes

If this policy changes, the new version is published at the same address with a new date, and the extension's store listing is updated before any change that affects data handling ships.
