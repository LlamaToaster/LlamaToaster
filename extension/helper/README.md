# helper/ — standalone local VRAM helper

Browsers cannot read how much GPU memory is free (Firefox not even the RAM size or the exact GPU), which apps hold it, or what Metal's working-set limit is on a Mac. This optional, read-only native-messaging host (`com.llamatoaster.vram`) fills that gap locally.

- **Offline:** makes zero network requests, needs no account, runs no background service. The browser (Chrome, Edge, Brave, Chromium or Firefox) starts it on demand over `stdio` and stops it when idle.
- **Scoped:** only the LlamaToaster browser extension's IDs may call it.
- **No admin rights:** installs into your user folder and registers under the current user's browser profile.

## Install

**Windows (PowerShell):**

```powershell
irm https://llamatoaster.com/helper.ps1 | iex
```

**macOS / Linux (Terminal, requires Node.js):**

```sh
curl -fsSL https://llamatoaster.com/helper.sh | sh
```

Both short URLs are 302 redirects to `https://raw.githubusercontent.com/LlamaToaster/extension/main/helper/install.ps1` and `install.sh` — you can inspect or use the raw GitHub URLs directly. Re-running the same command updates the helper in place.

## Uninstall

**Windows (PowerShell):**

```powershell
& "$env:LOCALAPPDATA\LlamaToaster\helper\register.ps1" -Uninstall; Remove-Item -Recurse -Force "$env:LOCALAPPDATA\LlamaToaster\helper"
```

**macOS / Linux:**

```sh
curl -fsSL https://llamatoaster.com/helper.sh | sh -s -- --uninstall
```

## Sync with LlamaToaster worker

This folder is the source of truth. The [LlamaToaster](https://github.com/LlamaToaster/LlamaToaster) app repo syncs `vram-host.*` and `register.*` into `worker/chrome-host/` via its **Sync chrome-host** workflow, so installing a LlamaToaster worker automatically registers the same up-to-date helper.
