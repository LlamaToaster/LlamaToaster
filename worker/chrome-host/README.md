# worker/chrome-host/ — synced from LlamaToaster/extension, do not edit here

These files are copies of [LlamaToaster/extension `helper/`](https://github.com/LlamaToaster/extension/tree/main/helper): the offline native-messaging host (`com.llamatoaster.vram`) for Chrome, Chromium, Brave, Edge and Firefox that lets the browser extension read live free VRAM, RAM, app memory usage, and the macOS Metal limit.

The worker installer and updater (`setup-worker.*`, `update-worker.*`) register this copy automatically so anyone running a LlamaToaster worker gets the helper without an extra step.

Change the helper in `LlamaToaster/extension`. The **Sync chrome-host** workflow checks `LlamaToaster/extension`'s `main` every day (or on demand from the Actions tab) and opens a pull request here when the files differ; locally:

```bash
npm run sync-chrome-host -- ../LlamaToaster-extension
```
