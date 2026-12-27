# app/worker/chrome-host/ — a copy of extension/helper/, do not edit here

These files are copies of the browser extension's [`helper/`](../../../extension/helper): the offline native-messaging host (`com.llamatoaster.vram`) for Chrome, Chromium, Brave, Edge and Firefox that lets the browser extension read live free VRAM, RAM, app memory usage, and the macOS Metal limit.

The worker installer and updater (`setup-worker.*`, `update-worker.*`) register this copy automatically, so anyone running a LlamaToaster worker gets the helper without an extra step. It is a copy, not a link, because worker installs check out only `app/worker` and `shared`.

Change the helper in `extension/helper/`, then, from the repository root:

```bash
npm run sync-chrome-host
```

`app/worker/chromeHostCopy.test.ts` fails while the two differ.
