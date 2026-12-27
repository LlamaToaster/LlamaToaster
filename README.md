<p align="center">
  <img src="assets/logo.png" alt="LlamaToaster" width="320">
</p>

<p align="center">
  <a href="https://llamatoaster.com"><img src="https://img.shields.io/badge/try%20it-llamatoaster.com-f5a623" alt="Try it at llamatoaster.com"></a>
  <a href="https://llamatoaster.com"><img src="https://img.shields.io/website?url=https%3A%2F%2Fllamatoaster.com%2Fhealth&up_message=online&down_message=offline&label=status" alt="Hosted instance status"></a>
  <a href="https://chromewebstore.google.com/detail/llamatoaster/lmgiomdgkifkclhigbnagcafibbegjmg"><img src="https://img.shields.io/badge/Chrome%20Web%20Store-Chrome%2C%20Edge%2C%20Brave-4285F4" alt="Chrome Web Store"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT"></a>
  <a href="DONATE.md"><img src="https://img.shields.io/badge/support-the%20project-C2410C" alt="Support the project"></a>
</p>

**Will this GGUF model run on my machine, and how fast?** LlamaToaster answers
before you download it, finds the best [llama.cpp](https://github.com/ggml-org/llama.cpp)
settings for your hardware, and measures the speed you will really get.

<p align="center">
  <a href="extension/README.md"><img src="extension/store/media/readme-header.png" alt="The LlamaToaster browser extension: fit check mode and context size" width="560"></a>
</p>

## Pick what you need

| | What it does | Get it |
|---|---|---|
| **[Browser extension](extension/README.md)** | Fit marks on every Hugging Face GGUF page: how many layers fit in VRAM, what goes to RAM, what context you can afford. No account, nothing sent anywhere. | [Chrome Web Store](https://chromewebstore.google.com/detail/llamatoaster/lmgiomdgkifkclhigbnagcafibbegjmg) (Chrome, Edge, Brave) · [Firefox](extension/README.md#firefox) · [try the demo](https://huggingface.co/spaces/evgen105/LlamaToaster-FitCalculator) in any browser |
| **[Web app & worker](app/README.md)** | Runs real `llama-server` tests on your machine: speed at the context you need, the best layers, flash attention, KV cache and thread settings. | [llamatoaster.com](https://llamatoaster.com) (closed beta) · [install a worker](app/README.md#running-a-worker-gpu-or-cpu-box) · [self-host](app/README.md#two-ways-to-run-it) |

## Start here

| What you want | Where | What it takes |
|---|---|---|
| Check whether a model fits, right on every Hugging Face GGUF page | **[Browser extension](extension/README.md)**. Just looking? [Try the demo](https://huggingface.co/spaces/evgen105/LlamaToaster-FitCalculator) in your browser | One click to install, no account. The demo needs nothing at all |
| Measure real speed and find the best settings | **[Web app & worker](app/README.md)** | A GitHub account approved for the beta, or your own server |

## Releases

The two products ship on their own schedules, from tags with their own prefix:

| Tag | What it releases | Who picks it up |
|---|---|---|
| `worker-vYYYY.MM.DD` | Web app, server, worker | The worker installer and `toaster update` take the newest `worker-v*` |
| `extension-vX.Y.Z` | Browser extension, demo page | The release carries the Chrome and Firefox packages; store submission is by hand |

## Repository layout

```
app/          web app: server/, worker/, client/, admin/, deploy/   -> app/README.md
extension/    browser extension, local helper (helper/), demo page (web/)   -> extension/README.md
shared/       fit logic and types both products build from, one copy
docs/         architecture, API, deployment
.github/      CI for both products, release workflows
```

`npm test` at the root runs the app's tests and `shared/`'s; the extension's
run from `extension/` (`npm test` there). CI runs both on every change.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Changes to `main` go through a pull
request with green CI. Security reports: [SECURITY.md](SECURITY.md).

## Support the project

LlamaToaster is free. If it helped you, you can
[chip in by card, PayPal or crypto](DONATE.md).

## License

MIT, see [LICENSE](LICENSE).
