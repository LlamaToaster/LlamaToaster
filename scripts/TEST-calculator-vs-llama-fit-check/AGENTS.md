# Calculator check on another llama.cpp backend — instructions for an agent

## Goal

The LlamaToaster memory calculator (`shared/fitSimulate.ts` in the LlamaToaster repo) predicts, for a GGUF model, a context length and a GPU:

- how much device memory the full offload takes (weights, KV cache, compute buffer);
- how many layers and expert blocks llama.cpp's `--fit` puts on the GPU.

It has been checked against `llama-fit-params` b12977 on an AMD RX 6600 XT 8 GiB, Vulkan and ROCm, over 2602 models: about 90 % of layer placements agree. Your job is the same check on **your backend** (CUDA, Metal, SYCL, Vulkan on NVIDIA/Intel, CPU-only…). Then explain each systematic difference you find and, where a rule from GGUF metadata describes it, fix it.

No model weights are downloaded. Every model is a *sparse placeholder*: the real GGUF header followed by a hole of the real file size. llama-fit-params only reads the header and plans memory, so a 300 GB model costs a few MB of disk.

## One workspace folder

Everything goes into **one folder** on a disk with about 40 GB free and sparse files (NTFS, ext4, APFS, xfs; not FAT or exFAT). Call it `$W`. Nothing is written outside it:

```
$W/
  LlamaToaster/        checkout of branch TEST-calculator-vs-llama-fit-check (the calculator and this kit)
  llama.cpp/           the latest llama.cpp release, unpacked (or its source and build/)
  headers/             GGUF header cache, about 30 GB (8 MiB per shard, Range requests to huggingface.co)
  sparse/              placeholders of the current model, cleaned up by run.mts
  llamatoaster-<backend>-<gpu>-b<NNNNN>-<date>/   results, logs and traces; zipped at the end
```

## Pick the backend for this machine

Before building anything, look at the hardware and **propose a backend to the person**: say what you found (GPU, VRAM, driver, OS), which backend you suggest and why, and wait for a yes. Ways to look: `nvidia-smi`; `rocminfo` or `rocm-smi`; `vulkaninfo --summary`; `sycl-ls`; on Windows `Get-CimInstance Win32_VideoController`; on macOS `system_profiler SPDisplaysDataType`.

| Hardware | Suggest | Also worth a run |
|---|---|---|
| NVIDIA | CUDA | Vulkan |
| AMD on Linux, or on Windows with HIP SDK support for the card | ROCm (HIP) | Vulkan |
| AMD, other | Vulkan | — |
| Apple silicon | Metal | — |
| Intel Arc / Xe | SYCL | Vulkan |
| No usable GPU | CPU | — |

Already measured: RX 6600 XT with Vulkan and ROCm. A backend nobody has measured is worth more than a second run of a measured one. One backend per run; a second backend is a separate run and a separate zip.

Take the **latest** llama.cpp release, https://github.com/ggml-org/llama.cpp/releases/latest (`gh release view -R ggml-org/llama.cpp` shows its tag `bNNNNN`). Prefer its prebuilt archive for that backend if one exists (it has CUDA, ROCm, Vulkan, SYCL, Metal and CPU builds for common OSes; on Windows CUDA also unpack the matching `cudart-llama-bin-win-cuda-*` zip into the same folder); build from source only otherwise (`git clone --branch <that tag> --depth 1 https://github.com/ggml-org/llama.cpp $W/llama.cpp`, then the backend's cmake flag from llama.cpp's `docs/build.md`). Either way it lives in `$W/llama.cpp`. If the backend's SDK is missing, say which one and how big it is, and ask before installing it.

## Setup

1. **The latest llama.cpp release, before anything else is downloaded,** for the chosen backend in `$W/llama.cpp`, as above: the `llama-fit-params` binary. Fix the build at the start and use it for the whole run. Put its number in the results folder name (`llamatoaster-<backend>-<gpu>-b<NNNNN>-<date>`) and in README.md. The RX 6600 XT baseline was b12977; if llama.cpp changed its fit logic or log format since, say so in README.md. If `parseFitOutput` stops understanding the output (every row has `err`, or `ngl` is always null), stop after `--limit 20` and report that first.
2. **LlamaToaster, branch [`TEST-calculator-vs-llama-fit-check`](https://github.com/LlamaToaster/LlamaToaster/tree/TEST-calculator-vs-llama-fit-check/scripts/TEST-calculator-vs-llama-fit-check)** (`main` plus this kit). Node 20+ and Python 3 are needed.
   ```sh
   git clone -b TEST-calculator-vs-llama-fit-check https://github.com/LlamaToaster/LlamaToaster.git $W/LlamaToaster && (cd $W/LlamaToaster && npm ci)
   ```
3. **The kit**, in `$W/LlamaToaster/scripts/TEST-calculator-vs-llama-fit-check/`:
   - [`run.mts`](https://github.com/LlamaToaster/LlamaToaster/blob/TEST-calculator-vs-llama-fit-check/scripts/TEST-calculator-vs-llama-fit-check/run.mts) — the measurement run;
   - [`preflight.mts`](https://github.com/LlamaToaster/LlamaToaster/blob/TEST-calculator-vs-llama-fit-check/scripts/TEST-calculator-vs-llama-fit-check/preflight.mts) — checks that llama's fit here can plan against a fixed budget; run it first;
   - [`resim.mts`](https://github.com/LlamaToaster/LlamaToaster/blob/TEST-calculator-vs-llama-fit-check/scripts/TEST-calculator-vs-llama-fit-check/resim.mts) — reruns only the calculator over stored results;
   - [`summary.py`](https://github.com/LlamaToaster/LlamaToaster/blob/TEST-calculator-vs-llama-fit-check/scripts/TEST-calculator-vs-llama-fit-check/summary.py) — the per-architecture summary;
   - [`models.jsonl`](https://github.com/LlamaToaster/LlamaToaster/blob/TEST-calculator-vs-llama-fit-check/scripts/TEST-calculator-vs-llama-fit-check/models.jsonl) — 2602 models: repo, file, shard sizes.
4. **Optionally `HF_TOKEN`**, to avoid rate limits. Gated repos fail without it and are reported as errors; that is fine.

## Preflight: two checks before the full run

Run this on the idle card **before** the full run. It takes a few minutes and downloads one header; nothing else. The other headers (about 30 GB) are downloaded by the full run, so none of them is fetched before llama.cpp has passed this check.

```sh
R=$W/llamatoaster-<backend>-<gpu>-b<NNNNN>-<date>; mkdir -p $R
APP=$W/LlamaToaster BIN=$W/llama.cpp/<path to>/llama-fit-params HDR=$W/headers SPARSE=$W/sparse OUT=$R/preflight \
npx --prefix $APP tsx $APP/scripts/TEST-calculator-vs-llama-fit-check/preflight.mts 2>&1 | tee $R/preflight.txt
```

It picks a dense model 1.5–2.5× the card's memory and makes a sparse placeholder of it (weights are zeros, nothing is downloaded but the header).

**Check 1 — does the reported free memory see other programs?** `llama-server` (from the same llama.cpp folder) loads as many layers of the placeholder as fill about half of the free memory `--list-devices` reports, then `--list-devices` is read again while it is loaded and after it exits. The output says how much was loaded, the reported free before / while loaded / after, and **YES** (the reported free dropped by at least half of what was loaded) or **NO**. Either answer is a result: record it in README.md. The run does not depend on it, because of check 2. On RX 6600 XT under Windows the answer is NO on both Vulkan and ROCm: 3560–3770 MiB loaded, reported free unchanged.

**Check 2 — can fit plan against a budget above the reported free memory?** The whole run depends on it (see Run below). The model is run through `run.mts` twice: with the normal budget, and with a budget of reported free + half the card, so llama's `--fit-target` is negative. Then a table (reported free, budget, target, llama's and the calculator's GPU layers and MiB) and a verdict:

- **PASS** (exit 0): in the second run the target is negative, llama plans more memory than reported free and puts more layers on the GPU. **Show both checks' output to the person, then go on with the full run without waiting for an answer.**
- **FAIL** (exit 1): llama ignores a budget above free memory on this build or backend. **Do not start the full run.** Show the output to the person and stop; it is the result to report.
- exit 2: the checks could not run (no GPU found, download failed…). Fix that and rerun.

Reference, RX 6600 XT, b12977, `llama|56|12.5GiB|Q4_K_M`: normal budget 7152 MiB → 27/24/20 layers; budget 11466 MiB (target −4089) → 44/39/32 layers, llama planned 11231 MiB against 7377 reported free. PASS on Vulkan and ROCm.

`preflight.txt` and `preflight/occupancy.json` go into the zip.

## Run

**The fit search does not depend on free memory.** Backends report free memory differently (ROCm on Windows hardly sees other processes, Vulkan sees part of them), and another program on the GPU would change every placement. So `run.mts` gives llama and the calculator the same fixed budget: the card's total memory minus 1 GiB or minus 10 %, whichever takes more (24 GiB card → 22118 MiB, 8 GiB → 7152 MiB). llama plans against free − `--fit-target`, so `run.mts` passes `--fit-target` = free − budget, negative when the card is busy; llama b12977 handles negative targets as signed values. Each search point records `budget`, `margin` and llama's free reading.

Nothing is loaded onto the GPU (the placeholders have no weights), so another program using the GPU does not spoil the results and you do not need to pause the run for it. Still avoid heavy GPU work during the run: it only slows the calls down.

If a run was started with an older `run.mts` (search points without `budget`), start a new results file: those rows were planned against the reported free memory and are not comparable.

```sh
APP=$W/LlamaToaster BIN=$W/llama.cpp/<path to>/llama-fit-params \
OUT=$R/results-<backend>-<gpu>.jsonl HDR=$W/headers SPARSE=$W/sparse \
SIM='{}' npx --prefix $APP tsx $APP/scripts/TEST-calculator-vs-llama-fit-check/run.mts 2>&1 | tee -a $R/run.log   # add --limit 20 for a first try, --jobs 1 to check one model at a time
```

Notes:

- **Two streams:** headers download on their own (`--fetch N`, default 4 models at a time) and run ahead of the checks; several models are checked at once (`--jobs N`, default 4). The progress line shows both: `12/2602 (headers 180)`. Nothing is downloaded if `BIN` does not start or lists no GPU.
- **A call without an answer** while other jobs run may only mean memory ran out, so that model is checked again alone at the end and its row is written then. If many models that work alone land there, lower `--jobs`. Rows are written in the order they finish, not in the order of models.jsonl.
- **Restarts:** the run can be restarted at any time; keys already in OUT are skipped, downloaded headers are reused.
- **Speed:** each model makes 2 llama calls per context, about 1–10 s each. Four jobs were 1.8 times as fast as one on the RX 6600 XT (90 models with cached headers, 324 s against 582 s, same numbers).
- **Subsets:** `--arch qwen35moe,gemma4` or `--key <repo part>` run just those models.
- **`DEV="-dev CUDA0"`** picks one device when there are several. Use one GPU: the calculator models a single device.
- **`SIM`** passes backend facts to the calculator:
  - `{"maxTensorMib":N}` — the largest single allocation the backend allows. Vulkan on AMD is 2048. CUDA and Metal have no such limit, so leave it out.
  - `{"noTernaryOnGpu":true}` — the backend has no GPU kernels for ternary weights (TQ1_0/TQ2_0); ROCm needed this.

  If you find another such fact for your backend, it belongs here first, and in the calculator later.

## Read the results

```sh
python $APP/scripts/TEST-calculator-vs-llama-fit-check/summary.py results-<backend>-<gpu>.jsonl
```

For each architecture it prints:

- the median and 90th percentile of `calc − llama` device memory at full offload (MiB);
- how often the calculator picks the same number of GPU layers as llama, and how often it picks more or fewer.

At the end it lists the worst models, with llama's weights/KV/compute split next to the calculator's.

What to look for, in order:

1. **Calculator picks more layers than llama** ("calc more"). This is the dangerous direction: the user would be told a placement fits when llama does not choose it. Investigate these first.
2. **Large full-offload memory errors** (|Δ| > 150 MiB) that repeat across an architecture.
3. **"calc less"**: safe, but it wastes the GPU.

`llama ngl -1` means all layers. Placement rows where llama itself failed (`err`) are skipped.

## Investigate one model

1. **Make the placeholder.** Rerun one model with `--key <repo>` and stop it after the first call. Or call `writeSparsePlaceholder` from `worker/src/headerFit.ts` the way `run.mts` does.
2. **Run llama by hand with `-v`.** The `common_memory_breakdown_print` lines give weights + KV + compute per device. The fit search prints every placement it tries (`id=0, n_layer=… n_part=… mem=…`).
3. **Compute the calculator at the same placement.** Call `simulateFitAt(input, { output: true, blocks, movedBlocks })`.
   - `blocks` = ngl − 1.
   - `movedBlocks` = (blocks whose experts are on the CPU) − 1. The −1 is a quirk of llama's `-ot` list: its front block keeps its experts.

   Then compare weights, KV and compute separately.
4. **If compute differs**, look at the graph split: `GGML_SCHED_DEBUG=2` prints the scheduler splits and their inputs.

   Two known effects come from how ggml's allocator reuses memory, not from any metadata:
   - with routed experts on the CPU, the KQ mask sometimes does and sometimes does not live beside the logits;
   - KV-copy fragmentation (k2-horizon, flint).

   Do not try to encode such effects as rules. Write them down with numbers instead.
5. **A fix is acceptable only if** you rerun the calculator over **all** results you have (not only the model you looked at) and the total layer agreement does not get worse on any backend. Rerunning is cheap: [`resim.mts`](https://github.com/LlamaToaster/LlamaToaster/blob/TEST-calculator-vs-llama-fit-check/scripts/TEST-calculator-vs-llama-fit-check/resim.mts) needs no GPU and no network, it reuses the stored llama results and the header cache:
   ```sh
   APP=$W/LlamaToaster HDR=$W/headers SIM='{}' npx --prefix $APP tsx $APP/scripts/TEST-calculator-vs-llama-fit-check/resim.mts results.jsonl resim.jsonl
   python $APP/scripts/TEST-calculator-vs-llama-fit-check/summary.py resim.jsonl   # compare with the summary of results.jsonl
   ``` Earlier attempts that fixed one architecture and broke another were rejected.

## What to report back

- Everything below, packed into one zip (see the next section).
- **Your setup:** backend, GPU, VRAM, driver, OS, llama build.
- **Per systematic difference:**
  - the architecture and how many points it affects;
  - one traced example, with llama's numbers and the calculator's at the same placement;
  - the cause in llama.cpp's code (file, function);
  - whether you changed the calculator, and the before/after agreement over all results.

  Fixes go to a branch of LlamaToaster with `shared/` changes and tests in `shared/*.test.ts`. The extension keeps a copy of `shared/`, so the same files are copied there on a matching branch.
- **Backend facts** worth passing via `SIM`: tensor size limits, missing kernels, a different compute buffer for the same graph.

### Pack everything into one zip

All measurements go into one archive, named `llamatoaster-<backend>-<gpu>-b<NNNNN>-<date>.zip` (for example `llamatoaster-cuda-rtx4090-b13050-2026-12-20.zip`), so it can be shared as is. Layout:

```
llamatoaster-<backend>-<gpu>-b<NNNNN>-<date>/
  README.md                      setup, run commands with all env values, findings (the list above)
  preflight.txt                  preflight.mts output
  preflight/                     its two result files
  results-<backend>-<gpu>.jsonl  run.mts output, every row, including errors
  summary.txt                    python summary.py results-….jsonl > summary.txt
  resim/                         one pair per calculator change you tried, accepted or not:
    <change>.jsonl               resim.mts output
    <change>.summary.txt
    <change>.diff                git diff of shared/
  traces/                        per traced model: llama's -v log (and GGML_SCHED_DEBUG=2 log if you made one),
    <model>.log                  plus the calculator's numbers at the same placement
  run.log                        console output of run.mts
```

Do not include the header cache, the sparse placeholders or `node_modules`. Do not include `HF_TOKEN` or other secrets anywhere, including the env values in README.md and the logs.

```sh
zip -r llamatoaster-<backend>-<gpu>-b<NNNNN>-<date>.zip llamatoaster-<backend>-<gpu>-b<NNNNN>-<date>/
```
```powershell
Compress-Archive -Path llamatoaster-<backend>-<gpu>-b<NNNNN>-<date> -DestinationPath llamatoaster-<backend>-<gpu>-b<NNNNN>-<date>.zip
```

Pack even a partial run: the jsonl is useful from the first rows. Hand the zip to the person who gave you this task.

## Already known (RX 6600 XT, Vulkan + ROCm) — don't re-discover

- **Vulkan on AMD:** no single tensor buffer above 2 GiB (`maxTensorMib: 2048`). The extension reads this from WebGPU `maxBufferSize`.
- **ROCm:** ternary weights stay on the CPU.
- **Hybrid MoE (qwen35moe):** with exactly one full-attention layer on the CPU, the compute buffer holds one cache copy, not two. Fixed.
- **Non-causal LFM3 decision models:** no KV cache, one ubatch of vocabulary logits. Fixed.
- **MLA (deepseek2) with layers on the CPU:** the latent is copied twice per token, as K and as the V view. Fixed and merged (LlamaToaster#109, extension#76); not applied to lightning-indexer or hybrid MLA models.
- **Open, not encodable from metadata:**
  - mask/logits overlap when experts are on the CPU (qwen35moe, qwen4exp; ±150–250 MiB);
  - allocator fragmentation (k2-horizon, flint);
  - expert copies with experts on the CPU: one or two expert tensors stay live, depending on the order of tensor sizes. Example: Ling-3.2-air Q5_K_M, where gate/up/down are 660 or 788 MiB per block. At 4k: `-ncmoe` 4–7 → 863 MiB of compute, 8+ → 1611. Counting two copies everywhere makes the calculator safer (−20 % "calc more") but agrees less often (−1 %). Please record how many copies your backend keeps.
