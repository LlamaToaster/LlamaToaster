# Calculator check on another llama.cpp backend — instructions for an agent

## Goal

The LlamaToaster memory calculator (`shared/fitSimulate.ts` in the LlamaToaster repo) predicts, for a GGUF model, a context length and a GPU:

- how much device memory the full offload takes (weights, KV cache, compute buffer);
- how many layers and expert blocks llama.cpp's `--fit` puts on the GPU.

It has been checked against `llama-fit-params` b12977 on an AMD RX 6600 XT 8 GiB, Vulkan and ROCm, over 2602 models: about 90 % of layer placements agree. Your job is the same check on **your backend** (CUDA, Metal, SYCL, Vulkan on NVIDIA/Intel, CPU-only…). Then explain each systematic difference you find and, where a rule from GGUF metadata describes it, fix it.

No model weights are downloaded. Every model is a *sparse placeholder*: the real GGUF header followed by a hole of the real file size. llama-fit-params only reads the header and plans memory, so a 300 GB model costs a few MB of disk.

## What you need

1. **A LlamaToaster checkout of branch [`backend-kit`](https://github.com/LlamaToaster/LlamaToaster/tree/backend-kit/scripts/backend-kit)** (it is `main` plus this kit), with `npm ci` done; `npx tsx` must work. All calculator fixes up to 2026-12-11 are in it (PRs LlamaToaster#83–#102 and #109, extension#54–#74 and #76).
   ```sh
   git clone -b backend-kit https://github.com/LlamaToaster/LlamaToaster.git && cd LlamaToaster && npm ci
   ```
2. **llama.cpp b12977** built for your backend: the `llama-fit-params` binary. Use exactly this build so results are comparable. If you must use another, record the build number in every result file name.
3. **This kit**, in `scripts/backend-kit/` of that checkout:
   - [`run.mts`](https://github.com/LlamaToaster/LlamaToaster/blob/backend-kit/scripts/backend-kit/run.mts) — the measurement run;
   - [`resim.mts`](https://github.com/LlamaToaster/LlamaToaster/blob/backend-kit/scripts/backend-kit/resim.mts) — reruns only the calculator over stored results;
   - [`summary.py`](https://github.com/LlamaToaster/LlamaToaster/blob/backend-kit/scripts/backend-kit/summary.py) — the per-architecture summary;
   - [`models.jsonl`](https://github.com/LlamaToaster/LlamaToaster/blob/backend-kit/scripts/backend-kit/models.jsonl) — 2602 models: repo, file, shard sizes.
4. **Disk:**
   - about 30 GB for the header cache (8 MiB per shard, downloaded once, Range requests to huggingface.co);
   - a scratch directory on a filesystem with sparse files: NTFS, ext4, APFS, xfs. Not FAT or exFAT.
5. **Optionally `HF_TOKEN`**, to avoid rate limits. Gated repos fail without it and are reported as errors; that is fine.

## Run

Close everything else that uses the GPU first. The calculator is fed llama's own "free memory" reading, but other processes change compute timings and fragmentation.

```sh
APP=/path/to/LlamaToaster BIN=/path/to/llama-fit-params \
OUT=results-<backend>-<gpu>.jsonl HDR=/big/disk/headers SPARSE=/big/disk/sparse \
SIM='{}' npx --prefix $APP tsx $APP/scripts/backend-kit/run.mts            # add --limit 20 for a first try
```

Notes:

- **Restarts:** the run can be restarted at any time; keys already in OUT are skipped.
- **Speed:** each model makes 2 llama calls per context, about 1–10 s each, so the full set takes 4–12 hours.
- **Subsets:** `--arch qwen35moe,gemma4` or `--key <repo part>` run just those models.
- **`DEV="-dev CUDA0"`** picks one device when there are several. Use one GPU: the calculator models a single device.
- **`SIM`** passes backend facts to the calculator:
  - `{"maxTensorMib":N}` — the largest single allocation the backend allows. Vulkan on AMD is 2048. CUDA and Metal have no such limit, so leave it out.
  - `{"noTernaryOnGpu":true}` — the backend has no GPU kernels for ternary weights (TQ1_0/TQ2_0); ROCm needed this.

  If you find another such fact for your backend, it belongs here first, and in the calculator later.

## Read the results

```sh
python $APP/scripts/backend-kit/summary.py results-<backend>-<gpu>.jsonl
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
5. **A fix is acceptable only if** you rerun the calculator over **all** results you have (not only the model you looked at) and the total layer agreement does not get worse on any backend. Rerunning is cheap: [`resim.mts`](https://github.com/LlamaToaster/LlamaToaster/blob/backend-kit/scripts/backend-kit/resim.mts) needs no GPU and no network, it reuses the stored llama results and the header cache:
   ```sh
   APP=/path/to/LlamaToaster HDR=/big/disk/headers SIM='{}' npx --prefix $APP tsx $APP/scripts/backend-kit/resim.mts results.jsonl resim.jsonl
   python $APP/scripts/backend-kit/summary.py resim.jsonl   # compare with the summary of results.jsonl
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

All measurements go into one archive, named `llamatoaster-<backend>-<gpu>-<date>.zip` (for example `llamatoaster-cuda-rtx4090-2026-12-20.zip`), so it can be shared as is. Layout:

```
llamatoaster-<backend>-<gpu>-<date>/
  README.md                      setup, run commands with all env values, findings (the list above)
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
zip -r llamatoaster-<backend>-<gpu>-<date>.zip llamatoaster-<backend>-<gpu>-<date>/
```
```powershell
Compress-Archive -Path llamatoaster-<backend>-<gpu>-<date> -DestinationPath llamatoaster-<backend>-<gpu>-<date>.zip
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
