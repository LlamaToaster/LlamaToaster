// Keeps captured process output small and picks out the lines worth logging.

import { MODEL_BUFFER_SIZE_LINE_RE, OFFLOAD_LAYERS_LINE_RE } from "./loadReport.js";

// ---------------------------------------------------------------------------
// VRAM-discrepancy postmortem extraction. When a claimed-full offload turns
// out not-resident (jobs/sweepItemResult.ts's finalizeSweepItemResult discrepancy check),
// the evidence explaining WHY is scattered through hundreds of per-tensor
// stderr lines. These patterns pull out only the diagnostic ones -- device
// enumeration, allocation failures, the claim line itself, the per-backend
// buffer split -- so they can be logged at warn level directly instead of
// leaving the reader to reopen the raw JSON dump (which still holds the full
// transcript).

export const MAX_CUDA_DIAGNOSTIC_LINES = 40;

const CUDA_DIAGNOSTIC_LINE_RES: RegExp[] = [
  // ggml-cuda's device-enumeration block ("found N CUDA devices" + its
  // per-device detail lines) -- the "did it even see the right GPU, in what
  // order, with what compute capability" evidence.
  /ggml_cuda_init:/,
  /\bDevice \d+:/,
  // Allocation-failure fingerprints (the ggml backend bounce / driver OOM
  // path): ggml's "failed to allocate ... buffer", anything naming a CUDA
  // allocation entry point, and the failure verbatim.
  /failed to allocate/i,
  /\bcuda(Malloc|Free|HostAlloc|HostRegister)\b/i,
  /\bcuMem(Create|Alloc)\w*\b/i,
  /out of memory/i,
  /\bCUDA error\b/i,
  // Host-fallback wording some builds print when bouncing weights off the
  // GPU ("falling back to CPU buffer", "sysmem fallback").
  /fallback|falling back/i,
  /sysmem/i,
  // The plan-vs-reality pair this whole check exists to compare: the claim
  // line and the post-allocation per-backend buffer sizes.
  OFFLOAD_LAYERS_LINE_RE,
  MODEL_BUFFER_SIZE_LINE_RE,
];

export function extractCudaDiagnosticLines(stderr: string): string[] {
  const out: string[] = [];
  let elided = 0;
  for (const raw of stderr.split("\n")) {
    const line = raw.trim();
    if (!line || !CUDA_DIAGNOSTIC_LINE_RES.some((re) => re.test(line))) continue;
    if (out.length >= MAX_CUDA_DIAGNOSTIC_LINES) {
      elided++;
      continue;
    }
    out.push(line);
  }
  if (elided > 0) out.push(`...[${elided} more diagnostic lines elided -- see the raw JSON dump]`);
  return out;
}

// llama-bench's -v/--verbose (see ../bench.ts's supportsVerboseFlag) and
// llama-server's --verbosity 5 (see app/worker/src/serverBench/args.ts's buildArgs and
// app/worker/src/loadDriver.ts's buildServerArgs) both print one line per tensor
// while a model loads, and (for a
// CPU_REPACK-eligible quant) a second one per tensor while it repacks --
// confirmed live against a 541-tensor/402-repackable-tensor model that this
// alone is >900 near-identical lines. Harmless noise on a successful run
// (nothing here reads it), but on a *failed* one this raw stderr becomes
// the item's stored `error` verbatim (see app/worker/src/jobs/sweepItem.ts's
// runSweepItem), so it previously buried the one line that actually
// explained the failure underneath a tensor-by-tensor transcript. Collapses
// each contiguous run of 2+ matching lines into a single count-bearing
// summary line; a lone match, anything else, and the useful diagnostic
// lines around them (offload counts, the actual llama.cpp error) all pass
// through untouched.
const CREATE_TENSOR_LINE_RE = /^create_tensor: loading tensor /;
// A llama.cpp mmap-loading progress "." has no trailing newline, so it ends
// up glued to the front of whatever the *next* fprintf writes -- often this
// exact line -- rather than starting a line of its own; stripped as a
// leading `\.*` here rather than treated as breaking the batch.
const REPACK_TENSOR_LINE_RE = /^\.*repack: repack tensor \S+ with (\S+)\s*$/;

export function collapseTensorLoadSpam(text: string): string {
  const lines = text.split("\n");
  const out: string[] = [];
  let i = 0;
  while (i < lines.length) {
    if (CREATE_TENSOR_LINE_RE.test(lines[i])) {
      let j = i + 1;
      while (j < lines.length && CREATE_TENSOR_LINE_RE.test(lines[j])) j++;
      const count = j - i;
      if (count > 1) {
        out.push(`create_tensor: loading tensor -- ${count} tensors (batched)`);
        i = j;
        continue;
      }
    }
    const repackMatch = lines[i].match(REPACK_TENSOR_LINE_RE);
    if (repackMatch) {
      const quantType = repackMatch[1];
      let j = i + 1;
      while (true) {
        const m = j < lines.length ? lines[j].match(REPACK_TENSOR_LINE_RE) : null;
        if (!m || m[1] !== quantType) break;
        j++;
      }
      const count = j - i;
      if (count > 1) {
        out.push(`repack: repack tensor -- ${count} tensors with ${quantType} (batched)`);
        i = j;
        continue;
      }
    }
    out.push(lines[i]);
    i++;
  }
  return out.join("\n");
}

// llama-server's --verbosity 5 ("debug", needed for LAYER_DEVICE_LINE_RE's
// exact per-layer residency -- see loadDriver.ts/serverBench/args.ts's buildArgs)
// prints a per-token/per-draft-candidate trace for the whole life of the
// process, not just during load -- unlike the tensor-load spam
// collapseTensorLoadSpam handles above, this arrives interleaved with
// genuinely useful output for as long as generation runs, so it can't be
// collapsed by a fixed line-pattern after the fact the same way. Bounds the
// LIVE accumulator instead of the final string, so a long-running item can
// never grow the captured buffer past ~2x maxChars before this catches it.
// Keeps the first half (load-time diagnostics -- device detection, per-layer
// assignments, buffer sizes -- all done well before this cap could matter)
// and the last half (freshest output, what a mid-run crash needs), eliding
// the middle. This is a size safeguard, not a verified spam filter: the exact
// level-5 line format hasn't been confirmed against a real build the way
// collapseTensorLoadSpam's patterns were, so it makes no attempt to identify
// *which* lines are noise.
export function appendBoundedOutput(current: string, chunk: string, maxChars: number): string {
  const next = current + chunk;
  if (next.length <= maxChars) return next;
  const half = Math.floor(maxChars / 2);
  const elidedChars = next.length - half * 2;
  return `${next.slice(0, half)}\n...[${elidedChars} chars elided to bound captured output]...\n${next.slice(next.length - half)}`;
}

// Default cap for appendBoundedOutput above -- comfortably larger than any
// observed legitimate load-time diagnostic output (a 900-tensor model's
// create_tensor spam alone was ~60KB uncollapsed), small enough to bound a
// pathological per-token trace over a long generation run.
export const MAX_CAPTURED_PROCESS_OUTPUT_CHARS = 2_000_000;
