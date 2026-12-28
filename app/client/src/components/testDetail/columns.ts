// The columns of a test's result tables, with the text shown on hover.

interface ColDef {
  label: string;
  description?: string;
  sortKey?: string;
  // Explicit left/right padding override for columns needing asymmetric
  // spacing -- e.g. n_prompt/threads pull their right edge in tight to the
  // column that immediately follows (n_gen/ngl), which pulls its own left
  // edge in to match, collapsing the visual gap between the pair without
  // touching padding on either column's *other* side. Defaults to the
  // standard px-2 when omitted.
  padX?: string;
  // Groups this column under a shared "RAM"/"VRAM" super-header (see the
  // two-row <thead> in the component below) instead of its own full-width
  // header cell -- lets ram/vram_* columns drop the repeated "ram "/"vram "
  // prefix from their own label ("free" instead of "ram free"), which is
  // what keeps this already-26-column table narrow enough to fit a 1920px
  // window without a horizontal scrollbar (the un-abbreviated labels were
  // the single biggest contributor to table width, wider than any cell's
  // actual content).
  group?: "ram" | "vram";
}

// One merged table, visible in full as soon as a run is triggered (items are
// pre-created 'queued' for the whole sweep -- see app/server/src/routes/tests/trigger.ts's
// trigger handler), instead of a separate live "Tests" table and a final
// "Results" table that only grew rows as tests completed. `sortKey` is
// omitted for columns that aren't meaningfully sortable ("live t/s" is a
// transient in-flight reading, "detail" is free text/error prose). Each
// row's own status is shown as a color strip beneath it, not a column --
// see the always-rendered indicator row below the main <tr>.
export const MERGED_COLUMN_DEFS: ColDef[] = [
  { label: "#", description: "Position of this combination within the sweep.", sortKey: "idx" },
  {
    label: "detail",
    description:
      'Current action / progress text, or a short status ("stopped with an error", "done — warning", ...) if this test hit one -- hover the cell for the actual error/warning message.',
  },
  {
    label: "test",
    description: "pp = prompt processing, tg = text generation, pg = both in one llama-bench call.",
    sortKey: "test",
  },
  {
    label: "n_prompt",
    description: "-p — prompt tokens processed before generating.",
    sortKey: "n_prompt",
    padX: "!pl-1 !pr-0.5",
  },
  { label: "n_gen", description: "-n — tokens generated after the prompt.", sortKey: "n_gen", padX: "!pl-0.5 !pr-1" },
  { label: "threads", description: "-t — CPU threads used for compute.", sortKey: "threads", padX: "!pl-1 !pr-0.5" },
  {
    label: "ngl",
    description: "-ngl — model layers offloaded to GPU (999 = all, i.e. the requested value).",
    sortKey: "ngl",
    padX: "!pl-0.5 !pr-1",
  },
  {
    label: "offload",
    description:
      "Base model: layers actually loaded onto the GPU / this model's total transformer layer count, both read from llama.cpp's own runtime output (not calculated) — loaded may be less than ngl if the model has fewer layers than requested. " +
      "When llama.cpp's own post-allocation buffer report contradicts the claim, the cell shows the actually-GPU-resident estimate instead (~N/total, highlighted yellow) — the claim is the scheduler's plan, the estimate is where the weights really landed. " +
      "On an MTP row this is always the base model's own figures, never the draft model's — see the ngld column for the draft's.",
    sortKey: "layers_loaded",
  },
  {
    label: "cpu_moe",
    description:
      "--n-cpu-moe — Mixture-of-Experts layers whose expert weights were kept on CPU RAM instead of GPU VRAM, independent of ngl above. 0 = flag omitted entirely. Request-only: llama.cpp prints no runtime confirmation line for this the way it does for the offload column.",
    sortKey: "cpu_moe",
  },
  { label: "batch", description: "-b — logical batch size for prompt processing.", sortKey: "batch" },
  { label: "ubatch", description: "-ub — physical batch size (must be ≤ batch size).", sortKey: "ubatch" },
  { label: "ctk", description: "-ctk — K cache quantization type.", sortKey: "ctk" },
  { label: "ctv", description: "-ctv — V cache quantization type.", sortKey: "ctv" },
  { label: "fa", description: "-fa — flash attention kernel, on or off.", sortKey: "fa" },
  {
    label: "mtp",
    description:
      'Multi-token-prediction speculative decoding, on or off. An "on" combination runs via llama-server instead of llama-bench, since llama-bench itself has no MTP support. ' +
      "When on, also shows the draft head's acceptance rate (accepted/drafted tokens from llama-server's /metrics, tg test only) -- hover for the raw counts.",
    sortKey: "mtp",
  },
  {
    label: "ngld",
    description:
      '-ngld — MTP draft model\'s own layers offloaded to GPU, independent of ngl above (the requested value). Only meaningful for an "on" mtp combination with a separate --model-draft file — see the offload d column for what was actually loaded.',
    sortKey: "ngld",
  },
  {
    label: "offload d",
    description:
      "Draft model: layers actually loaded onto the GPU / this model's total transformer layer count, both read from llama.cpp's own runtime output (not calculated) — loaded may be less than ngld if the draft model has fewer layers than requested. " +
      "When llama.cpp's own post-allocation buffer report contradicts the claim, the cell shows the actually-GPU-resident estimate instead (~N/total, highlighted yellow). " +
      'Only meaningful for an "on" mtp combination with a separate --model-draft file.',
    sortKey: "layers_loaded_draft",
  },
  {
    label: "PP tok/s",
    description:
      "Prompt processing (prefill) speed. While running this shows the live current value (blue); once finished, the average across repeats — hover for stddev.",
    sortKey: "pp_tps",
  },
  {
    label: "TG tok/s",
    description:
      "Generation (decode) speed. While running this shows the live current value (blue); once finished, the average across repeats — hover for stddev.",
    sortKey: "tg_tps",
  },
  {
    label: "TTFT",
    description:
      "Time to first token. On llama-server rows this is MEASURED from the streamed response (p50/p95 across the item's requests, or a single-shot cold reading on a context-curve point, which is labelled as such). On llama-bench rows there is no request lifecycle, so it falls back to the derived prompt tokens ÷ PP speed and says so.",
    sortKey: "ttft",
  },
  {
    label: "E2E",
    description:
      "Mean end-to-end request latency, measured on the llama-server path only. Blank on llama-bench rows, which have no request to time.",
    sortKey: "e2e",
  },
  {
    label: "clock min",
    description:
      "The lowest GPU shader clock sampled during this item's timed work, on the same ~6 s cadence as VRAM. Blank where the platform exposes no sensor; the machine card declares that up front.",
    sortKey: "clock_min",
  },
  {
    label: "temp max",
    description: "M6 — peak adapter temperature during this item. Blank where the platform exposes no sensor.",
    sortKey: "temp_max",
  },
  {
    label: "free",
    description: "Free system RAM immediately before this test started.",
    sortKey: "ram_free",
    group: "ram",
  },
  {
    label: "used avg",
    description:
      "Whole-system RAM in use (all processes combined) averaged over this test -- distinct from proc avg, which is only this benchmark process.",
    sortKey: "ram_used_avg",
    group: "ram",
  },
  {
    label: "used max",
    description: "Peak whole-system RAM in use (all processes combined) during this test.",
    sortKey: "ram_used_max",
    group: "ram",
  },
  {
    label: "proc avg",
    description: "Average RAM used by this benchmark process alone while this test ran.",
    sortKey: "ram_avg",
    group: "ram",
  },
  {
    label: "proc max",
    description: "Peak RAM used by this benchmark process alone during this test.",
    sortKey: "ram_max",
    group: "ram",
  },
  {
    label: "total",
    description: "Total GPU memory (VRAM) capacity reported by the backend.",
    sortKey: "vram_total",
    group: "vram",
  },
  {
    label: "free",
    description: "Free GPU memory immediately before this test started (best-effort).",
    sortKey: "vram_free",
    group: "vram",
  },
  {
    label: "used avg",
    description:
      "Whole-GPU VRAM in use (every process on the GPU combined -- the desktop and other apps included) averaged over this test.",
    sortKey: "vram_used_avg",
    group: "vram",
  },
  {
    label: "used max",
    description: "Peak whole-GPU VRAM in use (every process on the GPU combined) during this test.",
    sortKey: "vram_used_max",
    group: "vram",
  },
  {
    label: "proc avg",
    description:
      "Average VRAM used by this benchmark process alone while this test ran — only available where the driver exposes per-process GPU memory (nvidia-smi, Windows GPU Process Memory, rocm-smi --showpids).",
    sortKey: "vram_proc_avg",
    group: "vram",
  },
  {
    label: "proc max",
    description: "Peak VRAM used by this benchmark process alone during this test.",
    sortKey: "vram_proc_max",
    group: "vram",
  },
];

// The two grouped super-header cells' own descriptions, shown on hover over
// "RAM"/"VRAM" themselves -- distinct from each sub-column's own tooltip.
export const MEMORY_GROUP_DESCRIPTIONS: Record<"ram" | "vram", string> = {
  ram: "System RAM (main memory), sampled around this test.",
  vram: "GPU memory (VRAM), sampled around this test -- see the individual worker/backend for how directly this is measured.",
};

// Split once, at module scope, into the plain single-row header cells vs. the
// two memory groups that share a "RAM"/"VRAM" super-header (see the two-row
// <thead> below).
export const PRIMARY_COLUMN_DEFS = MERGED_COLUMN_DEFS.filter((c) => !c.group);
export const RAM_COLUMN_DEFS = MERGED_COLUMN_DEFS.filter((c) => c.group === "ram");
export const VRAM_COLUMN_DEFS = MERGED_COLUMN_DEFS.filter((c) => c.group === "vram");

export const LEGACY_COLUMN_DESCRIPTIONS: Record<string, string> = {
  test: "pp = prompt processing, tg = text generation, pg = both in one llama-bench call.",
  n_prompt: "-p — prompt tokens processed before generating.",
  n_gen: "-n — tokens generated after the prompt.",
  threads: "-t — CPU threads used for compute.",
  ngl: "-ngl — model layers offloaded to GPU (999 = all).",
  batch: "-b — logical batch size for prompt processing.",
  ubatch: "-ub — physical batch size (must be ≤ batch size).",
  ctk: "-ctk — K cache quantization type.",
  ctv: "-ctv — V cache quantization type.",
  fa: "-fa — flash attention kernel, on or off.",
  "avg tps": "Average tokens/second across all repeats, as reported by llama-bench.",
  stddev: "Standard deviation of tokens/second across repeats — lower is more consistent.",
  "ram MiB": "Peak RAM used by the process during this test.",
  "vram MiB": "Peak GPU memory used during this test (best-effort — n/a if not measurable on this box).",
};
