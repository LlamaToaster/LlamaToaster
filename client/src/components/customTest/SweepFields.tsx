// The sweep's own fields: sizes, layers, batches, cache types, flash attention and MTP.

import type { Dispatch, SetStateAction } from "react";
import type { GoalsConfig } from "../../goals";
import { ChipInput } from "../ChipInput";
import { SliderChipInput } from "../SliderChipInput";
import { ToggleChipGroup } from "../ToggleChipGroup";
import {
  BATCH_SIZE_PRESETS,
  CACHE_TYPES,
  field,
  FLASH_ATTN_OPTIONS,
  MTP_OPTIONS,
  type Sweep,
  UBATCH_SIZE_PRESETS,
} from "./sweepForm";
import type { SweepLimits } from "./sweepLimits";
import type { VramFitEstimate } from "./useMemoryCheck";
import { VramWarning } from "./VramWarning";

export function SweepFields({
  sweep,
  setSweep,
  goals,
  limits,
  noGpu,
  modelId,
  modelLayerCount,
  modelMtpCapable,
  mtpModelId,
  showDraftNglSlider,
  vramFitEstimate,
  lookingUpLayers,
  layerLookupMsg,
  lookupLayerCount,
}: {
  sweep: Sweep;
  setSweep: Dispatch<SetStateAction<Sweep>>;
  goals: GoalsConfig;
  limits: SweepLimits;
  noGpu: boolean;
  modelId: string;
  modelLayerCount: number | null;
  modelMtpCapable: boolean;
  mtpModelId: string;
  showDraftNglSlider: boolean;
  vramFitEstimate: VramFitEstimate | null;
  lookingUpLayers: boolean;
  layerLookupMsg: string;
  lookupLayerCount: () => Promise<void>;
}) {
  const {
    draftNglMax,
    draftNglSuggested,
    draftNglSuggestedLabel,
    nglMax,
    nglSuggested,
    nglSuggestedLabel,
    cpuMoeMax,
    cpuMoeSuggested,
    cpuMoeSuggestedLabel,
    threadsMax,
    threadsSuggested,
    threadsSuggestedLabel,
  } = limits;
  return (
    <>
      <div className="grid grid-cols-[repeat(auto-fit,minmax(220px,1fr))] gap-5 border-t border-border pt-5">
        <ChipInput
          label="Prompt length (-p)"
          hint="Prompt tokens processed before generating (the pp test). 0 disables the pp phase."
          presets={[128, 512, 1024, 2048, 4096]}
          {...field(sweep, setSweep, "n_prompt")}
        />
        <ChipInput
          label="Generation length (-n)"
          hint="Tokens generated after the prompt (the tg test). 0 disables the tg phase."
          presets={[128, 256]}
          {...field(sweep, setSweep, "n_gen")}
        />
        {/* BENCHMARKING_PLAN_V8.md §0.2 -- the depth axis. -d prefills the
            KV cache before each test, so TG measures a context already
            populated to this depth. llama-bench ONLY: llama-server has no
            KV-prefill flag, so the trigger rejects a non-zero depth on any
            server-engine configuration and names the fix. Depth values are
            anchored to the target context stated in Q2. */}
        <ChipInput
          label="KV depth (-d)"
          hint={
            goals.target_ctx != null
              ? `Tokens already in the KV cache before each test — llama-bench only. Percentages of your ${goals.target_ctx.toLocaleString()} target: ${[0.25, 0.5, 0.75].map((f) => Math.round((goals.target_ctx ?? 0) * f)).join(", ")}.`
              : "Tokens already in the KV cache before each test — llama-bench only, because llama-server has no KV-prefill flag. State a target context in Q2 to anchor the percentages."
          }
          presets={
            goals.target_ctx != null
              ? [0, ...[0.25, 0.5, 0.75].map((f) => Math.round((goals.target_ctx ?? 0) * f))]
              : [0, 4096, 16384]
          }
          value={sweep.n_depth ?? []}
          onChange={(value: number[]) => setSweep((current) => ({ ...current, n_depth: value }))}
        />
        <SliderChipInput
          label="Threads (-t)"
          hint="CPU threads used for compute — matters most on cpu or partially-offloaded runs."
          min={1}
          max={threadsMax}
          suggested={threadsSuggested}
          suggestedLabel={threadsSuggestedLabel}
          {...field(sweep, setSweep, "threads")}
        />
        <SliderChipInput
          label="GPU layers (-ngl)"
          hint="Model layers offloaded to GPU, capped to this model's real layer count once known. 0 keeps it all on CPU."
          min={0}
          max={nglMax}
          suggested={nglSuggested}
          suggestedLabel={nglSuggestedLabel}
          disabled={noGpu}
          disabledNote="This worker's build has no GPU backend, so offload is forced to 0."
          footer={
            modelId &&
            modelLayerCount == null &&
            !noGpu && (
              <div className="mt-1.5 flex items-center gap-2">
                <button
                  type="button"
                  disabled={lookingUpLayers}
                  onClick={lookupLayerCount}
                  className="text-xs font-semibold text-accent hover:underline disabled:opacity-50"
                >
                  {lookingUpLayers ? "Looking up…" : "Look up this model's real layer count"}
                </button>
                {layerLookupMsg && <span className="text-xs text-muted">{layerLookupMsg}</span>}
              </div>
            )
          }
          {...field(sweep, setSweep, "n_gpu_layers")}
        />
        <SliderChipInput
          label="MoE CPU layers (--n-cpu-moe)"
          hint="Keeps this many of the model's Mixture-of-Experts layers' expert weights on CPU RAM instead of GPU VRAM -- lets a MoE model too big for VRAM still get GPU-accelerated attention. 0 omits the flag entirely."
          min={0}
          max={cpuMoeMax}
          suggested={cpuMoeSuggested}
          suggestedLabel={cpuMoeSuggestedLabel}
          disabled={noGpu}
          disabledNote={
            noGpu ? "This worker's build has no GPU backend, so there's nothing to keep on CPU vs GPU." : undefined
          }
          {...field(sweep, setSweep, "n_cpu_moe")}
        />
        <ChipInput
          label="Batch size (-b)"
          hint="Logical batch size — max tokens grouped per prompt-eval step."
          presets={BATCH_SIZE_PRESETS}
          {...field(sweep, setSweep, "batch_size")}
        />
        <ChipInput
          label="uBatch size (-ub)"
          hint="Physical batch size — must be ≤ batch size; smaller uses less VRAM per step."
          presets={UBATCH_SIZE_PRESETS}
          {...field(sweep, setSweep, "ubatch_size")}
        />
      </div>

      {vramFitEstimate && !vramFitEstimate.fits && (
        <VramWarning vramFitEstimate={vramFitEstimate} setSweep={setSweep} />
      )}

      <div className="grid grid-cols-[repeat(auto-fit,minmax(220px,1fr))] gap-5 border-t border-border pt-5">
        <ToggleChipGroup
          label="K cache type (-ctk)"
          hint="Quantization of the K cache. Lower precision saves memory at some quality cost."
          options={CACHE_TYPES}
          {...field(sweep, setSweep, "cache_type_k")}
        />
        <ToggleChipGroup
          label="V cache type (-ctv)"
          hint="Quantization of the V cache. Lower precision saves memory at some quality cost."
          options={CACHE_TYPES}
          {...field(sweep, setSweep, "cache_type_v")}
        />
        <ToggleChipGroup
          label="Flash attention (-fa)"
          hint="Fused attention kernel — usually faster and lower-memory when the backend supports it."
          options={FLASH_ATTN_OPTIONS}
          {...field(sweep, setSweep, "flash_attn")}
        />
        <ToggleChipGroup
          label="MTP (multi-token prediction)"
          hint={
            modelMtpCapable
              ? "Speculative decoding using this model's own built-in MTP head. Runs via llama-server instead of llama-bench -- llama-bench itself has no MTP support."
              : mtpModelId
                ? "Speculative decoding using the MTP model picked above as --model-draft. Runs via llama-server instead of llama-bench."
                : "Needs either a model with its own built-in MTP head, or an MTP model (draft) picked above -- otherwise triggering with this on will fail."
          }
          options={MTP_OPTIONS}
          {...field(sweep, setSweep, "mtp")}
        />
        {showDraftNglSlider && (
          <SliderChipInput
            label="Draft GPU layers (-ngld)"
            hint="MTP draft model's own layers offloaded to GPU, independent of the base model's -ngl above."
            min={0}
            max={draftNglMax}
            suggested={draftNglSuggested}
            suggestedLabel={draftNglSuggestedLabel}
            disabled={noGpu}
            disabledNote="This worker's build has no GPU backend, so offload is forced to 0."
            {...field(sweep, setSweep, "n_gpu_layers_draft")}
          />
        )}
      </div>

      <div className="rounded-lg border border-warning/30 bg-warning-bg px-3.5 py-2.5 text-xs text-warning">
        <span className="font-semibold">Experimental — MTP (multi-token prediction).</span> Support isn't
        detected reliably for every model. Check the model's page on Hugging Face first to confirm it
        actually has MTP support (or a matching MTP/draft companion file) before turning this on --
        triggering it against an unsupported model or mismatched pairing will fail the run.
      </div>
    </>
  );
}
