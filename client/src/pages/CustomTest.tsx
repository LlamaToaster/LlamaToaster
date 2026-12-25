import { type FormEvent, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { macosMajor, metalBudgetNote } from "../../../shared/metalBudget";
import { api } from "../api/client";
import { useRocmSupport } from "../api/useRocmSupport";
import { useWorkerStatuses } from "../api/useWorkerStatus";
import { DraftModelPicker } from "../components/customTest/DraftModelPicker";
import { GpuPicker } from "../components/customTest/GpuPicker";
import { GridSummary } from "../components/customTest/GridSummary";
import { RawJsonEditor } from "../components/customTest/RawJsonEditor";
import {
  loadRememberedGoals,
  loadRememberedSweep,
  rememberGoals,
  rememberSweep,
} from "../components/customTest/remembered";
import { RepeatsField } from "../components/customTest/RepeatsField";
import { SweepFields } from "../components/customTest/SweepFields";
import { EMPTY_SWEEP, inputCls, type Sweep } from "../components/customTest/sweepForm";
import { sweepLimits } from "../components/customTest/sweepLimits";
import { useGpuChoice } from "../components/customTest/useGpuChoice";
import { useMemoryCheck } from "../components/customTest/useMemoryCheck";
import { useSweepPrice } from "../components/customTest/useSweepPrice";
import { useTestSelection } from "../components/customTest/useTestSelection";
import { WorkflowButtons } from "../components/customTest/WorkflowButtons";
import { GoalQuestionnaire } from "../components/GoalQuestionnaire";
import { ModelPicker } from "../components/ModelPicker";
import { defaultGoals, goalsEqualDefaults, type GoalsConfig } from "../goals";
import { estimateVramNeededMib } from "../vramEstimate";

export function CustomTest() {
  const { order: workerOrder, status: workerStatus } = useWorkerStatuses();
  const rocmSupport = useRocmSupport();
  const {
    models,
    setModels,
    modelId,
    mtpModelId,
    setMtpModelId,
    workerId,
    setWorkerId,
    hfUpdates,
    unreachableLocationWorkers,
    presentModels,
    handleModelSelect,
  } = useTestSelection(workerOrder);
  const [sweep, setSweep] = useState<Sweep>(EMPTY_SWEEP);
  // M2 -- the questionnaire's answers. Kept beside the sweep and saved with
  // it (M5: goals are intent about the WORKLOAD, not a property of a machine,
  // so they travel with presets exactly like grids do). `goalsUnset` marks a
  // preset saved before this existed: the controls show defaults, MARKED as
  // unset, and no answers are fabricated.
  const [goals, setGoals] = useState<GoalsConfig>(defaultGoals());
  const [goalsUnset, setGoalsUnset] = useState(true);
  const [msg, setMsg] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [lastRunId, setLastRunId] = useState("");
  const [lookingUpLayers, setLookingUpLayers] = useState(false);
  const [layerLookupMsg, setLayerLookupMsg] = useState("");

  // Hardware/layer-count context for the selected pairing -- drives the
  // GPU-layers and threads sliders below. Best-effort: hardware is only
  // known once that worker's own /llama-cpp+/hardware fetch resolves (see
  // useWorkerStatuses), and a model's layer count is only known if it was
  // downloaded through this app after GGUF parsing existed (worker/src/gguf.ts).
  const selectedModel = models.find((m) => m.id === modelId);
  const modelLayerCount = typeof selectedModel?.metadata.n_layer === "number" ? selectedModel.metadata.n_layer : null;

  // MTP context -- see shared/types.ts's ModelMetadata for what these mean.
  // A model with its own mtp_layers is self-sufficient (Qwen-style); one
  // without needs an explicit --model-draft companion picked from a draft
  // model registered from the same hf_repo (Gemma-4-style, see
  // isMtpDraftModel). The base-model dropdown above excludes draft models
  // entirely -- they're not standalone-benchmarkable. Both the companion
  // picker and the on/off toggle below are shown unconditionally once a
  // model is picked (rather than only for models auto-detected as
  // MTP-capable) since that detection is best-effort -- see the warning
  // notice next to the toggle.
  const modelMtpCapable = typeof selectedModel?.metadata.mtp_layers === "number" && selectedModel.metadata.mtp_layers > 0;
  const showMtpModelPicker = Boolean(modelId);

  const selectedWorker = workerId ? workerStatus[workerId] : undefined;
  const workerHardware = selectedWorker?.hardware ?? undefined;
  const workerPlatform = selectedWorker?.platform ?? undefined;
  const workerDefaultBackend = selectedWorker?.backend ?? undefined;
  // Prefer the directly-detected GPU list once hardware has loaded; until
  // then fall back to the worker's configured backend (already inline on
  // every Worker, no separate fetch needed) since a "cpu" backend build
  // ignores -ngl regardless of what's physically in the box.
  const noGpu = workerHardware ? workerHardware.gpu.length === 0 : workerDefaultBackend === "cpu";
  const gpu = useGpuChoice(workerId, workerHardware, workerDefaultBackend);

  // The draft/MTP model's own layers ride alongside -ngl but are offloaded
  // independently of it, via llama-server's own -ngld/--n-gpu-layers-draft
  // (confirmed live against the installed build's --help -- see
  // worker/src/serverBench.ts's buildArgs) -- hence its own slider below
  // rather than folding it into the base model's -ngl range. Qwen-style
  // self-sufficient models (modelMtpCapable) fold their MTP head into the
  // same file's own n_layer already, so there's no separate draft model or
  // slider for them at all.
  const selectedMtpDraftModel = mtpModelId ? presentModels.find((m) => m.id === mtpModelId) : undefined;
  const limits = sweepLimits({ noGpu, modelLayerCount, selectedMtpDraftModel, workerHardware });
  const { baseLayerCount, draftLayerCount, nglMax, threadsMax } = limits;
  const mtpSelected = sweep.mtp.includes("on") && (modelMtpCapable || Boolean(mtpModelId));
  const showDraftNglSlider = mtpSelected && !modelMtpCapable && Boolean(mtpModelId);

  const { liveVram, metalLimit, vramFitEstimate } = useMemoryCheck({
    workerId,
    workerHardware,
    selectedModel,
    baseLayerCount,
    sweep,
  });

  // Once a specific model+worker pairing is picked, swap in whatever sweep
  // was last triggered for that exact pairing -- or a blank sweep if this
  // pairing has never been run, rather than leaving the previous selection's
  // values in place unnoticed or showing opinionated numbers nobody chose.
  // The GPU-layers/threads sliders still surface a contextual recommendation
  // via their "Suggested: X" label/handle position, but nothing is added to
  // the sweep's actual value chips until the user picks a preset or hits Add.
  useEffect(() => {
    if (!modelId || !workerId) {
      setSweep(EMPTY_SWEEP);
      return;
    }
    const remembered = loadRememberedSweep(modelId, workerId);
    if (remembered) {
      setSweep(remembered);
      // M5 -- a legacy preset lacks the goals key: treat goals as UNSET
      // (defaults, marked) rather than inventing answers the user never gave.
      const rememberedGoals = loadRememberedGoals(modelId, workerId);
      setGoals(rememberedGoals ?? defaultGoals());
      setGoalsUnset(rememberedGoals == null);
      return;
    }
    setGoals(defaultGoals());
    setGoalsUnset(true);
    // No remembered sweep: seed sensible defaults so the form is submittable.
    // CPU-only workers: n_gpu_layers must be 0 (input is disabled).
    // GPU workers: offer 0 and max (offload everything) as starting points.
    const baseSweep = { ...EMPTY_SWEEP };
    baseSweep.n_prompt = [512];
    baseSweep.n_gen = [128];
    baseSweep.threads = [4];
    baseSweep.batch_size = [512];
    baseSweep.ubatch_size = [512];
    baseSweep.cache_type_k = ["q8_0"];
    baseSweep.cache_type_v = ["q8_0"];
    baseSweep.flash_attn = ["on"];
    baseSweep.mtp = ["off"];
    if (noGpu) {
      baseSweep.n_gpu_layers = [0];
    } else {
      baseSweep.n_gpu_layers = [0, nglMax];
    }
    // Always seeded inert (0), never a "try both" [0, max] pair like
    // n_gpu_layers above -- unlike full GPU offload, there's no sensible
    // universal "on" default for MoE-CPU-offload to suggest trying, so the
    // control just starts inert as a manual knob the user can raise for a
    // MoE model that won't fit in VRAM.
    baseSweep.n_cpu_moe = [0];
    // Placeholder until a draft model is actually picked (mtpModelId isn't
    // known yet at this point -- it's reset separately, see the effect
    // above) -- the draftLayerCount effect below upgrades this to a real
    // "offload everything" default once one is. [0] rather than [] so the
    // form stays submittable even if MTP/draft never gets touched at all.
    baseSweep.n_gpu_layers_draft = [0];
    setSweep(baseSweep);
  }, [modelId, workerId, noGpu, nglMax]);

  // Mirrors lookupLayerCount's "only fill in if the user hasn't customized
  // it yet" posture, but automatic rather than button-triggered: fires the
  // moment a draft model's layer count becomes known (picked just now, or
  // already known when a remembered sweep restored mtpModelId). Only
  // replaces the untouched [0] placeholder from baseSweep/sanitizeSweep
  // above -- never overwrites a value the user (or a remembered sweep) has
  // actually set.
  useEffect(() => {
    if (draftLayerCount == null) return;
    setSweep((s) =>
      s.n_gpu_layers_draft.length === 1 && s.n_gpu_layers_draft[0] === 0
        ? { ...s, n_gpu_layers_draft: [draftLayerCount] }
        : s
    );
  }, [draftLayerCount]);

  function setField<K extends keyof Sweep>(key: K, value: Sweep[K]) {
    setSweep((s) => ({ ...s, [key]: value }));
  }

  // Backfills n_layer for a model registered before GGUF parsing existed --
  // asks every configured worker for whichever of them already has the file
  // (see server/src/routes/models.ts) rather than re-downloading anything.
  async function lookupLayerCount() {
    if (!modelId) return;
    setLookingUpLayers(true);
    setLayerLookupMsg("");
    try {
      const res = await api.backfillModelLayerCount(modelId);
      setModels(await api.listModels());
      if (res.n_layer == null) {
        setLayerLookupMsg("Not found on any configured worker yet.");
      } else {
        setLayerLookupMsg("");
        // Only fill in the sweep's GPU-layers chips if the user hasn't added
        // any yet -- never overwrite values they've already customized.
        setSweep((s) => (s.n_gpu_layers.length === 0 ? { ...s, n_gpu_layers: [res.n_layer as number] } : s));
      }
    } catch (err) {
      setLayerLookupMsg(`Error: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setLookingUpLayers(false);
    }
  }

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    if (!modelId || !workerId) {
      setMsg("Pick a model and a worker first");
      return;
    }
    setSubmitting(true);
    setMsg("Queuing…");
    try {
      const run = await api.triggerTest({
        model_id: modelId,
        worker_id: workerId,
        mtp_model_id: mtpModelId || undefined,
        main_gpu: gpu.mainGpuForSubmit,
        main_gpu_backend: gpu.gpuOverrideBackend,
        sweep,
        // M2's "skippable by construction": an untouched questionnaire sends
        // NO goals key at all, making the payload byte-identical to what this
        // page sent before the amendment existed.
        goals: goalsEqualDefaults(goals) && goalsUnset ? undefined : goals,
      });
      rememberSweep(modelId, workerId, sweep);
      rememberGoals(modelId, workerId, goals);
      setLastRunId(run.id);
      // Every trigger comes back 'scheduled' now -- it only flips to
      // 'running' once the worker actually claims the job off its queue
      // (MULTIUSER_PLAN.md §1.12/§1.13), which can take up to one queue-poll
      // cycle even for an idle machine.
      setMsg("Test scheduled ✓");
    } catch (err) {
      setMsg(`Error: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setSubmitting(false);
    }
  }

  const price = useSweepPrice(modelId, workerId, sweep);

  return (
    <div>
      <nav aria-label="Breadcrumb" className="mb-2 text-sm text-muted">
        <ol className="m-0 flex list-none flex-wrap gap-2 p-0">
          <li>
            <Link to="/benchmark" className="text-accent">
              New test
            </Link>
          </li>
          <li aria-hidden="true">›</li>
          <li aria-current="page" className="text-fg-2">
            Custom test
          </li>
        </ol>
      </nav>
      <h1 className="m-0 font-display text-[32px] font-semibold leading-tight text-fg">Custom test</h1>
      <p className="mt-1 max-w-2xl text-fg-2">
        One grid, every value yours. Every combination of the values below is expanded into one llama-bench sweep,
        averaged over the repeat count.
      </p>
      {metalLimit && (
        <p className="mt-1 max-w-2xl text-sm text-muted">
          GPU memory limit on this Mac: {Math.round(metalLimit.mib / 1024)} GB{metalLimit.source === "estimate" ? " (estimate)" : ""}.{" "}
          {metalBudgetNote(metalLimit.source, macosMajor(workerHardware?.os?.name))}
        </p>
      )}

      <form onSubmit={handleSubmit} className="mt-6 flex flex-col gap-6">
        {/* M2 -- captured BEFORE the grid is built: everything downstream
            (scoring weights, the KV axis, depth anchoring, which cards exist
            at completion) derives from these answers. */}
        <GoalQuestionnaire
          goals={goals}
          onChange={(next) => {
            setGoals(next);
            setGoalsUnset(false);
          }}
          trainedCtx={typeof selectedModel?.metadata.trained_ctx === "number" ? selectedModel.metadata.trained_ctx : null}
          unset={goalsUnset}
          // Hand-built grids live here, so this slider subdivides between the
          // shared stops -- and the exact-number entry stays, unlike on the
          // Benchmark console.
          ctxGranularity="fine"
          affordability={{
            totalMib: metalLimit?.mib ?? liveVram?.gpu_memory_total_mib ?? null,
            weightsMib:
              selectedModel && baseLayerCount != null
                ? estimateVramNeededMib({
                    modelSizeBytes: selectedModel.size_bytes,
                    totalModelLayers: baseLayerCount,
                    requestedNgl: Math.max(...(sweep.n_gpu_layers.length > 0 ? sweep.n_gpu_layers : [0])),
                    nCpuMoe: sweep.n_cpu_moe.length > 0 ? Math.min(...sweep.n_cpu_moe) : 0,
                    tensorBreakdown: selectedModel.metadata.tensor_layer_bytes ?? null,
                  })
                : null,
            nLayer: selectedModel?.metadata.n_layer,
            nHeadKv: selectedModel?.metadata.n_head_kv,
            headDimK: selectedModel?.metadata.head_dim_k,
            headDimV: selectedModel?.metadata.head_dim_v,
            nEmbd: selectedModel?.metadata.n_embd,
            nHead: selectedModel?.metadata.n_head,
            slidingWindow: selectedModel?.metadata.sliding_window,
          }}
        />

        <div className="flex flex-wrap gap-4">
          <label className="flex flex-col gap-1.5 text-sm">
            <span className="text-muted">Worker</span>
            <select
              value={workerId}
              onChange={(e) => setWorkerId(e.target.value)}
              className={`${inputCls} w-48`}
            >
              <option value="" disabled>
                select…
              </option>
              {workerOrder.map((id) => (
                <option key={id} value={id}>
                  {workerStatus[id]?.displayName ?? id}
                </option>
              ))}
            </select>
          </label>
          {gpu.showGpuPicker && (
            <GpuPicker
              gpu={gpu}
              workerPlatform={workerPlatform}
              workerDefaultBackend={workerDefaultBackend}
              workerHardware={workerHardware}
              rocmSupport={rocmSupport}
            />
          )}
          <ModelPicker
            models={presentModels}
            value={modelId}
            mtpValue={mtpModelId}
            onSelect={handleModelSelect}
            hfUpdates={hfUpdates}
            className="w-[26rem]"
          />
          {showMtpModelPicker && (
            <DraftModelPicker
              presentModels={presentModels}
              selectedModel={selectedModel}
              mtpModelId={mtpModelId}
              setMtpModelId={setMtpModelId}
            />
          )}
        </div>

        {workerId && unreachableLocationWorkers.includes(workerId) && (
          <p className="-mt-2 text-xs text-warning">
            Couldn't check what's on {selectedWorker?.displayName ?? "this machine"} -- its models aren't shown
            below until that's confirmed, even if they're actually still there.
          </p>
        )}

        {!modelId && (
          <p className="-mt-2 text-sm text-muted">Select a model to configure sweep parameters.</p>
        )}

        <fieldset
          disabled={!modelId}
          className={`flex min-w-0 flex-col gap-6 border-0 p-0 m-0 ${
            modelId ? "" : "pointer-events-none opacity-50"
          }`}
        >
          <SweepFields
            sweep={sweep}
            setSweep={setSweep}
            goals={goals}
            limits={limits}
            noGpu={noGpu}
            modelId={modelId}
            modelLayerCount={modelLayerCount}
            modelMtpCapable={modelMtpCapable}
            mtpModelId={mtpModelId}
            showDraftNglSlider={showDraftNglSlider}
            vramFitEstimate={vramFitEstimate}
            lookingUpLayers={lookingUpLayers}
            layerLookupMsg={layerLookupMsg}
            lookupLayerCount={lookupLayerCount}
          />
          <RepeatsField sweep={sweep} setField={setField} />
          <RawJsonEditor modelId={modelId} sweep={sweep} setSweep={setSweep} />
        </fieldset>

        <WorkflowButtons
          goals={goals}
          sweep={sweep}
          setSweep={setSweep}
          threadsMax={threadsMax}
          modelId={modelId}
          workerId={workerId}
          setLastRunId={setLastRunId}
        />

        <GridSummary goals={goals} price={price} />

        <div className="flex items-center gap-4">
          <button
            type="submit"
            disabled={submitting}
            className="rounded-lg bg-accent px-5 py-2 text-sm font-semibold text-accent-fg disabled:opacity-50"
          >
            Trigger test
          </button>
          {msg && <span className="text-sm text-muted">{msg}</span>}
          {lastRunId && (
            <Link to={`/tests/${lastRunId}`} className="text-sm text-accent hover:underline">
              View test →
            </Link>
          )}
        </div>
      </form>
    </div>
  );
}
