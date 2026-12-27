// The questionnaire's props, and what one placement test answered.

import type { GoalsConfig } from "../../goals";
import type { PoolReading, TensorLayerBreakdown } from "../../vramEstimate";
import type { ProbeMode } from "../../../../../shared/probeLadder";

export interface GoalQuestionnaireProps {
  goals: GoalsConfig;
  onChange: (goals: GoalsConfig) => void;
  /** Clamps the target inline; undefined when the model's header never said. */
  trainedCtx?: number | null;
  /** Inputs for M1's live feasibility readout. Absent => the readout says so. */
  affordability?: {
    totalMib: number | null;
    weightsMib: number | null;
    nLayer?: number;
    nHeadKv?: number;
    headDimK?: number;
    headDimV?: number;
    nEmbd?: number;
    nHead?: number;
    slidingWindow?: number;
  };
  /** True when these values came from a preset that predates M5's goals block. */
  unset?: boolean;
  /**
   * Whether the exact-number entry beside the context slider is shown.
   * The Benchmark console hides it (the slider's own stops are the only
   * contexts its chain is meant to run), while Custom Test keeps it for hand-built
   * grids. The "don't know" reset lives OUTSIDE this block deliberately --
   * hiding it too would leave the Benchmark page no way back to
   * `target_ctx: null`, which is the target_unverified marker M3 depends on.
   */
  showCtxNumberInput?: boolean;
  /**
   * How finely the context slider is subdivided. "coarse" is the shared stop
   * list every other surface uses; "fine" interpolates between those stops.
   * Only affects what the SLIDER can express -- a probe's own granularity is
   * chosen separately on the Tested-configurations row.
   */
  ctxGranularity?: "coarse" | "fine";
  /**
   * The offload (GPU/CPU layer split) matrix paired with the context slider
   * above -- absent until a real model+worker pairing exists (matching
   * `affordability`'s own null-until-computable posture). Placement is
   * machine-specific, never part of `goals`/presets -- see Benchmark.tsx's
   * own placementStorageKey and M5's principle for why.
   */
  placement?: {
    ngl: number;
    onNglChange: (ngl: number) => void;
    /** Total layers including the output layer -- the slider's own max. */
    nglMax: number;
    /** Raw n_layer (no +1) -- only transformer layers carry a KV cache. */
    kvLayerCount: number;
    modelSizeBytes: number | null;
    /**
     * Real per-tensor weight-byte breakdown (see shared/vramEstimate.ts's
     * TensorLayerBreakdown/placeWeightBytes) -- drives an accurate fit check
     * instead of the flat per-layer average when available. Absent/null for
     * a model registered before this existed.
     */
    tensorBreakdown?: TensorLayerBreakdown | null;
    /** Non-null when the slider is locked and pinned -- see the lock rules. */
    locked: "cpu" | "unified" | null;
    vram: PoolReading;
    ram: PoolReading;
    unifiedPool: boolean;
    noGpu: boolean;
    /** A recent failed/failed_oom verify's safety margin -- see Benchmark.tsx. */
    poolHaircutFrac: number;
    /** Clears one card's own result back to untested -- purely local state. */
    onReset: (mode: ProbeMode) => void;
    /** Keyed by mode -- every card keeps its own independent result so
     * several selected modes can run concurrently without one overwriting
     * another. */
    verifyResults: Partial<Record<ProbeMode, PlacementVerifyResult>>;
    /** Fires every listed mode's probe in order (see Benchmark.tsx's
     * runModes) -- the "Run test" button's handler. Awaited sequentially so
     * batch membership is deterministic, but does NOT wait for each probe to
     * FINISH: every selected mode's own card starts polling independently
     * as soon as its trigger POST resolves, while the worker_jobs FIFO queue
     * serializes actual execution on the worker. */
    onRunModes: (modes: ProbeMode[], modeStarts: Record<ProbeMode, { ngl: number; ctx: number }>) => Promise<void>;
    /** Selected modes NOT yet fired -- runModes holds every mode but the
     * first back until that first one's own result is known (a
     * failed_unsupported outcome is model/build-wide, so the rest would just
     * re-discover the identical wall). Purely local UI state so these cards
     * can say why nothing is happening yet instead of looking inert. */
    heldModes: Set<ProbeMode>;
  };
}

export interface PlacementVerifyResult {
  ngl: number;
  ctx: number;
  testId: string;
  // "cancelled" -- a user stop mid-ladder, distinct from failed/failed_oom:
  // it means nobody let the search finish, not that the placement doesn't fit.
  // "failed_unsupported" -- llama-server rejected the model's own output the
  // same way at every placement tried (see runtimeBench.ts's
  // LlamaServerOutputError); no placement this card could pick would fix it.
  // "failed_timeout" -- the worker's own idle-timeout watchdog killed the
  // probe (see app/worker/src/bench.ts's classifyFailure); says nothing about
  // whether this placement actually fits, so ModeCard keeps it out of
  // the failedCapacity "didn't fit" bucket.
  status: "pending" | "verified" | "failed" | "failed_oom" | "failed_unsupported" | "failed_timeout" | "cancelled" | "error";
  detail?: string;
  verifiedCtxTokens?: number | null;
  mode?: ProbeMode;
  /** The winning rung's own placement and real measured usage -- see
   * Benchmark.tsx's poll effect for where this comes from. */
  measuredNgl?: number | null;
  measuredVramPeakMib?: number | null;
  measuredRamPeakMib?: number | null;
  /** When this card's Test was clicked -- epoch ms, shown compactly next to
   * the run link so a tested card names both what it found and when. */
  testedAt?: number;
  /** The in-flight run_item's own live detail text (e.g. "probe load 5: ctx
   * 16,384 / 49 layers"), refreshed by Benchmark.tsx's poll while status is
   * still "pending" -- see app/worker/src/jobs/probe.ts's sendTick call in
   * executeRunProbeJob. Absent until the worker's first tick lands. */
  liveDetail?: string;
  /** Scheduled (queued behind an earlier batch member, not yet claimed) vs
   * actually running -- only meaningful while status is "pending". See
   * ModeCard's own dot rendering. */
  runStatus?: "scheduled" | "running";
  /**
   * The frontier mode's real answer: the settled (ctx, layers) points, in
   * ascending context order. Absent for every other mode, which answer with a
   * single placement.
   *
   * The card cannot be summarised by "the winning rung" when a whole curve was
   * measured. The stored ceiling is the largest context that passed, and on a
   * machine where context is expensive that is frequently the rung with NO
   * layers on the GPU -- a true statement, and a useless headline, and worse as
   * something to apply to the sliders. With the curve here the card can name
   * both ends and apply the point that matches the context the user is actually
   * aiming at.
   */
  curve?: { ctx: number; ngl: number }[];
  /**
   * The second target -- the most offload whose llama.cpp GPU claim stayed
   * below the free VRAM --list-devices reported: one placement for Targets,
   * a curve for the Wizard. Absent when the probe had no such reading. The
   * fields above are the first target (no spill).
   */
  fit?: { ctx: number; ngl: number } | null;
  fitCurve?: { ctx: number; ngl: number }[];
  /** The Wizard's load budget ran out before this context was settled; the
   * curves above end below it. Null or absent when the search finished. */
  unfinishedFrom?: number | null;
}

/** Which of a probe's two answers to put on the sliders. */
export type ApplyTarget = "clean" | "fit";
