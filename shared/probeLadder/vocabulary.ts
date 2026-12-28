// The context test's public vocabulary: modes, limits, rungs, attempts and
// the shapes probeOutcome reads and returns (see probeLadder.ts).

/**
 * frontier -- the Wizard: both targets at every context stop, smallest first.
 * keep_context -- Targets with context pinned: both targets on the layer axis.
 * fixed_offload -- Targets with layers pinned: both targets on the context axis.
 * custom -- Targets with both pinned: one load.
 */
export type ProbeMode = "frontier" | "keep_context" | "fixed_offload" | "custom";

/** Still accepted on the wire so older clients and stored configs validate;
 * the search no longer has a finer setting and ignores it. */
export type ProbeGranularity = "basic" | "fine";

export const PROBE_MODES: readonly ProbeMode[] = ["frontier", "keep_context", "fixed_offload", "custom"];
export const PROBE_GRANULARITIES: readonly ProbeGranularity[] = ["basic", "fine"];

export function isProbeMode(value: unknown): value is ProbeMode {
  return typeof value === "string" && (PROBE_MODES as readonly string[]).includes(value);
}

export function isProbeGranularity(value: unknown): value is ProbeGranularity {
  return typeof value === "string" && (PROBE_GRANULARITIES as readonly string[]).includes(value);
}

/**
 * Nothing is ever probed below this. Deliberately ABOVE the server's absolute
 * MIN_PROBE_CTX (256, routes/measurements.ts): that bound stays where it is so
 * rows written before this ladder existed still validate, while the ladder
 * itself refuses to spend a real model load proving a context nobody would run.
 */
export const PROBE_LADDER_MIN_CTX = 1024;

/**
 * Default ceiling on loads per probe. Admin-configurable at runtime
 * (AppSettings.probeMaxLoads, propagated over the worker heartbeat); the server
 * enforces the live value independently. Raised from 24 when controls and the
 * per-context target 1 search arrived. A full Wizard curve took 46 loads on the
 * RX 6600 XT with Qwen3.6-35B-A3B.
 */
export const PROBE_MAX_LOADS = 40;

/**
 * The anchor's layer count: every spill verdict is growth over a load of the
 * model at this many layers and the smallest context (shared/gpuSpill.ts
 * measureGrowthSpill). One layer, never zero: the process's shared memory jumps
 * by about a gigabyte with the first layer on the GPU, overhead no later load
 * should be charged with.
 */
export const PROBE_ANCHOR_NGL = 1;

/**
 * The request every full load runs, whatever context it allocates. It exists to
 * prove the configuration generates at all (a load that generates nothing
 * fails) and to put work on the GPU while its memory is traced -- not to
 * measure speed, which it is far too short to do.
 *
 * Measured on an RX 6600 XT (27B, ngl 18, 64k context): generation length
 * moved no memory reading at 10, 128 or 1024 tokens, and every prompt from 10
 * to 512 tokens landed on the same level, about 25 MiB of GPU memory and
 * 190 MiB of RAM over the idle load. From 1024 tokens up it was about 72 MiB
 * and 390 MiB, flat all the way to 65000. So every load undercounts that
 * difference; it buys a request of seconds instead of a minute. A longer
 * prompt below 1024 tokens would buy nothing, since it lands on the same level.
 *
 * No prefill rate is kept: a 16-token prompt is timed almost entirely on
 * first-request setup (measured 1.3 t/s against ~20 t/s at 128+ tokens).
 */
export const PROBE_PROMPT_TOKENS = 16;
export const PROBE_GEN_TOKENS = 16;

export interface LadderRung {
  ctx: number;
  ngl: number;
}

export interface LadderAttempt extends LadderRung {
  /** Target 1's verdict for this load: it loaded, generated, and its measured
   * spill stayed within the counter's own movement. */
  ok: boolean;
  /**
   * Whether this load's GPU memory placement was measured (llama.cpp's buffer
   * report against a per-process VRAM reading). A clean verdict without it
   * means "it loaded" and nothing about where the memory went.
   */
  placementJudged?: boolean;
  /**
   * Target 2's verdict: llama.cpp's GPU claim stayed below the free VRAM
   * --list-devices reported (claimFitsFree). Null or absent where either figure
   * is missing.
   */
  fitsFree?: boolean | null;
  /** Everything llama.cpp reported placing on GPU devices, MiB -- what
   * predictFitNgl extrapolates from. */
  claimedMib?: number | null;
  /**
   * The load failed for a reason that says nothing about memory: the server
   * never became ready in time, or died without an out-of-memory signature.
   * Target 2 ignores it (no fit or miss is carried from it); target 1 still
   * treats it as not clean, since nothing clean was observed there.
   */
  inconclusive?: boolean;
}

/**
 * Target 2's verdict for one load. `loaded` is whether the load ran far enough
 * to report its buffers at all: one that died first claimed more than it could
 * get, so it does not fit; one that ran without printing buffers (an older
 * build) is unknown rather than a failure.
 */
export function claimFitsFree(input: {
  claimedMib: number | null | undefined;
  freeMib: number | null | undefined;
  loaded: boolean;
}): boolean | null {
  if (input.freeMib == null) return null;
  if (input.claimedMib == null) return input.loaded ? null : false;
  return input.claimedMib < input.freeMib;
}

/**
 * Target 2's verdict device by device: every device llama.cpp put buffers on
 * must have claimed less than its own free memory. Summing instead lets one
 * device's spare room hide another's overflow -- most often an integrated GPU,
 * whose "free" is mostly shared system RAM, masking a discrete card that is
 * already full. Null when either side is missing, or a used device was not
 * listed by --list-devices.
 */
export function claimFitsFreeByDevice(
  claimByDevice: Record<string, number> | null | undefined,
  freeByDevice: Record<string, number> | null | undefined
): boolean | null {
  if (!claimByDevice || !freeByDevice) return null;
  const used = Object.entries(claimByDevice).filter(([, mib]) => mib > 0);
  if (used.length === 0) return null;
  for (const [device, mib] of used) {
    const free = freeByDevice[device];
    if (free == null) return null;
    if (mib >= free) return false;
  }
  return true;
}

/** How one boundary at one context was settled. */
export interface BoundaryState {
  /** The answer: a layer count (or a context, on fixed_offload's axis). Null
   * when nothing qualifies -- or, while unresolved, nothing known to yet. */
  value: number | null;
  resolved: boolean;
  /** "measured" -- loads at this context decided it. "implied" -- settled
   * without one (a ceiling of 0 from the context below, or nothing fitting
   * there). "unmeasured" -- still open when the probe stopped. */
  source: "measured" | "implied" | "unmeasured";
}

/** Target 1 plus the state of its control load. */
export interface CleanState extends BoundaryState {
  /** "confirmed" -- a second load of the answer was clean too. "pending" --
   * only loaded once so far. "none" -- no answer to control. */
  control: "confirmed" | "pending" | "none";
  /** The answer's placement was measured on every load of it (see
   * LadderAttempt.placementJudged). False means "it loaded" only. */
  judged: boolean;
}

export interface LadderInput {
  mode: ProbeMode;
  /**
   * Spill is judged as growth over an anchor: before any search, every mode
   * loads the anchor point (PROBE_ANCHOR_NGL layers, the smallest context)
   * twice. A probe recorded before anchors existed leaves this unset, so its
   * rows still resolve the way they were searched.
   */
  anchored?: boolean;
  candidateCtx: number;
  candidateNgl: number;
  /** llama.cpp's -ngl ceiling for this model (n_layer + the output layer). */
  nglMax: number;
  /** The model's maximum context (header context_length) -- the ladder never probes above it. */
  maxCtx: number;
  maxLoads?: number;
  /** Every load already made, in order. */
  history: readonly LadderAttempt[];
  /**
   * What `llama-server --list-devices` reported free on the devices this probe
   * uses, read once before the first load. Null or absent: target 2 cannot be
   * judged, so target 1 is searched alone with every layer as its cap.
   */
  freeVramMib?: number | null;
  /** The estimator's safe layer count at a context -- only ever the first load's
   * layer count, never a verdict. Absent where only display is wanted. */
  calculateNgl?: (ctx: number) => number;
  /** Frontier: the contexts to settle, instead of ctxLadderStops(maxCtx). With
   * explicit stops every stop opens at calculateNgl (fit's answer there), not
   * only the first. */
  stops?: readonly number[];
  /** Frontier: an upper bound per context (fit's answer at the smallest
   * margin) -- the search never loads above it. */
  capNgl?: (ctx: number) => number | null;
}

/** One context stop of the Wizard's result. */
export interface CurveStop {
  ctx: number;
  /** Null when the probe had no --list-devices reading. */
  fit: BoundaryState | null;
  clean: CleanState;
}

export interface ProbeOutcome {
  /** The next load to make, or null when the search is finished. Ignores the
   * budget -- nextLadderRung applies that. */
  next: LadderRung | null;
  /** Target 1's answer as a placement; null when none was found. */
  clean: (LadderRung & { control: CleanState["control"]; judged: boolean }) | null;
  /** Target 2's answer as a placement; null when nothing fits or no reading. */
  fit: LadderRung | null;
  /** The Wizard's per-context result; absent for the other modes. */
  curve?: CurveStop[];
  /** The Wizard stopped because nothing fits at this context (or anywhere above). */
  nothingFitsFrom?: number | null;
  /** `next` is an anchor load: the first or second load of the anchor point. */
  nextIsAnchor?: boolean;
  /**
   * `next` can only ever answer target 2: it is above every layer count target 1
   * may still accept at its context -- the stop below's no-spill answer, which a
   * control can only lower, or no answer at all. The load stops once its claim
   * is known to fit; generating would judge a spill nothing reads.
   */
  nextClaimOnly?: boolean;
}
