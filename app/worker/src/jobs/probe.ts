// The context test job: turns the search's decisions (shared/probeLadder.ts) into real loads and reports the result.
// One load lives in ./probe/load.ts, the log wording in ./probe/describe.ts.

import { existsSync } from "node:fs";
import type { ProbeDedupPoint } from "../../../../shared/api-v8.js";
import { type SpillAnchor, spillBaselineFromAnchor } from "../../../../shared/gpuSpill.js";
import {
  claimFitsFree,
  isProbeMode,
  type LadderAttempt,
  PROBE_LADDER_MIN_CTX,
  probeOutcome,
} from "../../../../shared/probeLadder.js";
import { METHOD_VERSION, type ProbeResultInput, type TestProbeJobPayload } from "../../../../shared/types.js";
import { estimateSafeNgl } from "../../../../shared/vramEstimate.js";
import { readListDevices, usedListedDevices } from "../binary-probe.js";
import type { JobControl } from "../jobControl.js";
import { getInstalledBuild } from "../llama-builds.js";
import { applyLocalHeader } from "../local-header.js";
import { log, setRunLogFile } from "../log.js";
import { pickDedupPoint, type ProbeAttemptOutcome, toProbeAttemptReport } from "../runtimeBench.js";
import { captureFreeMemoryBaseline } from "../sampler.js";
import { getProbeDedup, postProbeResult } from "../vps-client.js";
import type { WorkerServices } from "./services.js";
import {
  describeEstimatedMemoryNeed,
  describeProbePeak,
  describeProbeVramDiscrepancy,
  describeSpillAnchor,
  estimateProbeMemoryNeed,
} from "./probe/describe.js";
import { type ProbeLoadInput, runOneProbeLoad } from "./probe/load.js";

// The usable-config probe. Engine pinned to
// llama-server: the tok/s floor below is meaningless on llama-bench, which
// has no request lifecycle. Success per rung means no OOM, no spill, and
// generation above the floor, because "loads successfully" is not the same as
// "actually usable".
//
// The search itself lives in shared/probeLadder.ts -- which axis a mode
// moves, how far, and when to stop. This function is only the loop that turns
// its decisions into real model loads, so the strategy stays testable without
// a GPU.
export async function executeRunProbeJob(
  worker: WorkerServices,
  job: JobControl,
  payload: TestProbeJobPayload,
  /** One real load; replaced in tests. */
  load: typeof runOneProbeLoad = runOneProbeLoad
): Promise<void> {
  const modelPath = await worker.resolveModelPath(payload.model);
  if (!existsSync(modelPath)) throw new Error(`model file not found at ${modelPath}`);
  // This machine's own read of the file beats the server's shared copy.
  payload.model = await applyLocalHeader(payload.model, modelPath);
  // The probe's context ceiling rides separately (the server copied it out of
  // the shared metadata when it built the job) -- same rule applies.
  if (typeof payload.model.metadata.trained_ctx === "number") payload.trained_ctx = payload.model.metadata.trained_ctx;
  const resolvedBuild = getInstalledBuild(worker.buildsDir, payload.llama_cpp_build);
  if (!resolvedBuild) throw new Error(`build ${payload.llama_cpp_build} is not installed on this worker`);
  if (!resolvedBuild.server_path) {
    throw new Error("a probe needs llama-server, and this build has no llama-server binary");
  }
  // Narrowed to a local const: TS doesn't carry the guard above's narrowing
  // of resolvedBuild.server_path through the loadAt closure below.
  const serverPath = resolvedBuild.server_path;
  const buildTag = resolvedBuild.tag;

  // The removed modes (max_gpu, max_context, balanced) and a payload with no
  // mode at all are refused outright rather than run as something else: a
  // queued job from before the removal should fail saying why.
  if (!isProbeMode(payload.mode)) {
    throw new Error(
      `unsupported context test mode "${payload.mode ?? "(none)"}" -- this worker runs frontier, keep_context, fixed_offload and custom`
    );
  }
  const mode = payload.mode;
  const label = `probe ${payload.run_id}`;
  setRunLogFile(worker.runLogFilePath(payload.run_id));
  const attempts: ProbeAttemptOutcome[] = [];

  // N2 batch dedup -- an earlier sibling scenario in the same batch may
  // already have measured some of the (ctx, ngl) points this ladder is
  // about to try (keep_context/balanced/fixed_offload routinely start from
  // and land on the same point). Best-effort: an empty/failed fetch just
  // means every candidate gets genuinely measured, same as before this
  // existed.
  const dedupPoints = await worker
    .withAuth((token) => getProbeDedup(worker.url, token, payload.run_id))
    .catch(() => []);
  if (dedupPoints.length > 0) {
    log.info(`${label}: ${dedupPoints.length} point(s) already measured by an earlier batch sibling`);
  }
  function findDedupMatch(
    ctx: number,
    ngl: number,
    loadsHere: number,
    needsSpill: boolean
  ): ProbeDedupPoint | undefined {
    return pickDedupPoint(dedupPoints, ctx, ngl, loadsHere, needsSpill);
  }
  // The ladder never probes above the model's maximum context. With no
  // trained_ctx in the header there is no honest ceiling to search toward, so
  // the caller's own candidate stands as one rather than inventing a bound.
  const maxCtx = payload.trained_ctx ?? payload.candidateCtx;
  // ngl's ceiling is llama.cpp's own "+1" convention (n_layer plus the output
  // pseudo-layer), the same total_model_layers the rest of the app uses.
  const layerNglMax =
    payload.model.metadata.n_layer != null && payload.model.metadata.n_layer > 0
      ? payload.model.metadata.n_layer + 1
      : payload.placement.ngl;
  // With a placement ladder the search axis is the ladder's index.
  const nglMax = payload.ladder && payload.ladder.length > 0 ? payload.ladder.length - 1 : layerNglMax;

  // Captured ONCE, before any load -- the ladder's "calculated" anchors are a
  // pre-flight heuristic, not a live-updated one; what's free right before
  // this whole probe starts is a stable enough basis for it.
  const preflight = await captureFreeMemoryBaseline(payload.llama_cpp_backend).catch(() => null);
  const freeVramMib = preflight?.vram_free_before_mib ?? payload.gpu_total_mib ?? 0;
  // The second target's line: what this llama.cpp build itself reports free on
  // the devices the loads will use. Read ONCE, before any load, so every rung is
  // judged against the same threshold -- a figure re-read between loads would
  // move the boundary the search is bisecting. Measured stable across 24
  // back-to-back loads on the RX 6600 XT, so once loses nothing. Null (no
  // --list-devices, or nothing listed) leaves the probe on its spill target alone.
  // Kept per device too: a load fits only if every device it uses has room, so an
  // integrated GPU's large shared "free" cannot hide a full discrete card.
  const usedDevices = usedListedDevices(await readListDevices(serverPath).catch(() => []), payload.main_gpu);
  const listDevicesFreeMib = usedDevices.length > 0 ? usedDevices.reduce((sum, d) => sum + d.freeMib, 0) : null;
  const freeByDevice = usedDevices.length > 0 ? Object.fromEntries(usedDevices.map((d) => [d.name, d.freeMib])) : null;

  // Only ever the first load's layer count (probeOutcome's opener), never a
  // verdict. estimateSafeNgl sizes weights only, so it does not vary with context.
  // The optimization flow seeds every stop with fit's own answer instead.
  function calculateNgl(ctx: number): number {
    const seeded = payload.seed?.[String(ctx)];
    if (typeof seeded === "number") return seeded;
    if (payload.ladder && payload.ladder.length > 0) return Math.floor(nglMax / 2);
    return estimateSafeNgl(
      payload.model.size_bytes,
      nglMax,
      freeVramMib,
      payload.model.metadata.tensor_layer_bytes ?? null
    );
  }

  const ladderInput = {
    mode,
    candidateCtx: payload.candidateCtx,
    candidateNgl: payload.placement.ngl,
    nglMax,
    maxCtx,
    calculateNgl,
    // Live admin-configurable cap (see WorkerServices.probeMaxLoads) rather
    // than the ladder module's own PROBE_MAX_LOADS default -- an operator's
    // override on the supervise dashboard must actually take effect here, not
    // just be advertised.
    maxLoads: worker.probeMaxLoads(),
    freeVramMib: listDevicesFreeMib,
    // Every spill verdict is growth over the anchor load (shared/gpuSpill.ts), so
    // the ladder loads it twice before any search.
    anchored: true,
    stops: payload.ctx_stops,
    capNgl: payload.cap ? (ctx: number) => payload.cap?.[String(ctx)] ?? null : undefined,
  };
  log.info(
    `${label}: ${mode} ladder -- context within [${PROBE_LADDER_MIN_CTX}, ${maxCtx}], ` +
      `layers within [0, ${nglMax}], at most ${worker.probeMaxLoads()} loads`
  );
  log.info(
    listDevicesFreeMib != null
      ? `${label}: targets -- no spill, and llama.cpp's GPU claim below what --list-devices reports free on ` +
          usedDevices.map((d) => `${d.name} (${d.freeMib}MiB)`).join(", ")
      : `${label}: --list-devices reported no free VRAM figure -- searching the no-spill target only`
  );

  let stoppedMidLadder = false;
  let fatalError: string | undefined;
  // Built by the first anchor load, noise folded in by the second; every later
  // load's spill is judged against it. Null until then -- or for the whole probe
  // when the anchor could not be measured, leaving every verdict unmeasured.
  let spillAnchor: SpillAnchor | null = null;
  // Where the same placement's memory lands is repeatable back to back but not
  // from one sitting to the next, so a pause ends what the anchor can vouch for.
  let anchorStale = false;

  function loadAt(
    point: { ctx: number; ngl: number },
    how: Pick<ProbeLoadInput, "claimOnly" | "anchorRole" | "spillAnchor"> & { estimate: ProbeLoadInput["estimate"] }
  ): Promise<ProbeAttemptOutcome> {
    return load(worker, job, {
      payload,
      modelPath,
      serverPath,
      candidateCtx: point.ctx,
      ngl: point.ngl,
      label,
      listDevicesFreeMib,
      freeByDevice,
      ladderNglMax: nglMax,
      ladderMaxCtx: maxCtx,
      ...how,
    });
  }

  // The Serve page judges its own loads against this anchor's overhead.
  function keepBaseline(anchor: SpillAnchor | null): void {
    const baseline = spillBaselineFromAnchor(anchor);
    if (baseline) worker.keepSpillBaseline({ modelPath, backend: payload.llama_cpp_backend, buildTag }, baseline);
  }

  // The anchor loads again, outside the search: they answer nothing about the
  // model, so they are neither ladder history nor part of the load budget. Null
  // when they could not be measured.
  async function remeasureAnchor(roles: readonly ("first" | "control")[]): Promise<SpillAnchor | null> {
    const { candidateCtx: ctx } = attempts[0];
    const ngl = attempts[0].ngl ?? 0;
    let fresh: SpillAnchor | null = null;
    for (const [i, role] of roles.entries()) {
      log.info(
        `${label}: measuring the anchor again after the pause (${ctx}/${ngl}, load ${i + 1} of ${roles.length})`
      );
      worker.sendTick(payload.run_id, 0, {
        status: "benchmarking",
        detail: `after the pause: anchor load ${i + 1} of ${roles.length}`,
      });
      const estimate = estimateProbeMemoryNeed(payload, ctx, ngl);
      const attempt = await loadAt({ ctx, ngl }, { estimate, claimOnly: false, anchorRole: role, spillAnchor: fresh });
      if (job.stopped || !attempt.ok || !attempt.spillAnchor) return null;
      fresh = attempt.spillAnchor;
      log.info(`${label}: ${describeSpillAnchor(fresh, role)}`);
      keepBaseline(fresh);
    }
    return fresh;
  }

  try {
    for (;;) {
      // Checked before every rung, same as the sweep-item loop -- a
      // stop request only kills whatever candidate is loading RIGHT NOW
      // (JobControl.requestStop), so without this the ladder just
      // keeps trying lower and lower layer counts on its own until it either
      // converges or exhausts maxLoads, reporting a real (but user-uninvited)
      // failed/failed_oom instead of the stop the user actually asked for.
      if (job.stopped) {
        stoppedMidLadder = true;
        break;
      }
      if (attempts.length >= worker.probeMaxLoads()) break;
      const planned = probeOutcome({ ...ladderInput, history: attempts.map(toLadderAttempt) });
      const rung = planned.next;
      if (!rung) break;
      // Only with a load still to make: a finished search reports even while paused.
      if (job.paused) {
        log.info(`${label}: paused before candidate ${rung.ctx}/${rung.ngl}`);
        await job.waitWhilePaused();
        anchorStale = spillAnchor != null;
        continue;
      }
      const claimOnly = planned.nextClaimOnly === true;
      const anchorRole: "first" | "control" | null = planned.nextIsAnchor
        ? attempts.some((a) => a.candidateCtx === rung.ctx && a.ngl === rung.ngl)
          ? "control"
          : "first"
        : null;
      // N2 batch dedup -- an earlier sibling already measured this EXACT
      // point, so reuse its outcome instead of spawning llama-server to
      // rediscover the same answer. Still feeds probeOutcome's bisection
      // (attempts.push below) and still gets a live tick, just with no real
      // load in between.
      const loadsHere = attempts.filter((a) => a.candidateCtx === rung.ctx && a.ngl === rung.ngl).length;
      // Never for the anchor: it has to be this probe's own loads, since the same
      // placement spills differently from one session to the next.
      const dedupMatch = anchorRole ? undefined : findDedupMatch(rung.ctx, rung.ngl, loadsHere, !claimOnly);
      if (dedupMatch) {
        log.info(
          `${label}: candidate ${rung.ctx}/${rung.ngl} reused from batch sibling ${dedupMatch.source_run_id} -- not reloaded`
        );
        const reusedAttempt: ProbeAttemptOutcome = {
          candidateCtx: rung.ctx,
          ngl: rung.ngl,
          ok: dedupMatch.ok,
          oom: dedupMatch.oom,
          spill: dedupMatch.spill,
          vramPeakMib: dedupMatch.vram_peak_mib,
          ramPeakMib: dedupMatch.ram_peak_mib,
          vramSharedPeakMib: dedupMatch.vram_shared_peak_mib,
          vramSharedTotalPeakMib: dedupMatch.vram_shared_total_peak_mib,
          vramClaimedPeakMib: dedupMatch.vram_claimed_peak_mib,
          // A reused rung is a real measurement, just one this run did not pay
          // a load for -- so it carries the sibling's figures verbatim rather
          // than rendering as "not measured".
          vramProcessPeakMib: dedupMatch.vram_process_peak_mib,
          ramTotalPeakMib: dedupMatch.ram_total_peak_mib,
          genTps: dedupMatch.gen_tps,
          ppTps: dedupMatch.pp_tps,
          ttftMs: dedupMatch.ttft_ms,
          prefillCliff: dedupMatch.prefill_cliff,
          gpuBuffersMib: dedupMatch.gpu_buffers_mib,
          gpuHostPinnedMib: dedupMatch.gpu_host_pinned_mib,
          gpuCpuMappedMib: dedupMatch.gpu_cpu_mapped_mib,
          gpuInSystemRamMib: dedupMatch.gpu_in_system_ram_mib,
          gpuSpillJitterMib: dedupMatch.gpu_spill_jitter_mib,
          hostBackedFailCause: dedupMatch.host_backed_fail,
          vramNeededMib: dedupMatch.vram_needed_mib,
          vramFreeMib: dedupMatch.vram_free_mib,
          ramNeededMib: dedupMatch.ram_needed_mib,
          ramFreeMib: dedupMatch.ram_free_mib,
          reusedFromRunId: dedupMatch.source_run_id,
          vramDiscrepancy: dedupMatch.vram_discrepancy,
          gpuLayersResidentEst: dedupMatch.gpu_layers_resident_est,
          gpuLayersResidentExact: dedupMatch.gpu_layers_resident_exact,
          // The sibling's claim, judged against THIS probe's threshold.
          listDevicesFreeMib,
          claimFitsFree: dedupMatch.claim_fits_free ?? undefined,
          loadKind: dedupMatch.load_kind ?? "full",
          spillReadyMib: dedupMatch.spill_ready_mib,
          spillReadyJitterMib: dedupMatch.spill_ready_jitter_mib,
          spillWorkMib: dedupMatch.spill_work_mib,
          spillWorkJitterMib: dedupMatch.spill_work_jitter_mib,
          // Judged against the sibling's own anchor, in the same batch.
          spillMethod: dedupMatch.spill_method,
          spillSharedGrowthMib: dedupMatch.spill_shared_growth_mib,
          spillUnlandedGrowthMib: dedupMatch.spill_unlanded_growth_mib,
          ladderNglMax: nglMax,
          ladderMaxCtx: maxCtx,
        };
        attempts.push(reusedAttempt);
        worker.sendProbeAttemptTick(payload.run_id, attempts.length - 1, toProbeAttemptReport(reusedAttempt));
        continue;
      }
      // A claim-only load is never judged for spill, so it can go first.
      if (anchorStale && !claimOnly) {
        anchorStale = false;
        // Between the two anchor loads, only the first is redone: the search still
        // has the second to make.
        const fresh = await remeasureAnchor(anchorRole === "control" ? ["first"] : ["first", "control"]);
        if (fresh) spillAnchor = fresh;
        else if (!job.stopped) {
          log.warn(
            `${label}: the anchor could not be measured again after the pause -- judging the next loads against the one from before it`
          );
        }
        continue;
      }
      const estimate = estimateProbeMemoryNeed(payload, rung.ctx, rung.ngl);
      const estimateNote = describeEstimatedMemoryNeed(estimate);
      log.info(
        `${label}: loading at candidate context ${rung.ctx}, ${rung.ngl} layers on GPU` +
          `${estimateNote ? ` -- ${estimateNote}` : ""}`
      );
      // Live progress text for the probe's run_item -- a probe run always has
      // exactly one run_item (idx 0, the sweep block verifyPlacement sends
      // alongside it expands to a single combo). Best-effort/fire-and-forget,
      // same as every other sendTick call: a probe routinely runs 5-10+ loads
      // over several minutes, and losing one tick just means the live text
      // lags until the next candidate's.
      const isControl = attempts.some((a) => a.candidateCtx === rung.ctx && a.ngl === rung.ngl);
      worker.sendTick(payload.run_id, 0, {
        status: "benchmarking",
        detail:
          `probe load ${attempts.length + 1} of up to ${worker.probeMaxLoads()}: ctx ${rung.ctx.toLocaleString()} / ${rung.ngl} layers` +
          (isControl ? " (control)" : ""),
      });
      let attempt = await loadAt(rung, { estimate, claimOnly, anchorRole, spillAnchor });
      // A stop mid-load kills the child the same way an OOM would, so this
      // attempt's ok/oom fields describe the kill, not the config -- discard
      // it rather than recording a fake failure for a candidate that was
      // never actually let run to completion.
      if (job.stopped) {
        stoppedMidLadder = true;
        log.info(`${label}: candidate ${rung.ctx}/${rung.ngl} discarded -- stopped mid-load`);
        break;
      }
      if (anchorRole && attempt.spillAnchor !== undefined) {
        spillAnchor = attempt.spillAnchor;
        log.info(`${label}: ${describeSpillAnchor(spillAnchor, anchorRole)}`);
        keepBaseline(spillAnchor);
      }
      attempt = describeProbeVramDiscrepancy(rung, estimate?.vramMib ?? null, attempt);
      attempts.push(attempt);
      worker.sendProbeAttemptTick(payload.run_id, attempts.length - 1, toProbeAttemptReport(attempt));
      // Measured figures alongside the "estimated need" line logged before
      // this load started, on EVERY rung, pass or fail. The per-process split
      // used to surface only inside a failure's explanation, so the rung that
      // became a verdict was the one rung whose real placement no log reader
      // could see.
      const actualNote = ` (${describeProbePeak(attempt)})`;
      log.info(
        `${label}: candidate ${rung.ctx}/${rung.ngl} -> ` +
          `${attempt.loadKind === "claim_only" ? "claim fits; stopped at ready -- above what the no-spill search can still use here" : attempt.ok ? "ok" : "failed"}${actualNote}` +
          (attempt.error ? ` (${attempt.error})` : "")
      );
      // Not classified as OOM -- the generic case a human actually has to
      // debug, so the process output that would otherwise be discarded goes
      // to the log rather than leaving just the bare error message above.
      if (!attempt.ok && !attempt.oom && attempt.stderrTail) {
        log.info(
          `${label}: candidate ${rung.ctx}/${rung.ngl} raw output (not classified as OOM):\n${attempt.stderrTail}`
        );
      }
      // A fatal attempt (see ProbeAttemptOutcome.fatal's doc comment) fails
      // the same way at every placement -- confirmed live across the full
      // ngl range for the model that surfaced this. Searching further would
      // just re-spend the remaining load budget re-discovering the identical
      // failure instead of reporting it once and stopping.
      if (attempt.fatal) {
        fatalError = attempt.error;
        log.info(
          `${label}: candidate ${rung.ctx}/${rung.ngl} failed in a way no other placement can fix -- stopping the ladder`
        );
        break;
      }
    }

    const outcome = probeOutcome({ ...ladderInput, history: attempts.map(toLadderAttempt) });
    const best = outcome.clean;
    // The stored ceiling stays target 1 (no spill) -- it is what every other
    // consumer of verified limits means by "fits". Target 2 and the Wizard's
    // curve live on the rows themselves and are derived where they are shown.
    for (const stop of outcome.curve ?? []) {
      const fmt = (v: number | null, resolved: boolean) =>
        !resolved ? "not measured" : v == null ? "none" : `${v} layers`;
      log.info(
        `${label}: ${stop.ctx} tokens -- no spill ${fmt(stop.clean.value, stop.clean.resolved)}` +
          (stop.clean.control === "confirmed"
            ? " (control confirmed)"
            : stop.clean.control === "pending"
              ? " (control not run)"
              : "") +
          (stop.fit ? `; claim fits free VRAM ${fmt(stop.fit.value, stop.fit.resolved)}` : "")
      );
    }
    if (!outcome.curve) {
      log.info(
        `${label}: no spill -- ${best ? `${best.ctx}/${best.ngl} (control ${best.control})` : "none"}` +
          (listDevicesFreeMib != null
            ? `; claim below ${listDevicesFreeMib}MiB free -- ${outcome.fit ? `${outcome.fit.ctx}/${outcome.fit.ngl}` : "none"}`
            : "")
      );
    }
    if (outcome.nothingFitsFrom != null) {
      log.info(`${label}: nothing fits free VRAM from ${outcome.nothingFitsFrom} tokens up -- stopped there`);
    }
    // A search ended by a stop or by a failure no placement can fix also has loads
    // left to make, but not because the budget ran out.
    const budgetRanOut = outcome.next != null && !stoppedMidLadder && fatalError == null;
    if (budgetRanOut) {
      log.warn(
        `${label}: the load budget (${worker.probeMaxLoads()}) ran out before the search finished -- unfinished answers are reported as not measured`
      );
    }
    // Labelled, not silently promoted: a verdict whose placement was never
    // measured means "it loaded", not "it stayed in VRAM".
    if (best && !best.judged) {
      log.warn(
        `${label}: verdict ${best.ctx}/${best.ngl} rests on a load whose placement was never measured -- ` +
          `it loaded, but part of it may be in system RAM`
      );
    }
    // Reported EXACTLY as loaded, both axes. This used to snap the context
    // down to a slider stop before storing it, on the theory that a ceiling
    // the rest of the app cannot express is not a usable one -- but a `fine`
    // ladder only ever refines BETWEEN two adjacent stops, so snapping down
    // always landed back on the lower stop `basic` had already found. That
    // made every extra `fine` load unable to change the stored number by
    // construction. The snap now happens where a slider value is actually
    // needed (the Benchmark page's Apply, via snapToSafeCtx) instead of
    // where the measurement is recorded. The layer count goes with it: the
    // ladder routinely resolves an ngl far from the one the probe was
    // requested at, and a ceiling filed under the requested placement is a
    // ceiling attributed to a placement that was never verified.
    const bestAttempt = best ? attempts.find((a) => a.candidateCtx === best.ctx && a.ngl === best.ngl) : undefined;
    const budgetNote = budgetRanOut
      ? ` -- the ${worker.probeMaxLoads()}-load budget ran out before the search finished`
      : "";
    const report: ProbeResultInput =
      best != null
        ? {
            status: "verified",
            verified_ctx_tokens: best.ctx,
            verified_ngl: best.ngl,
            margin_observed_frac: bestAttempt?.headroomFrac ?? null,
            method_version: METHOD_VERSION,
            attempts: attempts.map(toProbeAttemptReport),
          }
        : stoppedMidLadder
          ? {
              // Distinct from failed/failed_oom: the ladder was interrupted by
              // the user, not exhausted -- reporting a real OOM/failure verdict
              // here would tell the user their model doesn't fit anywhere, when
              // all that's actually known is that nobody let the search finish.
              status: "stopped",
              verified_ctx_tokens: null,
              method_version: METHOD_VERSION,
              attempts: attempts.map(toProbeAttemptReport),
              error: "stopped by user before the ladder found a usable placement",
            }
          : fatalError != null
            ? {
                // Distinct from failed/failed_oom for the same reason as
                // "stopped" above: this isn't "no placement fits", it's "this
                // model can't be tested at all on this build" -- a different
                // fact the UI should say plainly rather than folding into a
                // capacity-sounding verdict.
                status: "failed_unsupported",
                verified_ctx_tokens: null,
                method_version: METHOD_VERSION,
                attempts: attempts.map(toProbeAttemptReport),
                error: fatalError,
              }
            : {
                status: attempts.some((a) => a.oom) ? "failed_oom" : "failed",
                verified_ctx_tokens: null,
                method_version: METHOD_VERSION,
                attempts: attempts.map(toProbeAttemptReport),
                error:
                  (attempts[attempts.length - 1]?.error ?? "no placement loaded without spilling into system RAM") +
                  budgetNote,
              };
    await worker.withAuth((token) => postProbeResult(worker.url, token, payload.run_id, report));
    log.info(
      `${label}: ${report.status}` +
        (report.verified_ctx_tokens != null
          ? ` up to ${report.verified_ctx_tokens} tokens at ${report.verified_ngl} layers`
          : "") +
        ` after ${attempts.length} load(s)`
    );
  } finally {
    setRunLogFile(null);
    await worker.pushTestLogIfPresent(payload.run_id);
  }
}

// The ladder reasons over (ctx, ngl, ok) alone -- everything else on an
// outcome is telemetry it has no opinion about.
function toLadderAttempt(attempt: ProbeAttemptOutcome): LadderAttempt {
  return {
    ctx: attempt.candidateCtx,
    ngl: attempt.ngl ?? 0,
    ok: attempt.ok,
    // Whether this rung's memory placement was actually measured. A pass
    // without it means "it loaded" and nothing about where the memory went, so
    // neither the frontier nor the reported verdict lets it stand in for one
    // that was.
    placementJudged: attempt.gpuInSystemRamMib != null,
    claimedMib: attempt.gpuBuffersMib ?? null,
    inconclusive: attempt.loadKind === "error",
    // The per-device verdict recorded at load time wins; otherwise the totals. A
    // load that generated nothing either never allocated or died doing it --
    // unless it was stopped on purpose once its claim was known.
    fitsFree:
      attempt.claimFitsFree !== undefined
        ? attempt.claimFitsFree
        : claimFitsFree({
            claimedMib: attempt.gpuBuffersMib,
            freeMib: attempt.listDevicesFreeMib,
            loaded:
              (attempt.generated ?? attempt.genTps != null) ||
              attempt.loadKind === "claim_stop" ||
              attempt.loadKind === "claim_only",
          }),
  };
}
