import { deriveTestType, type SweepItem } from "../../../../shared/sweep.js";
import type { Backend, TestItemTickInput } from "../../../../shared/types.js";
import type { TensorLayerBreakdown } from "../../../../shared/vramEstimate.js";
import { runBench, matchOffloadLine } from "../bench.js";
import { formatItemParams, formatDeviceSelection, logDiagnosticOutput, rawJsonSubdir } from "../benchOutput.js";
import { JobControl } from "../jobControl.js";
import { joinNotes, testLoadArgs } from "../loadPlan.js";
import { log } from "../log.js";
import { MemorySampler, captureFreeMemoryBaseline } from "../sampler.js";
import { writeRawJson } from "../vps-client.js";
import { TICK_INTERVAL_MS, type WorkerServices } from "./services.js";
import { finalizeSweepItemResult, getNvidiaDriverInfo, type SweepItemOutcome } from "./sweepItemResult.js";

// Ticks fire every TICK_INTERVAL_MS but only reach the server -- a worker log
// watcher (pm2 logs, the daily log file) otherwise sees nothing between
// "spawning llama-bench" and process-close, which for a long CPU sweep can be
// tens of minutes of apparent silence. Mirror one tick in HEARTBEAT_EVERY_N
// to the worker's own log so it's visible without querying the API.
const HEARTBEAT_EVERY_N = 10; // 10 * TICK_INTERVAL_MS = 20s
// Fallback only: when a build's llama-bench predates --progress (see
// bench.ts's supportsProgressFlag) there's no structured "model loaded, now
// benchmarking" signal at all (stdout is fully buffered until exit with -o
// json), so the loading->benchmarking transition is inferred from stderr
// going quiet for this long instead. Ignored entirely once a real --progress
// marker line has been seen for the item (see runSweepItem's
// usedProgressMarkers flag) -- a real signal always wins over the heuristic.
const QUIET_PERIOD_MS = 1800;
interface TestSweepItemInput {
  runId: string;
  item: SweepItem;
  repeats: number;
  /** The build's own instruction set (WorkerServices.readCpuIsa), recorded on the rows. */
  cpuIsa: string | null;
  modelPath: string;
  // On-disk byte size of the model at modelPath -- forwarded to
  // finalizeSweepItemResult's VRAM-discrepancy check (see
  // shared/vramEstimate.ts), not used for anything else here.
  modelSizeBytes: number;
  // Real per-tensor weight-byte breakdown -- same forwarding purpose as
  // modelSizeBytes above, see ModelMetadata.tensor_layer_bytes.
  tensorBreakdown: TensorLayerBreakdown | null;
  llamaBenchPath: string;
  backend: Backend;
  // See shared/types.ts's TestConfig.main_gpu -- forwarded to bench.ts's
  // buildArgs unchanged.
  mainGpu?: number;
  timeoutMs: number | undefined;
  url: string;
  rawJsonDir: string;
  // 0 on the first run of this item; >=1 on a policy-driven retry (see
  // SweepItemOutcome.retryForVramFallback). Suffixes the raw JSON dump
  // filename so the retried attempt's transcript doesn't overwrite the
  // first one's, and gates the retry decision in finalization.
  attempt?: number;
  /** Appended to llama-bench's args (the thread sweep's -ot/-C/--cpu-strict). */
  extraArgs?: string[];
}

// Marker lines llama-bench prints to stderr when run with --progress (see
// app/worker/src/bench.ts's supportsProgressFlag) -- e.g.
// "llama-bench: benchmark 1/1: prompt run 2/3". Confirmed against upstream
// llama-bench.cpp; there's no live in-repeat percentage or tokens/sec, only
// these repeat-boundary markers, so live t/s below is derived by timing the
// gap between them rather than read directly.
const PP_RUN_RE = /benchmark\s+\d+\/\d+:\s+prompt run\s+(\d+)\/(\d+)/i;
const TG_RUN_RE = /benchmark\s+\d+\/\d+:\s+generation run\s+(\d+)\/(\d+)/i;
const WARMUP_RE = /benchmark\s+\d+\/\d+:\s+warmup prompt run/i;
const STARTING_RE = /benchmark\s+\d+\/\d+:\s+starting/i;
// Runs exactly one sweep combination as its own llama-bench process, reports
// its progress live, and always resolves (never throws) regardless of
// outcome -- so the caller's loop over every item in the sweep can continue
// unconditionally instead of one bad combination aborting the rest.
export async function runSweepItem(
  worker: WorkerServices,
  job: JobControl,
  input: TestSweepItemInput
): Promise<SweepItemOutcome> {
  const { runId, item, backend } = input;
  const label = `run ${runId} item ${item.idx}`;
  const itemStartedAt = Date.now();
  const attempt = input.attempt ?? 0;

  const testType = deriveTestType(item.n_prompt, item.n_gen);
  const benchmarkingPhase: TestItemTickInput["status"] =
    testType === "pp" ? "processing" : testType === "tg" ? "generating" : "benchmarking";

  log.info(
    `${label}: starting test -- engine=llama-bench params: ${formatItemParams(item)}` +
      (attempt > 0 ? ` [retry ${attempt}]` : "")
  );
  log.info(`${label}: device: ${formatDeviceSelection(worker.hardware, backend, input.mainGpu)}`);
  const baseline = await captureFreeMemoryBaseline(backend);
  log.info(
    `${label}: free memory before start: ram=${baseline.ram_free_before_mib}MiB` +
      (baseline.vram_free_before_mib != null ? ` vram=${baseline.vram_free_before_mib}MiB` : "")
  );
  if (backend === "cuda") {
    const drv = await getNvidiaDriverInfo();
    if (drv) log.info(`${label}: nvidia driver ${drv.driverVersion} (max CUDA ${drv.cudaVersion})`);
  }
  worker.sendTick(runId, item.idx, {
    status: "loading",
    ram_free_before_mib: baseline.ram_free_before_mib,
    vram_free_before_mib: baseline.vram_free_before_mib,
  });

  const sampler = new MemorySampler();
  let phase: TestItemTickInput["status"] = "loading";
  let detail: string | undefined;
  let lastStderrAt = Date.now();
  let sawStderr = false;
  let tickTimer: NodeJS.Timeout | null = null;
  // Once a real --progress marker line has been seen, the quiet-period
  // fallback below is disabled for the rest of this item -- a real signal
  // always wins over the heuristic that exists only to cover builds without
  // --progress support.
  let usedProgressMarkers = false;
  let liveTps: number | undefined;
  let lastRepMarker: { kind: "pp" | "tg"; rep: number; at: number } | null = null;
  // Logged once, live, the first time llama-bench's own "offloaded X/Y
  // layers to GPU" line streams by (see matchOffloadLine) -- right when
  // model loading finishes, well before the first benchmark repeat, so
  // offload is visible without waiting for the item's TEST SUMMARY at the
  // very end.
  let loggedLiveOffload = false;

  try {
    const load = await testLoadArgs({
      binaryPath: input.llamaBenchPath,
      modelPath: input.modelPath,
      item,
      ctx: item.n_prompt + item.n_gen + (item.n_depth ?? 0),
      backend,
      hardware: worker.hardware,
      before: baseline,
    });
    const measured = await runBench({
      modelPath: input.modelPath,
      item,
      repeats: input.repeats,
      llamaBenchPath: input.llamaBenchPath,
      backend,
      mainGpu: input.mainGpu,
      timeoutMs: input.timeoutMs,
      extraArgs: [...(input.extraArgs ?? []), ...load.args],
      onSpawn: (proc) => {
        job.attach(proc);
        sampler.start(proc.pid, backend, TICK_INTERVAL_MS);
        let tickCount = 0;
        tickTimer = setInterval(() => {
          if (!usedProgressMarkers && phase === "loading" && sawStderr && Date.now() - lastStderrAt > QUIET_PERIOD_MS) {
            phase = benchmarkingPhase;
            detail = undefined;
            log.debug(
              `${label}: stderr quiet for ${QUIET_PERIOD_MS}ms, moving to ${phase} (no --progress marker seen)`
            );
          }
          const current = sampler.current;
          tickCount++;
          // Only mirrored to the info log while still loading -- once
          // repeats start, each one already logs its own speed+memory line
          // below (see the PP_RUN_RE/TG_RUN_RE handling), so a heartbeat on
          // top of that would just repeat the same info every ~20s for the
          // rest of the item. Loading has no repeat markers at all, so this
          // remains the only visibility into a long model load.
          if (tickCount % HEARTBEAT_EVERY_N === 0 && phase === "loading") {
            const elapsedS = Math.round((Date.now() - itemStartedAt) / 1000);
            log.info(
              `${label}: loading${detail ? ` (${detail})` : ""} ram=${current.ram_mib ?? "?"}MiB` +
                `${current.vram_mib != null ? ` vram=${current.vram_mib}MiB` : ""} elapsed=${elapsedS}s`
            );
          }
          worker.sendTick(runId, item.idx, {
            status: phase,
            detail,
            ram_mib: current.ram_mib,
            vram_mib: current.vram_mib,
            live_tps: liveTps ?? null,
          });
        }, TICK_INTERVAL_MS);
      },
      onStderrLine: (line) => {
        sawStderr = true;
        lastStderrAt = Date.now();

        if (!loggedLiveOffload) {
          const offloadHit = matchOffloadLine(line);
          if (offloadHit) {
            loggedLiveOffload = true;
            // "(claimed)" -- llama.cpp's line reflects buffer assignment only,
            // never actual VRAM residency; whether that claim held is verified
            // against the sampler's telemetry and reported in this item's TEST
            // SUMMARY (see formatOffloadLine's discrepancy note there).
            log.info(
              `${label}: offload: main=${offloadHit.gpu_layers_loaded}/${offloadHit.total_model_layers} (claimed)`
            );
          }
        }

        const ppMatch = PP_RUN_RE.exec(line);
        const tgMatch = TG_RUN_RE.exec(line);
        if (ppMatch || tgMatch) {
          usedProgressMarkers = true;
          const kind: "pp" | "tg" = ppMatch ? "pp" : "tg";
          const match = (ppMatch ?? tgMatch)!;
          const rep = Number(match[1]);
          const reps = Number(match[2]);
          const now = Date.now();
          if (lastRepMarker && lastRepMarker.kind === kind) {
            const elapsedS = (now - lastRepMarker.at) / 1000;
            const tokens = kind === "pp" ? item.n_prompt : item.n_gen;
            if (elapsedS > 0 && tokens > 0) liveTps = tokens / elapsedS;
          } else {
            // Phase just changed (pp -> tg) or this is the very first marker
            // -- without this, the old phase's liveTps value would otherwise
            // keep being reported for a tick or two under the *new* phase's
            // label (a stale pp reading shown as if it were tg) until a
            // same-phase gap is actually measured again.
            liveTps = undefined;
          }
          lastRepMarker = { kind, rep, at: now };
          phase = kind === "pp" ? "processing" : "generating";
          sampler.pauseVramNow();
          detail = `run ${rep}/${reps}`;
          const tpsSuffix = liveTps != null ? ` (${liveTps.toFixed(1)} t/s measured last repeat)` : "";
          const current = sampler.current;
          const memSuffix = ` ram=${current.ram_mib}MiB${current.vram_mib != null ? ` vram=${current.vram_mib}MiB` : ""}`;
          log.info(`${label}: ${phase} run ${rep}/${reps}${tpsSuffix}${memSuffix}`);
          return;
        }

        if (WARMUP_RE.test(line) || STARTING_RE.test(line)) {
          usedProgressMarkers = true;
          const isWarmup = WARMUP_RE.test(line);
          phase = "loading";
          sampler.resumeVram();
          detail = isWarmup ? "warmup" : undefined;
          log.info(`${label}: ${isWarmup ? "warmup prompt run" : "starting"}`);
          return;
        }

        // Fallback for builds without --progress support: surface real
        // loading-phase detail (model size, tensor load progress, whatever
        // this build actually prints) verbatim while it's still available,
        // same idea as a model-loading progress readout in an LLM chat
        // client. Only used pre-marker -- once usedProgressMarkers flips on,
        // unrecognized lines are ignored rather than overwriting detail.
        if (phase === "loading" && !usedProgressMarkers) detail = line.slice(0, 200);
      },
      log,
    });
    const bench = { ...measured, warning: joinNotes(measured.warning, load.note) };
    if (tickTimer) clearInterval(tickTimer);
    job.detach();
    const stats = sampler.stop();
    const outcome = bench.code === 0 && bench.results.length > 0 ? "ok" : "failed";
    const rawJsonPath = writeRawJson(
      rawJsonSubdir(input.rawJsonDir, outcome),
      `${runId}-${item.idx}${attempt > 0 ? `-retry${attempt}` : ""}`,
      {
        stdout: bench.stdout,
        stderr: bench.stderr,
      }
    );
    logDiagnosticOutput(label, "llama-bench", bench.stderr);
    const result = await finalizeSweepItemResult(
      worker,
      job,
      runId,
      item,
      label,
      "llama-bench",
      bench,
      stats,
      baseline,
      input.mainGpu,
      input.modelSizeBytes,
      input.tensorBreakdown,
      attempt,
      input.repeats,
      input.cpuIsa
    );
    // Printed last (after the TEST SUMMARY block above, whatever this item's
    // outcome) so anyone reading the log -- including a stopped/cancelled
    // item, which still reaches this same path -- has the exact file with
    // this test's full raw stdout/stderr one line away, instead of having to
    // scroll back through the (now-collapsed, but still not everything)
    // console output above to reconstruct it.
    log.info(`${label}: debug log: ${rawJsonPath}`);
    return result;
  } catch (err) {
    if (tickTimer) clearInterval(tickTimer);
    job.detach();
    const stats = sampler.stop();
    const message = err instanceof Error ? err.message : String(err);
    const end = job.unfinished("failed", message);
    log.error(
      `${label}: TEST SUMMARY -- engine=llama-bench status=${end.status}\n  params: ${formatItemParams(item)}\n  error: ${message}`
    );
    await worker.safeItemTerminal(runId, item.idx, {
      ...end,
      ram_peak_mib: stats.ram_peak_mib,
      vram_peak_mib: stats.vram_peak_mib,
      ram_avg_mib: stats.ram_avg_mib,
      vram_avg_mib: stats.vram_avg_mib,
    });
    return { status: end.status };
  }
}
