// One sweep item benchmarked through llama-server, for MTP models.

import type { SweepItem } from "../../../../shared/sweep.js";
import type { Backend } from "../../../../shared/types.js";
import type { TensorLayerBreakdown } from "../../../../shared/vramEstimate.js";
import { formatItemParams, formatDeviceSelection, logDiagnosticOutput, rawJsonSubdir } from "../benchOutput.js";
import { JobControl } from "../jobControl.js";
import { joinNotes, testLoadArgs } from "../loadPlan.js";
import { log } from "../log.js";
import { MemorySampler, captureFreeMemoryBaseline } from "../sampler.js";
import { runServerBench } from "../serverBench.js";
import { writeRawJson } from "../vps-client.js";
import { TICK_INTERVAL_MS, type WorkerServices } from "./services.js";
import { finalizeSweepItemResult, getNvidiaDriverInfo, type SweepItemOutcome } from "./sweepItemResult.js";

interface TestSweepItemViaServerInput {
  runId: string;
  item: SweepItem;
  repeats: number;
  /** The build's own instruction set (WorkerServices.readCpuIsa), recorded on the rows. */
  cpuIsa: string | null;
  modelPath: string;
  // See TestSweepItemInput.modelSizeBytes (sweepItem.ts) -- same purpose.
  modelSizeBytes: number;
  // See TestSweepItemInput.tensorBreakdown (sweepItem.ts) -- same purpose.
  tensorBreakdown: TensorLayerBreakdown | null;
  mtpModelPath: string | undefined;
  llamaServerPath: string;
  port: number;
  backend: Backend;
  // See shared/types.ts's TestConfig.main_gpu -- forwarded to serverBench/args.ts's
  // buildArgs unchanged.
  mainGpu?: number;
  timeoutMs: number | undefined;
  rawJsonDir: string;
  // See TestSweepItemInput.attempt (sweepItem.ts).
  attempt?: number;
}

// MTP-benchmarking sibling of runSweepItem (sweepItem.ts): same outer shape (baseline
// capture, memory sampling, raw output dump, shared finalization, always
// resolves rather than throwing), but drives llama-server over HTTP via
// app/worker/src/serverBench.ts instead of spawning llama-bench, since
// llama-bench has no MTP/speculative-decoding support at all. Progress
// reporting is simpler here: serverBench.ts drives its own repeat loop
// directly, so ticks come from a plain callback rather than regex-scraped
// subprocess stderr.
export async function runSweepItemViaServer(
  worker: WorkerServices,
  job: JobControl,
  input: TestSweepItemViaServerInput
): Promise<SweepItemOutcome> {
  const { runId, item, backend } = input;
  const label = `run ${runId} item ${item.idx} (mtp)`;
  const attempt = input.attempt ?? 0;

  log.info(
    `${label}: starting test -- engine=llama-server params: ${formatItemParams(item)}` +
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
  let sensorWindowOpen = false;
  try {
    const load = await testLoadArgs({
      binaryPath: input.llamaServerPath,
      modelPath: input.modelPath,
      item,
      ctx: item.n_prompt + item.n_gen,
      backend,
      hardware: worker.hardware,
      before: baseline,
    });
    const measured = await runServerBench({
      modelPath: input.modelPath,
      mtpModelPath: input.mtpModelPath,
      item,
      repeats: input.repeats,
      llamaServerPath: input.llamaServerPath,
      port: input.port,
      mainGpu: input.mainGpu,
      extraArgs: load.args,
      timeoutMs: input.timeoutMs,
      onSpawn: (proc) => {
        job.attach(proc);
        sampler.start(proc.pid, backend, TICK_INTERVAL_MS);
      },
      beforeStop: () => sampler.readAfterTimedWork(),
      onProgress: (phase, detail, liveTps) => {
        // M6's detection window is the TIMED work, not the spawn: a server
        // item brackets sampling from its first timed request onward, since
        // model-load idle clocks inside the sampled span would otherwise mask
        // or fabricate a sag. (llama-bench items approximate with the whole
        // item -- their repeats are binary-internal.)
        if (phase !== "loading" && !sensorWindowOpen) {
          sensorWindowOpen = true;
          sampler.pauseVramNow();
          sampler.openSensorWindow();
        }
        const current = sampler.current;
        const memSuffix = ` ram=${current.ram_mib}MiB${current.vram_mib != null ? ` vram=${current.vram_mib}MiB` : ""}`;
        log.info(`${label}: ${phase} (${detail})${liveTps != null ? ` (${liveTps.toFixed(1)} t/s)` : ""}${memSuffix}`);
        worker.sendTick(runId, item.idx, {
          status: phase,
          detail,
          ram_mib: current.ram_mib,
          vram_mib: current.vram_mib,
          live_tps: liveTps ?? null,
        });
      },
      log,
    });
    const bench = { ...measured, warning: joinNotes(measured.warning, load.note) };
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
    logDiagnosticOutput(label, "llama-server", bench.stderr);
    const result = await finalizeSweepItemResult(
      worker,
      job,
      runId,
      item,
      label,
      "llama-server",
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
    // See runSweepItem's identical line (sweepItem.ts) -- same reasoning, same
    // "always printed last, cancelled included" behavior.
    log.info(`${label}: debug log: ${rawJsonPath}`);
    return result;
  } catch (err) {
    job.detach();
    const stats = sampler.stop();
    const message = err instanceof Error ? err.message : String(err);
    const end = job.unfinished("failed", message);
    log.error(
      `${label}: TEST SUMMARY -- engine=llama-server status=${end.status}\n  params: ${formatItemParams(item)}\n  error: ${message}`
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
