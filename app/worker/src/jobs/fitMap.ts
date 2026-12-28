import type { FitPoint } from "../../../../shared/fitParams.js";
import type { FitMapJobPayload } from "../../../../shared/types.js";
import { supportsFlag } from "../binary-probe.js";
import { makeFitCaller, runFitMap } from "../fitMap.js";
import { JobControl } from "../jobControl.js";
import { getInstalledBuild } from "../llama-builds.js";
import { log, setRunLogFile } from "../log.js";
import { HttpError, postFitPoints, postKvSupport } from "../vps-client.js";
import { TICK_INTERVAL_MS, type WorkerServices, sleep, type PreparedModel } from "./services.js";

// Steps 1 / 1' / 4 / 5: llama-fit-params only, no model load. Points stream
// to the server in small batches as they come in; the run's single item
// carries progress and the final outcome.
export async function executeFitMapJob(
  worker: WorkerServices,
  job: JobControl,
  payload: FitMapJobPayload
): Promise<void> {
  const resolvedBuild = getInstalledBuild(worker.buildsDir, payload.llama_cpp_build);
  if (!resolvedBuild) throw new Error(`build ${payload.llama_cpp_build} is not installed on this worker`);
  const runId = payload.run_id;
  const fitPath = resolvedBuild.fit_params_path;
  if (!fitPath || !(await supportsFlag(fitPath, "--fit-target").catch(() => false))) {
    await worker.safeItemTerminal(runId, 0, {
      status: "failed_unsupported",
      error: `llama.cpp build ${resolvedBuild.tag} has no llama-fit-params with --fit-target -- install a newer build to map context against layers`,
    });
    return;
  }

  setRunLogFile(worker.runLogFilePath(runId));
  // The file itself when it is here, else its header from Hugging Face.
  let prepared: PreparedModel;
  try {
    prepared = await worker.modelPathOrHeader(payload.model, `fit-map-${runId}`);
  } catch (err) {
    setRunLogFile(null);
    throw err;
  }
  const modelPath = prepared.path;
  if (prepared.source === "header") {
    log.info(
      `run ${runId}: ${payload.model.hf_file} is not on this machine -- sizing it from its header (${Math.round(prepared.fetchedBytes / 1048576)} MiB fetched)`
    );
  }
  const spec = payload.spec;
  const deviceArgs =
    spec.machine === "cpu"
      ? ["-dev", "none"]
      : payload.main_gpu != null
        ? ["-sm", "none", "-mg", String(payload.main_gpu)]
        : [];
  log.info(
    `run ${runId}: fit map -- ${spec.machine}, margin ${spec.margin_mib} MiB, contexts ${spec.ctx_stops.join("/")}, ` +
      `KV detection ${spec.kv_detect ? "on" : "off"}, KV map ${spec.kv_fit ? "on" : "off"}`
  );
  worker.sendTick(runId, 0, { status: "processing", detail: "starting llama-fit-params" });

  // Batched so a few hundred calls don't become a few hundred requests; a
  // failed post is retried with the next batch rather than lost.
  const FIT_POINTS_PER_POST = 200;
  let pending: FitPoint[] = [];
  let lastFlush = 0;
  const flush = async (force: boolean) => {
    if (pending.length === 0) return;
    if (!force && pending.length < 8 && Date.now() - lastFlush < 3000) return;
    lastFlush = Date.now();
    // Chunked: after an outage the backlog can pass the server's per-post cap,
    // and one oversized post would then be refused forever.
    while (pending.length > 0) {
      const batch = pending.slice(0, FIT_POINTS_PER_POST);
      try {
        await worker.withAuth((token) =>
          postFitPoints(worker.url, token, runId, { machine_id: worker.machineId, points: batch })
        );
        pending = pending.slice(batch.length);
      } catch (err) {
        const status = err instanceof HttpError ? err.status : null;
        // 4xx other than timeout/rate-limit won't change on retry (closed run,
        // invalid point): drop the batch instead of resending it every flush.
        if (status !== null && status >= 400 && status < 500 && status !== 408 && status !== 429) {
          log.warn(`fit points refused, dropping ${batch.length}: ${err instanceof Error ? err.message : String(err)}`);
          pending = pending.slice(batch.length);
          continue;
        }
        log.warn(`fit points post failed (will retry): ${err instanceof Error ? err.message : String(err)}`);
        return;
      }
    }
  };
  let lastTick = 0;
  try {
    const outcome = await runFitMap({
      spec,
      modelPath,
      backend: payload.llama_cpp_backend,
      deviceArgs,
      kvKnown: payload.kv_known,
      ramBudgetMib: payload.ram_budget_mib ?? null,
      call: makeFitCaller(fitPath, {
        onSpawn: (proc) => job.attach(proc),
        onExit: () => job.detach(),
      }),
      report: {
        point: async (p) => {
          pending.push(p);
          await flush(false);
        },
        kvRows: async (rows) => {
          await flush(true);
          // Losing the KV rows costs the support list, not the map: the
          // per-size points that follow are posted regardless.
          for (let attempt = 0; attempt < 3; attempt++) {
            try {
              await worker.withAuth((token) =>
                postKvSupport(worker.url, token, runId, { machine_id: worker.machineId, rows })
              );
              return;
            } catch (err) {
              log.warn(
                `KV support post failed (attempt ${attempt + 1}/3): ${err instanceof Error ? err.message : String(err)}`
              );
              await sleep(1000 * (attempt + 1));
            }
          }
        },
        progress: (done, total, detail) => {
          worker.updateJobReport({
            phase: "benchmarking",
            item_idx: 0,
            items_total: 1,
            detail: `${detail} (${done}/${total})`,
          });
          const now = Date.now();
          if (now - lastTick < TICK_INTERVAL_MS) return;
          lastTick = now;
          worker.sendTick(runId, 0, { status: "processing", detail: `${detail} · ${done} of ~${total} calls` });
        },
      },
      shouldStop: () => job.stopped,
      waitWhilePaused: () => job.waitWhilePaused(),
      log,
    });
    for (let attempt = 0; attempt < 3 && pending.length > 0; attempt++) await flush(true);
    const answered = outcome.points.filter((p) => p.verdict !== "error").length;
    log.info(
      `run ${runId}: fit map finished -- ${outcome.calls} calls, ${answered}/${outcome.points.length} points answered`
    );
    if (outcome.stopped) {
      await worker.safeItemTerminal(runId, 0, { status: "cancelled", error: "cancelled by user" });
    } else if (answered === 0) {
      const firstError = outcome.points.find((p) => p.error)?.error ?? "no answers";
      await worker.safeItemTerminal(runId, 0, {
        status: "failed",
        error: `llama-fit-params produced no usable answer: ${firstError}`,
      });
    } else {
      await worker.safeItemTerminal(runId, 0, { status: "done" });
    }
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    log.error(`run ${runId}: fit map failed: ${message}`);
    await flush(true);
    await worker.safeItemTerminal(runId, 0, {
      ...job.unfinished("failed", message),
    });
  } finally {
    job.detach();
    await prepared.cleanup().catch(() => {});
    setRunLogFile(null);
    worker.updateJobReport({ phase: "finalizing", detail: "pushing run log" });
    await worker.pushTestLogIfPresent(runId);
  }
}
