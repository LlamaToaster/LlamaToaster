import { fitScale } from "../../../../shared/fitGrade.js";
import { fitLevel, type FitMemory } from "../../../../shared/fitLevel.js";
import { type FitPoint, buildFitArgs, fitPointFromOutput, parseFitOutput } from "../../../../shared/fitParams.js";
import type { FitCheckJobPayload, FitCheckResult, FitCeiling, ModelFitReport } from "../../../../shared/types.js";
import { modelLoadArgs, supportsFlag, readListDevices } from "../binary-probe.js";
import { makeFitCaller } from "../fitMap.js";
import { JobControl } from "../jobControl.js";
import { getInstalledBuild } from "../llama-builds.js";
import { fitWithTableByRow, LAZY_ARGS, modelFacts } from "../loadPlan.js";
import { log } from "../log.js";
import { readSystemRamMib } from "../sampler.js";
import { postFitChecks, postModelFit } from "../vps-client.js";
import { type WorkerServices, sleep, type PreparedModel } from "./services.js";

const DAEMON_FIT_REFUSAL =
  "A model is loaded on this machine, so free memory would read low. Unload it on the Serve page, then check again.";

function sharesRam({ hardware }: WorkerServices): boolean {
  return (
    hardware.unified_memory === true ||
    hardware.platform === "darwin" ||
    hardware.gpu.some((g) => g.vram_dynamic === true)
  );
}

// One llama-fit-params call per model at one
// context (FA on, f16 KV), for the model list's verdicts. Each answer is
// posted as it comes; one model failing never stops the rest.
export async function executeFitCheckJob(
  worker: WorkerServices,
  job: JobControl,
  payload: FitCheckJobPayload
): Promise<void> {
  if (payload.target_keys) return executeModelFitJob(worker, job, payload, payload.target_keys);
  const base = { ctx: payload.ctx, margin_mib: payload.margin_mib, llama_cpp_build: payload.llama_cpp_build };
  const post = async (r: FitCheckResult) => {
    for (let attempt = 0; attempt < 3; attempt++) {
      try {
        await worker.withAuth((token) =>
          postFitChecks(worker.url, token, { machine_id: worker.machineId, results: [r] })
        );
        return;
      } catch (err) {
        log.warn(
          `fit check post failed (attempt ${attempt + 1}/3): ${err instanceof Error ? err.message : String(err)}`
        );
        await sleep(1000 * (attempt + 1));
      }
    }
  };
  const resolvedBuild = getInstalledBuild(worker.buildsDir, payload.llama_cpp_build);
  const fitPath = resolvedBuild?.fit_params_path ?? null;
  if (!fitPath || !(await supportsFlag(fitPath, "--fit-target").catch(() => false))) {
    const error = `llama.cpp build ${payload.llama_cpp_build} has no llama-fit-params with --fit-target on this machine`;
    for (const m of payload.models)
      await post({ ...base, model_id: m.id, source: null, vram_free_mib: null, point: null, error });
    return;
  }
  if (worker.daemonHoldsGpu()) {
    for (const m of payload.models)
      await post({
        ...base,
        model_id: m.id,
        source: null,
        vram_free_mib: null,
        point: null,
        error: DAEMON_FIT_REFUSAL,
      });
    return;
  }
  const deviceArgs = payload.main_gpu != null ? ["-sm", "none", "-mg", String(payload.main_gpu)] : [];
  const loadArgs = await modelLoadArgs(fitPath);
  const canReadByRow = await supportsFlag(fitPath, LAZY_ARGS[0]).catch(() => false);
  const call = makeFitCaller(fitPath, {
    onSpawn: (proc) => job.attach(proc),
    onExit: () => job.detach(),
  });
  for (const [i, model] of payload.models.entries()) {
    if (job.stopped) break;
    const label = model.hf_file ?? model.filename ?? model.id;
    worker.updateJobReport({
      phase: "benchmarking",
      item_idx: i,
      items_total: payload.models.length,
      detail: `sizing ${label}`,
    });
    let prepared: PreparedModel | null = null;
    try {
      prepared = await worker.modelPathOrHeader(model, `fit-check-${i}`);
      const res = await call([
        ...buildFitArgs({
          modelPath: prepared.path,
          ctx: payload.ctx,
          fa: "on",
          marginMib: payload.margin_mib,
          deviceArgs,
        }),
        ...loadArgs,
      ]);
      let parsed = parseFitOutput(res.stdout, res.log);
      if (canReadByRow)
        parsed = fitWithTableByRow(
          parsed,
          await modelFacts(prepared.path),
          payload.ram_budget_mib ?? null,
          sharesRam(worker)
        );
      const point = fitPointFromOutput(parsed, {
        ctx: payload.ctx,
        fa: "on",
        ctk: "f16",
        ctv: "f16",
        marginMib: payload.margin_mib,
        ramBudgetMib: payload.ram_budget_mib ?? null,
      });
      const error =
        point.verdict === "error"
          ? (point.error ??
            (res.timedOut
              ? "llama-fit-params gave no answer in time"
              : `llama-fit-params exited ${res.code ?? "abnormally"}`))
          : null;
      await post({
        ...base,
        model_id: model.id,
        source: prepared.source,
        vram_free_mib: parsed.projectedFreeMib ?? null,
        point: error ? null : point,
        error,
        ...(prepared.fetchedBytes > 0 ? { fetched_bytes: prepared.fetchedBytes } : {}),
      });
      log.info(
        `fit check ${label} @ ${payload.ctx}: ${error ?? `${point.verdict}, ${point.layers_gpu}/${point.layers_total} layers`} (${prepared.source})`
      );
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      log.warn(`fit check ${label} failed: ${message}`);
      await post({
        ...base,
        model_id: model.id,
        source: prepared?.source ?? null,
        vram_free_mib: null,
        point: null,
        error: message.slice(0, 2000),
      });
    } finally {
      await prepared?.cleanup().catch(() => {});
    }
  }
  job.detach();
}

// The "maximum context" line of a fit check (shared/types.ts FitCeiling; the
// bread grades no longer depend on it): a second look at the model's
// maximum context, only when the first answer already fits fully and the model
// was trained on more than was asked.
//   gpu scale: -c left unset, so fit shrinks the context before moving any
//     layer (verified on b12058: a 4B came back "-c 99072 -ngl -1", a 27B
//     "-c 4096 -ngl 20"). Every layer still on the GPU at what it printed is
//     the longest such context; no -c printed means the trained one fits.
//   ddr/cpu scales: fit does not shrink for host memory, so the maximum context is
//     sized directly and judged against RAM.
async function sizeTrainedContext(
  first: FitPoint,
  nCtxTrain: number | null,
  memory: FitMemory,
  askedCtx: number,
  size: (ctx: number | null) => Promise<{ stdout: string; log: string }>,
  parse: (r: { stdout: string; log: string }) => ReturnType<typeof parseFitOutput>,
  marginMib: number,
  cpuOnly: boolean
): Promise<FitCeiling | null> {
  if (nCtxTrain == null || nCtxTrain <= 0) return null;
  // Host memory (no GPU, or an integrated one on ordinary DDR) is judged
  // against RAM; every other machine against the GPU's memory.
  const scale = fitScale(memory);
  const hostScale = scale === "ddr" || scale === "cpu";
  const firstLevel = fitLevel(first, memory);
  if (firstLevel !== "fits" && !(hostScale && firstLevel === "partial")) return null;
  if (nCtxTrain <= askedCtx) return { trained_ctx: nCtxTrain, fits_at_trained: true, max_full_ctx: nCtxTrain };
  const pointAt = (parsed: ReturnType<typeof parseFitOutput>, ctx: number) =>
    fitPointFromOutput(parsed, { ctx, fa: "on", ctk: "f16", ctv: "f16", marginMib, cpuOnly });
  if (hostScale) {
    const res = await size(nCtxTrain);
    const point = pointAt(parse(res), nCtxTrain);
    if (point.verdict === "error") return null;
    const level = fitLevel(point, memory);
    return { trained_ctx: nCtxTrain, fits_at_trained: level != null && level !== "no_fit", max_full_ctx: null };
  }
  const res = await size(null);
  const parsed = parse(res);
  const fitted = parsed.ctx != null && parsed.ctx > 0 ? Math.min(parsed.ctx, nCtxTrain) : nCtxTrain;
  // When fit only shrinks the context it logs "entire model can be fit by
  // reducing context" and prints "-c N -ngl -1" with no per-device layer line,
  // so the point parser has nothing to read: every layer stays (no -ot either).
  const contextOnly = parsed.ngl === -1 && !parsed.ot && /entire model can be fit by reducing context/.test(res.log);
  const point = pointAt(parsed, fitted);
  if (point.verdict === "error" && !contextOnly) return null;
  const allLayers = contextOnly || fitLevel(point, memory) === "fits";
  return {
    trained_ctx: nCtxTrain,
    fits_at_trained: allLayers && fitted >= nCtxTrain,
    max_full_ctx: allLayers ? fitted : null,
  };
}

// "Will it fit?" on the Models page: one
// llama-fit-params call per target at the asked context, or the model's own
// maximum context when that is smaller, with what the machine has available.
// llama.cpp's --list-devices has no row for the CPU, so RAM is the OS's reading.
// Each answer is posted as it comes; one target failing never stops the rest.
async function executeModelFitJob(
  worker: WorkerServices,
  job: JobControl,
  payload: FitCheckJobPayload,
  targetKeys: string[]
): Promise<void> {
  const base = {
    ctx: payload.ctx,
    margin_mib: payload.margin_mib,
    llama_cpp_build: payload.llama_cpp_build,
    backend: payload.llama_cpp_backend,
  };
  const post = async (r: ModelFitReport) => {
    for (let attempt = 0; attempt < 3; attempt++) {
      try {
        await worker.withAuth((token) =>
          postModelFit(worker.url, token, { machine_id: worker.machineId, results: [r] })
        );
        return;
      } catch (err) {
        log.warn(
          `model fit post failed (attempt ${attempt + 1}/3): ${err instanceof Error ? err.message : String(err)}`
        );
        await sleep(1000 * (attempt + 1));
      }
    }
  };
  const fitPath = getInstalledBuild(worker.buildsDir, payload.llama_cpp_build)?.fit_params_path ?? null;
  const ram = async () => {
    const r = await readSystemRamMib();
    return { ram_available_mib: r.availableMib, ram_total_mib: r.totalMib };
  };
  const unified = sharesRam(worker);
  if (!fitPath || !(await supportsFlag(fitPath, "--fit-target").catch(() => false))) {
    const error = `llama.cpp build ${payload.llama_cpp_build} has no llama-fit-params with --fit-target on this machine`;
    const memory = { devices: [], ...(await ram()), unified };
    for (const key of targetKeys) await post({ ...base, target_key: key, source: null, memory, point: null, error });
    return;
  }
  if (worker.daemonHoldsGpu()) {
    const memory = { devices: [], ...(await ram()), unified };
    for (const key of targetKeys)
      await post({ ...base, target_key: key, source: null, memory, point: null, error: DAEMON_FIT_REFUSAL });
    return;
  }
  const devices = (await readListDevices(fitPath).catch(() => [])).map((d) => ({
    name: d.name,
    description: d.description,
    total_mib: d.totalMib,
    free_mib: d.freeMib,
  }));
  const loadArgs = await modelLoadArgs(fitPath);
  const deviceArgs = payload.main_gpu != null ? ["-sm", "none", "-mg", String(payload.main_gpu)] : [];
  const canReadByRow = await supportsFlag(fitPath, LAZY_ARGS[0]).catch(() => false);
  const call = makeFitCaller(fitPath, {
    onSpawn: (proc) => job.attach(proc),
    onExit: () => job.detach(),
  });
  for (const [i, model] of payload.models.entries()) {
    if (job.stopped) break;
    const key = targetKeys[i];
    const label = model.hf_file ?? model.filename ?? model.id;
    worker.updateJobReport({
      phase: "benchmarking",
      item_idx: i,
      items_total: payload.models.length,
      detail: `will it fit: ${label}`,
    });
    const memory = { devices, ...(await ram()), unified };
    let prepared: PreparedModel | null = null;
    try {
      // Exact matches only: another repo's file of the same name is not this one.
      prepared = await worker.modelPathOrHeader(model, `model-fit-${i}`, { exactOnly: true });
      const modelPath = prepared.path;
      const size = (ctx: number | null) =>
        call([...buildFitArgs({ modelPath, ctx, fa: "on", marginMib: payload.margin_mib, deviceArgs }), ...loadArgs]);
      const facts = canReadByRow ? await modelFacts(modelPath) : null;
      const parse = (r: { stdout: string; log: string }) => {
        const p = parseFitOutput(r.stdout, r.log);
        return facts ? fitWithTableByRow(p, facts, memory.ram_available_mib, unified) : p;
      };
      let ctx = payload.ctx;
      let res = await size(ctx);
      let parsed = parse(res);
      if (parsed.nCtxTrain != null && parsed.nCtxTrain > 0 && parsed.nCtxTrain < ctx) {
        ctx = parsed.nCtxTrain;
        res = await size(ctx);
        parsed = parse(res);
      }
      const point = fitPointFromOutput(parsed, {
        ctx,
        fa: "on",
        ctk: "f16",
        ctv: "f16",
        marginMib: payload.margin_mib,
        cpuOnly: devices.length === 0,
      });
      const error =
        point.verdict === "error"
          ? (point.error ??
            (res.timedOut
              ? "llama-fit-params gave no answer in time"
              : `llama-fit-params exited ${res.code ?? "abnormally"}`))
          : null;
      const ceiling = error
        ? null
        : await sizeTrainedContext(
            point,
            parsed.nCtxTrain,
            memory,
            ctx,
            (c) => size(c),
            parse,
            payload.margin_mib,
            devices.length === 0
          ).catch((err) => {
            log.warn(
              `will it fit: ${label} maximum-context check failed: ${err instanceof Error ? err.message : String(err)}`
            );
            return null;
          });
      await post({
        ...base,
        target_key: key,
        source: prepared.source,
        memory,
        point: error ? null : point,
        error,
        ...(ceiling ? { ceiling } : {}),
        ...(prepared.fetchedBytes > 0 ? { fetched_bytes: prepared.fetchedBytes } : {}),
      });
      log.info(
        `will it fit: ${label} @ ${ctx}: ${error ?? `${point.verdict}, ${point.layers_gpu}/${point.layers_total} layers`} ` +
          `(${prepared.source}, ${Math.round(prepared.fetchedBytes / 1048576)} MiB fetched)`
      );
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      log.warn(`will it fit: ${label} failed: ${message}`);
      await post({
        ...base,
        target_key: key,
        source: prepared?.source ?? null,
        memory,
        point: null,
        error: message.slice(0, 2000),
      });
    } finally {
      await prepared?.cleanup().catch(() => {});
    }
  }
  job.detach();
}
