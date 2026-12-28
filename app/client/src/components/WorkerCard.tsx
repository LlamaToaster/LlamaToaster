import { useEffect, useState } from "react";
import { api } from "../api/client";
import { useRocmSupport } from "../api/useRocmSupport";
import type { Worker, Test, LlamaCppRelease } from "../types";
import {
  backendOfAsset,
  detectBackend,
  extractCudaVariant,
  cudaDriverSupports,
  isRocmAssetName,
  findCommunityRocmGpu,
} from "../types";
import { StatusPill, WorkerStatusPill, ElapsedSince } from "./StatusPill";
import { IconCheck, IconDownload, IconPencil, IconTrash } from "./icons";
import { Tooltip } from "./Tooltip";
import { formatBytes, formatDate } from "../utils";
import { SetupCommands } from "./workerCard/setup";
import { BusyPhaseCard, InstallProgressBar } from "./workerCard/InstallProgress";
import { WorkerHardware } from "./workerCard/WorkerHardware";

// Slow background refresh of the "Available to install" list -- the GitHub
// lookup behind it is cached server-side for 5 minutes, so polling faster
// than this would only re-serve the same payload.
const AVAILABLE_BUILDS_POLL_MS = 30_000;

const ROCM_COMMUNITY_TIP =
  "Not on AMD's official ROCm support list, but llama.cpp's ROCm (HIP) builds are widely reported to work on this card. Support is community-driven -- check llama.cpp GitHub issues & discussions, r/LocalLLaMA and ROCm forums for setup tips and known issues on your exact GPU. Vulkan is the safer choice.";

// Shown next to a ROCm/HIP build when this machine has one of the curated
// COMMUNITY_ROCM_GPUS cards. Informational, not a block.
function RocmUnofficialNotice({ gpuModel, platform }: { gpuModel: string; platform: string | null }) {
  return (
    <div className="mt-1 text-xs leading-relaxed text-warning">
      <b>{gpuModel}</b> isn't officially supported by AMD's {platform === "win32" ? "HIP SDK" : "ROCm"}, but ROCm builds
      of llama.cpp are widely reported to work on it. For setup tips and known issues, check the community — llama.cpp
      GitHub discussions, r/LocalLLaMA, ROCm forums. Since it's unofficial, Vulkan builds are the safer choice.
    </div>
  );
}

export function WorkerCard({ worker, onRefresh }: { worker: Worker; onRefresh: () => void }) {
  const rocmSupport = useRocmSupport();
  const [busyTag, setBusyTag] = useState<string | null>(null);
  const [msg, setMsg] = useState("");
  const [available, setAvailable] = useState<LlamaCppRelease[]>([]);
  // Same OS/arch but a backend other than this machine's -- offered through the
  // Backend selector, with a warning.
  const [otherAvailable, setOtherAvailable] = useState<LlamaCppRelease[]>([]);
  // Which backend's builds the install list shows; null = the machine's own.
  const [browseBackend, setBrowseBackend] = useState<string | null>(null);
  const [updateAvailable, setUpdateAvailable] = useState(false);
  // Bumped after every queued action (install/activate/delete/...) so the
  // available-builds fetch below re-runs immediately instead of waiting for
  // its next periodic tick.
  const [buildsNonce, setBuildsNonce] = useState(0);
  const [activeTest, setActiveTest] = useState<Test | undefined>(undefined);
  const [renaming, setRenaming] = useState(false);
  const [nameDraft, setNameDraft] = useState(worker.displayName);

  const inaccessible = worker.status === "offline";

  // Which releases this machine could install -- a live GitHub lookup
  // (cached server-side), not something the worker reports about itself, so
  // it's its own small fetch rather than inline on the Worker object (see
  // app/server/src/routes/workers.ts's GET /api/workers/:id/available-builds).
  // Auto-updates two ways: a slow periodic poll keeps update_available fresh
  // while the page sits open, and a change in the worker's INSTALLED tag set
  // (its heartbeat already refreshes every ~5s via useWorkerStatuses) refires
  // immediately -- that's what pulls a just-installed build out of the
  // "Available to install" list without a manual reload.
  const installedSignature = worker.installedBuilds.map((b) => b.tag).join("|");
  useEffect(() => {
    let cancelled = false;
    let timer: number | undefined;
    const load = () => {
      api
        .getAvailableBuilds(worker.id)
        .then((d) => {
          if (cancelled) return;
          setAvailable(d.available);
          setOtherAvailable(d.other_available ?? []);
          setUpdateAvailable(d.update_available);
        })
        .catch(() => {})
        .finally(() => {
          if (!cancelled) timer = window.setTimeout(load, AVAILABLE_BUILDS_POLL_MS);
        });
    };
    void load();
    return () => {
      cancelled = true;
      if (timer) window.clearTimeout(timer);
    };
  }, [worker.id, installedSignature, buildsNonce]);

  // Worker.activeTestId only names the run (the "no
  // outbound HTTP" also means no inline model_filename/started_at without
  // this second small fetch) -- resolved separately so the running-banner
  // below can show what the old worker-pushed WorkerCurrentRun did.
  useEffect(() => {
    if (!worker.activeTestId) {
      setActiveTest(undefined);
      return;
    }
    let cancelled = false;
    api
      .getTest(worker.activeTestId)
      .then((d) => {
        if (!cancelled) setActiveTest(d.run);
      })
      .catch(() => {
        if (!cancelled) setActiveTest(undefined);
      });
    return () => {
      cancelled = true;
    };
  }, [worker.activeTestId]);

  async function handleShutdown() {
    const busyNote =
      worker.status === "busy"
        ? " It's currently busy -- the shutdown will happen once the current job finishes, not immediately."
        : "";
    if (
      !window.confirm(
        `Shut down the LlamaToaster worker process on ${worker.displayName}?${busyNote} You'll need to start it again yourself (console access, or however it's set up to run).`
      )
    ) {
      return;
    }
    await withBusy("shutdown", () => api.shutdownWorker(worker.id).then(() => undefined), "Shutdown queued");
  }

  async function handleRemove() {
    if (
      !window.confirm(
        `Remove ${worker.displayName}? This deletes it from the Workers list -- its test history is kept, but if this machine reconnects later it'll need to be re-approved as if it were new.`
      )
    ) {
      return;
    }
    await withBusy("remove", () => api.deleteWorker(worker.id).then(() => undefined), "Removed");
  }

  async function commitRename() {
    const trimmed = nameDraft.trim();
    if (!trimmed || trimmed === worker.displayName) {
      setNameDraft(worker.displayName);
      setRenaming(false);
      return;
    }
    setRenaming(false);
    await withBusy("rename", () => api.renameWorker(worker.id, trimmed).then(() => undefined), "Renamed");
  }

  async function withBusy(tag: string, action: () => Promise<void>, doneMsg: string) {
    setBusyTag(tag);
    setMsg("");
    try {
      await action();
      setMsg(doneMsg);
    } catch (err) {
      setMsg(`Error: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setBusyTag(null);
      // Re-pull the available-builds list right away (e.g. an install that
      // already finished by the time the queue accepted the job) rather than
      // waiting for its next periodic tick.
      setBuildsNonce((n) => n + 1);
      onRefresh();
    }
  }

  const installedTags = new Set(worker.installedBuilds.map((b) => b.tag));
  const availableToInstall = available.filter((rel) => !installedTags.has(rel.tag) && rel.assets.length > 0);
  // Flattened to (release, asset) rows, minus anything already on disk (same
  // tag AND same asset -- a different backend of an installed tag is fair game).
  const installedAssets = new Set(worker.installedBuilds.map((b) => `${b.tag}\0${b.asset_name}`));
  const otherToInstall = otherAvailable.flatMap((rel) =>
    rel.assets.filter((a) => !installedAssets.has(`${rel.tag}\0${a.name}`)).map((asset) => ({ rel, asset }))
  );

  // What this machine's hardware calls for, whatever it runs now: activating a
  // build of another backend changes worker.backend, so that is no longer it.
  const detectedBackend =
    worker.platform && worker.hardware
      ? detectBackend(worker.platform, worker.hardware.gpu, rocmSupport)
      : (worker.backend ?? null);
  const shownBackend = browseBackend ?? worker.backend ?? null;
  const otherBackends = Array.from(
    new Set(otherToInstall.map(({ asset }) => backendOfAsset(asset.name)).filter((b): b is string => b != null))
  );
  const backendRisk = (backend: string | null | undefined): string | null =>
    backend && detectedBackend && backend !== detectedBackend
      ? `${backend} is not the backend detected for this machine (${detectedBackend}). It may not work: llama.cpp can crash, or fall back to another device with degraded performance.`
      : null;
  const otherRows = otherToInstall.filter(({ asset }) => backendOfAsset(asset.name) === shownBackend);

  // This worker's own reported NVIDIA driver capability -- decides whether a
  // cuda-13.x variant is installable here or would fail to load at all.
  const driverCudaVersion = worker.hardware?.nvidia_driver?.cuda_version ?? null;

  // This machine's AMD GPU (if it's one of the community-ROCm cards) --
  // drives the notice on ROCm/HIP install rows and downloaded builds.
  const unofficialRocmGpu = worker.hardware ? findCommunityRocmGpu(worker.hardware.gpu, worker.platform ?? "") : null;

  // One install row, shared by the recommended and "other builds" lists.
  // A variant newer than this machine's NVIDIA driver will install fine but
  // fail the moment a benchmark tries to use the GPU (cuInit dies with an
  // unsupported-driver error) -- that's allowed, just loudly flagged here and
  // on the Downloaded list below rather than blocked.
  function renderInstallRow(rel: LlamaCppRelease, asset: LlamaCppRelease["assets"][number], busyKey: string) {
    const variant = extractCudaVariant(asset.name);
    const needsDriverUpdate = variant != null && !cudaDriverSupports(driverCudaVersion, variant);
    const cudart = rel.cudart_assets?.[asset.name];
    const totalSize = asset.size_bytes + (cudart?.size_bytes ?? 0);
    return (
      <li
        key={busyKey}
        className={`flex flex-wrap items-center justify-between gap-2 rounded-lg border px-3 py-2 ${
          needsDriverUpdate ? "border-warning/40 bg-warning/5" : "border-border"
        }`}
      >
        <div className="text-sm">
          <span className="text-fg">{rel.tag}</span>{" "}
          <span className="text-xs text-muted">
            {asset.name} · {formatBytes(totalSize)}
            {cudart ? " (incl. CUDA runtime DLLs)" : ""}
          </span>
          {needsDriverUpdate && (
            <div className="text-xs text-warning">
              NVIDIA driver update needed: this build runs CUDA up to{" "}
              <b>
                {variant!.major}.{variant!.minor}
              </b>
              {driverCudaVersion ? (
                <>
                  , machine supports <b>{driverCudaVersion}</b>
                </>
              ) : null}{" "}
              — GPU tests may fail until it's updated
            </div>
          )}
          {unofficialRocmGpu && isRocmAssetName(asset.name) && (
            <RocmUnofficialNotice gpuModel={unofficialRocmGpu.model} platform={worker.platform} />
          )}
        </div>
        <button
          type="button"
          disabled={busyTag === busyKey}
          onClick={() => {
            const risk = backendRisk(backendOfAsset(asset.name));
            if (risk && !window.confirm(`${risk}\n\nInstall ${rel.tag} anyway?`)) return;
            void withBusy(
              busyKey,
              () => api.installBuild(worker.id, rel.tag, asset.name).then(() => undefined),
              `Queued: install ${rel.tag} (${asset.name})`
            );
          }}
          className="flex items-center gap-1.5 rounded-md border border-border-strong px-2.5 py-1 text-xs font-semibold text-fg hover:border-accent/40 hover:text-accent disabled:opacity-50"
        >
          <IconDownload width={14} height={14} />
          {busyTag === busyKey ? "Queuing…" : "Install"}
        </button>
      </li>
    );
  }

  // A serial job in its downloading/extracting phase with no run attached is
  // a build install in flight (benchmark jobs always carry activeTestId) --
  // render it as a real progress bar instead of the plain busy text.
  const installProgress =
    !inaccessible && !worker.activeTestId && worker.activeJobProgress
      ? worker.activeJobProgress.phase === "downloading" || worker.activeJobProgress.phase === "extracting"
        ? worker.activeJobProgress
        : undefined
      : undefined;

  return (
    <div id={`machine-${worker.id}`} className="scroll-mt-4 border-t-2 border-border pt-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        {renaming ? (
          <input
            autoFocus
            value={nameDraft}
            onChange={(e) => setNameDraft(e.target.value)}
            onBlur={() => void commitRename()}
            onKeyDown={(e) => {
              if (e.key === "Enter") void commitRename();
              else if (e.key === "Escape") {
                setNameDraft(worker.displayName);
                setRenaming(false);
              }
            }}
            maxLength={100}
            className="rounded-lg border border-border-strong bg-surface px-2 py-1 text-lg font-semibold text-fg outline-none focus:border-accent/50"
          />
        ) : (
          <button
            type="button"
            onClick={() => {
              setNameDraft(worker.displayName);
              setRenaming(true);
            }}
            className="group/rename flex items-center gap-1.5 text-left"
            title="Rename this machine"
          >
            <h3 className="text-lg font-semibold text-fg">{worker.displayName}</h3>
            <IconPencil
              width={13}
              height={13}
              className="flex-none text-muted opacity-0 transition-opacity group-hover/rename:opacity-100"
            />
          </button>
        )}
        <div className="flex items-center gap-2">
          {worker.backend && <StatusPill label={worker.backend} tone="muted" />}
          {/* Sensor availability declared UP
              FRONT, so its absence on a sensorless box is stated rather than
              mysterious. */}
          {worker.sensors ? (
            <StatusPill
              label={
                worker.sensors.clock && worker.sensors.temp
                  ? "clock · temp available"
                  : worker.sensors.clock
                    ? "clock only"
                    : worker.sensors.temp
                      ? "temp only"
                      : "no sensors"
              }
              tone={worker.sensors.clock || worker.sensors.temp ? "accent" : "muted"}
            />
          ) : (
            <StatusPill label="sensors unreported" tone="muted" />
          )}
          {worker.cpuIsa && <StatusPill label={worker.cpuIsa} tone="muted" />}
          <StatusPill label={worker.codeVersion ?? "version unknown"} tone="muted" />
          <WorkerStatusPill inaccessible={inaccessible} />
          {!inaccessible && (
            <button
              type="button"
              onClick={() => void handleShutdown()}
              disabled={busyTag !== null}
              className="flex-none text-xs font-semibold text-muted hover:text-danger disabled:opacity-50"
              title="Queue a shutdown -- the worker process exits once it's free (or right away if idle)"
            >
              {busyTag === "shutdown" ? "Queuing…" : "Shut down"}
            </button>
          )}
        </div>
      </div>

      {inaccessible && (
        <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
          <p className="text-sm text-muted">
            This machine hasn't checked in recently. It may be offline, asleep, or disconnected.
          </p>
          <button
            type="button"
            onClick={() => void handleRemove()}
            disabled={busyTag !== null}
            className="flex-none text-xs font-semibold text-muted hover:text-danger disabled:opacity-50"
          >
            {busyTag === "remove" ? "Removing…" : "Remove worker"}
          </button>
        </div>
      )}
      <SetupCommands platform={worker.platform} />
      {!inaccessible && worker.status === "busy" && (
        <>
          {activeTest ? (
            <p className="mt-3 text-sm text-fg">
              Running <span className="font-medium">{activeTest.model_filename ?? activeTest.model_id}</span>{" "}
              <span className="text-muted">
                — <ElapsedSince startedAt={activeTest.started_at} />
              </span>
            </p>
          ) : installProgress ? (
            <InstallProgressBar progress={installProgress} />
          ) : worker.activeJobProgress ? (
            <BusyPhaseCard phase={worker.activeJobProgress.phase} detail={worker.activeJobProgress.detail} />
          ) : (
            // Busy but no progress beat yet (job just claimed, or a build
            // install still queued behind one) -- animated rather than the
            // old static "Busy" text that read as stuck.
            <BusyPhaseCard />
          )}
        </>
      )}

      {!inaccessible && (
        <>
          <WorkerHardware worker={worker} />
          {updateAvailable && (
            <div className="mt-2">
              <StatusPill label="update available" tone="warning" />
            </div>
          )}

          <div className="mt-4">
            <h4 className="text-xs font-semibold text-muted">Downloaded</h4>
            {worker.installedBuilds.length === 0 ? (
              <p className="mt-1.5 text-sm text-muted">No builds installed yet.</p>
            ) : (
              <ul className="mt-1.5 flex flex-col gap-1.5">
                {worker.installedBuilds.map((b) => {
                  // Same driver-vs-build check as the install list, applied to
                  // what's ALREADY on disk -- an installed CUDA build newer
                  // than the driver stays usable-looking but is flagged: GPU
                  // tests against it will die at cuInit until the driver
                  // catches up.
                  const variant = extractCudaVariant(b.asset_name);
                  const needsDriverUpdate = variant != null && !cudaDriverSupports(driverCudaVersion, variant);
                  return (
                    <li
                      key={b.tag}
                      className={`flex flex-wrap items-center justify-between gap-2 rounded-lg border px-3 py-2 ${
                        needsDriverUpdate ? "border-warning/40 bg-warning/5" : "border-border"
                      } bg-surface-raised`}
                    >
                      <div className="flex items-center gap-2 text-sm">
                        {b.active ? (
                          <span className="flex items-center gap-1 text-success">
                            <IconCheck width={14} height={14} /> {b.tag}
                          </span>
                        ) : (
                          <span className="text-fg">{b.tag}</span>
                        )}
                        <span className="text-xs text-muted">
                          {b.asset_name} · installed {formatDate(b.installed_at)}
                          {b.cudart_name ? " · CUDA runtime DLLs included" : ""}
                        </span>
                        {unofficialRocmGpu && isRocmAssetName(b.asset_name) && (
                          <Tooltip text={ROCM_COMMUNITY_TIP}>
                            <StatusPill label="unofficial ROCm" tone="warning" />
                          </Tooltip>
                        )}
                        {backendRisk(backendOfAsset(b.asset_name)) && (
                          <Tooltip text={backendRisk(backendOfAsset(b.asset_name))!}>
                            <StatusPill label={`${backendOfAsset(b.asset_name)}: not detected`} tone="warning" />
                          </Tooltip>
                        )}
                      </div>
                      <div className="flex items-center gap-2">
                        {needsDriverUpdate && (
                          <span className="text-xs font-medium text-warning">
                            GPU tests may fail — update NVIDIA driver
                          </span>
                        )}
                        {b.active ? (
                          <StatusPill label="active" tone="accent" />
                        ) : (
                          <>
                            <button
                              type="button"
                              disabled={busyTag === b.tag}
                              onClick={() => {
                                const risk = backendRisk(backendOfAsset(b.asset_name));
                                if (
                                  risk &&
                                  !window.confirm(
                                    `${risk}\n\nThis machine's tests will run on this build. Activate ${b.tag} anyway?`
                                  )
                                ) {
                                  return;
                                }
                                void withBusy(
                                  b.tag,
                                  () => api.activateBuild(worker.id, b.tag).then(() => undefined),
                                  `Queued: activate ${b.tag}`
                                );
                              }}
                              className="rounded-md bg-accent px-2.5 py-1 text-xs font-semibold text-accent-fg disabled:opacity-50"
                            >
                              Activate
                            </button>
                            <button
                              type="button"
                              disabled={busyTag === b.tag}
                              onClick={() => {
                                if (!window.confirm(`Delete build ${b.tag} from ${worker.displayName}?`)) return;
                                void withBusy(
                                  b.tag,
                                  () => api.deleteBuild(worker.id, b.tag).then(() => undefined),
                                  `Queued: delete ${b.tag}`
                                );
                              }}
                              className="rounded-md border border-border-strong p-1.5 text-muted hover:border-danger/40 hover:text-danger disabled:opacity-50"
                              aria-label={`Delete ${b.tag}`}
                            >
                              <IconTrash width={14} height={14} />
                            </button>
                          </>
                        )}
                      </div>
                    </li>
                  );
                })}
              </ul>
            )}
          </div>

          <div className="mt-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h4 className="m-0 text-xs font-semibold text-muted">Available to install</h4>
              {otherBackends.length > 0 && worker.backend && (
                <label className="flex items-center gap-1.5 text-xs text-muted">
                  Backend
                  <select
                    value={shownBackend ?? ""}
                    onChange={(e) => setBrowseBackend(e.target.value === worker.backend ? null : e.target.value)}
                    className="rounded border border-border-strong bg-surface px-1.5 py-0.5 text-xs text-fg outline-none focus:border-accent"
                  >
                    {Array.from(
                      new Set([worker.backend, ...otherBackends, ...(shownBackend ? [shownBackend] : [])])
                    ).map((b) => (
                      <option key={b} value={b}>
                        {b}
                        {b === detectedBackend ? " (auto-detected)" : ""}
                      </option>
                    ))}
                  </select>
                </label>
              )}
            </div>
            {backendRisk(shownBackend) && (
              <p
                role="alert"
                className="mt-1.5 rounded-lg border border-warning/40 bg-warning/5 px-3 py-2 text-xs text-warning"
              >
                {backendRisk(shownBackend)}
              </p>
            )}
            {shownBackend === (worker.backend ?? null) ? (
              availableToInstall.length === 0 ? (
                <p className="mt-1.5 text-sm text-muted">Nothing new for this platform/backend.</p>
              ) : (
                <ul className="mt-1.5 flex max-h-64 flex-col gap-1.5 overflow-y-auto">
                  {/* CUDA variants are ordered best-first by the server (see
                      sortAssetsForWorker), so assets[0] is the one to offer. */}
                  {availableToInstall.map((rel) => renderInstallRow(rel, rel.assets[0], rel.tag))}
                </ul>
              )
            ) : otherRows.length === 0 ? (
              <p className="mt-1.5 text-sm text-muted">Already installed: activate it above.</p>
            ) : (
              <>
                <p className="mt-1.5 text-xs text-muted">Only the newest release of each variant is listed.</p>
                <ul className="mt-1.5 flex max-h-64 flex-col gap-1.5 overflow-y-auto">
                  {otherRows.map(({ rel, asset }) => renderInstallRow(rel, asset, `${rel.tag}:${asset.name}`))}
                </ul>
              </>
            )}
          </div>
        </>
      )}

      {msg && <p className="mt-3 text-sm text-muted">{msg}</p>}
    </div>
  );
}
