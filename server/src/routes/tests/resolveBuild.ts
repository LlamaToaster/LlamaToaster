// Which llama.cpp build a new test runs on.
import { assetMatchesWorker, buildInstallPayload, filterReleasesForWorker, getReleases } from "../../github-releases.js";
import { backendVisibleGpus } from "../../../../shared/types.js";
import type { Backend, InstallBuildJobPayload, Worker } from "../../../../shared/types.js";

type BuildOrError =
  | { tag: string; deviceName?: string; alreadyInstalled: true }
  | { tag: string; deviceName?: string; alreadyInstalled: false; installPayload: InstallBuildJobPayload }
  | { error: string };
export type ResolvedBuild = Exclude<BuildOrError, { error: string }>;

// Resolves which build a run should execute against, reading entirely from
// the worker's own last-reported state (its heartbeat cache, see
// repo.workerRepo) instead of a live HTTP round trip -- there is no outbound
// HTTP to workers anywhere in the server under the pull model
// (MULTIUSER_PLAN.md §1.12). Matches installed builds by tag/asset name,
// never by a stored "backend" field on InstalledBuild -- it doesn't exist,
// see assetMatchesWorker.
export async function resolveBuildForRun(
  worker: Worker,
  backend: Backend,
  mainGpu: number | undefined
): Promise<BuildOrError> {
  const { platform, arch } = worker;
  if (!platform || !arch) {
    // Can't happen once the caller's offline check has passed --
    // recordHeartbeat always sets platform/arch/hardware together in the
    // same write. Defensive only.
    return { error: "worker has not reported its platform/hardware yet" };
  }

  // Tier-1 backend_device_name fallback (see shared/types.ts's
  // Test.backend_device_name) -- from the worker's own cached hardware, not a
  // live fetch.
  let deviceName: string | undefined;
  if (worker.hardware) {
    const visible = backendVisibleGpus(worker.hardware.gpu, backend);
    const picked = mainGpu != null ? visible[mainGpu] : visible[0];
    deviceName = picked?.model || picked?.vendor || undefined;
  }

  // The build the user activated, when it serves this backend: the Machines page
  // promises that choice is what runs. Else the first that matches.
  const matchingInstalled = worker.installedBuilds.filter((b) => assetMatchesWorker(b.asset_name, platform, arch, backend));
  const alreadyInstalled = matchingInstalled.find((b) => b.active) ?? matchingInstalled[0];
  if (alreadyInstalled) {
    return { tag: alreadyInstalled.tag, deviceName, alreadyInstalled: true };
  }

  // Nothing installed for this backend -- find the latest release with an
  // asset that actually matches this worker (mirrors WorkerCard.tsx's
  // client-side filter).
  let releases;
  try {
    releases = await getReleases();
  } catch (err) {
    return {
      error: `no llama.cpp build installed for backend "${backend}" on this worker, and GitHub releases are unreachable: ${
        err instanceof Error ? err.message : String(err)
      }`,
    };
  }
  // driver's max CUDA version (HardwareInfo.nvidia_driver) orders variants
  // best-first, so assets[0] below is the newest toolkit this box can
  // actually load -- see shared/types.ts's sortAssetsForWorker.
  const matching = filterReleasesForWorker(
    releases,
    platform,
    arch,
    backend,
    worker.hardware?.nvidia_driver?.cuda_version ?? null
  ).filter((r) => r.assets.length > 0);
  if (matching.length === 0) {
    return { error: `no installable llama.cpp release found for backend "${backend}" on ${platform}/${arch}` };
  }
  const release = matching[0];
  const asset = release.assets[0];
  return {
    tag: release.tag,
    deviceName,
    alreadyInstalled: false,
    // buildInstallPayload carries the matching cudart redistributable for
    // CUDA builds -- identical to the Workers page's manual-install route.
    installPayload: buildInstallPayload(release, asset),
  };
}
