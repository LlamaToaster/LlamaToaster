// The files of one Hugging Face repo, by bit width, each with Download.

import { groupHfFilesByTier, type HfQuantChip } from "../../modelGrouping";
import type { HfFileEntry } from "../../types";
import { formatBytes, hfFileUrl } from "../../utils";
import { IconCheck, IconDownload } from "../icons";
import { FitMark } from "../modelFit/FitMark";
import { downloadKey } from "./downloadState";
import { fitItemForChip, type FitPrompt } from "./fitItems";
import type { Downloads } from "./useDownloads";
import type { ModelCatalog } from "./useModelCatalog";
import { WillItFitButton } from "./WillItFitButton";

export interface RepoFilesContext {
  downloadWorker: string;
  downloads: Downloads;
  catalog: ModelCatalog;
  fit: FitPrompt;
}

export function HfRepoFiles({
  repoId,
  files,
  ...context
}: { repoId: string; files: HfFileEntry[] } & RepoFilesContext) {
  const { downloadWorker, catalog, fit } = context;
  const tiers = groupHfFilesByTier(files);
  const quants = tiers.flatMap((t) => t.chips).filter((c) => c.kind === "quant");
  return (
    <div>
      {quants.length > 0 && (
        <div className="flex items-center justify-end px-4 pt-2.5">
          <WillItFitButton
            onClick={() =>
              fit.openForAll(
                repoId.slice(repoId.indexOf("/") + 1),
                quants.map((c) => fitItemForChip(repoId, c, catalog.models, catalog.locations)),
                downloadWorker || undefined
              )
            }
          />
        </div>
      )}
      {tiers.map((tier) => (
        <div key={tier.label} className="flex items-start gap-3.5 border-t border-border/60 px-4 py-2 first:border-t-0">
          <div className="w-14 shrink-0 pt-1.5 text-[11px] font-semibold text-muted">{tier.label}</div>
          <div className="flex flex-1 flex-wrap content-start gap-1.5">
            {tier.chips.map((chip) => (
              <HfChip key={chip.file} repoId={repoId} chip={chip} {...context} />
            ))}
          </div>
        </div>
      ))}
    </div>
  );
}

// One chip of a Hugging Face repo's bit-width table: fit mark, the quant's link,
// its size, and Download -- which for a split model queues every shard.
function HfChip({
  repoId,
  chip,
  downloadWorker,
  downloads,
  catalog,
  fit,
}: { repoId: string; chip: HfQuantChip } & RepoFilesContext) {
  const { downloading, progress, handleDownload } = downloads;
  const item = fitItemForChip(repoId, chip, catalog.models, catalog.locations);
  const fitWorker = downloadWorker || undefined;
  const state = fit.stateOf(fitWorker, item.key);
  const inFlight = chip.files.filter((f) => downloading[downloadKey(downloadWorker, repoId, f.path)]);
  const bytes = chip.files.reduce(
    (sum, f) => sum + (progress[downloadKey(downloadWorker, repoId, f.path)]?.bytes ?? 0),
    0
  );
  const pct =
    inFlight.length > 0 && chip.sizeBytes > 0 ? Math.min(100, Math.round((bytes / chip.sizeBytes) * 100)) : null;
  const onMachine = !!fitWorker && item.isLocalOn(fitWorker);
  return (
    // An MTP head or a DFlash/DSpark/EAGLE3 draft carries Hugging Face's badge
    // and tooltip (ours in its words where it has none) and no fit mark.
    <span
      title={chip.aux?.tooltip}
      className="inline-flex items-center gap-1.5 rounded-md border border-border bg-surface px-2 py-1 text-xs text-fg"
    >
      {chip.kind === "quant" && (
        <FitMark state={state} subject={chip.label} onClick={() => fit.openForOne(item, fitWorker, state)} />
      )}
      {(chip.kind === "mmproj" || chip.kind === "imatrix" || chip.aux) && (
        <span className="rounded border border-border px-1 font-mono text-[9.5px] text-muted">
          {chip.aux?.label ?? chip.kind}
        </span>
      )}
      <a
        href={hfFileUrl(repoId, chip.file)}
        target="_blank"
        rel="noreferrer"
        className="font-mono font-semibold text-fg hover:text-accent hover:underline"
      >
        {chip.label}
      </a>
      <span className="font-mono text-[11px] tabular-nums text-muted">
        {formatBytes(chip.sizeBytes)}
        {chip.files.length > 1 ? ` · ${chip.files.length} parts` : ""}
      </span>
      {onMachine ? (
        <IconCheck width={12} height={12} className="shrink-0 text-success" aria-label="Already on this machine" />
      ) : (
        <button
          type="button"
          disabled={inFlight.length > 0}
          onClick={() => {
            for (const f of chip.files) void handleDownload(repoId, f);
          }}
          title={chip.files.length > 1 ? `Download all ${chip.files.length} parts` : "Download"}
          aria-label={`Download ${chip.label}`}
          className="flex items-center gap-1 rounded text-muted hover:text-accent disabled:opacity-60"
        >
          <IconDownload width={12} height={12} />
          {inFlight.length > 0 && (
            <span className="font-mono text-[11px]">{pct !== null && pct > 0 ? `${pct}%` : "…"}</span>
          )}
        </button>
      )}
    </span>
  );
}
