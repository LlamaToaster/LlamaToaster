// One machine's section in "My models": its model groups, and each group's
// files by bit width.

import { groupQuantsByTier, type ModelGroup, resolveQuant } from "../../modelGrouping";
import { fitTargetKey } from "../../../../../shared/fitLevel.js";
import { isDraftModel, type Model, type Worker } from "../../types";
import { formatBytes, formatParamsB, formatShortRelativeTime, hfFileUrl, hfRepoUrl, modelParamsB } from "../../utils";
import { IconAlertTriangle, IconChevronDown, IconRefreshCw, IconX } from "../icons";
import { FitMark } from "../modelFit/FitMark";
import { type FitPrompt, fitItemForModel } from "./fitItems";
import { badgeState, findWorkerModelFile, openGroupKey } from "./modelRows";
import type { ModelCatalog } from "./useModelCatalog";
import { WillItFitButton } from "./WillItFitButton";

export function WorkerModels({
  worker,
  subset,
  groups,
  orphans,
  open,
  onToggle,
  openGroupKeys,
  toggleGroupOpen,
  fit,
  catalog,
}: {
  worker: Worker;
  /** This machine's files after the filters. */
  subset: Model[];
  groups: ModelGroup[];
  orphans: Model[];
  open: boolean;
  onToggle: (open: boolean) => void;
  openGroupKeys: string[];
  toggleGroupOpen: (key: string) => void;
  fit: FitPrompt;
  catalog: ModelCatalog;
}) {
  return (
    <details open={open} onToggle={(e) => onToggle(e.currentTarget.open)} className="group border-t border-border">
      <summary className="flex cursor-pointer items-center justify-between px-4 py-2.5 text-sm font-semibold text-fg">
        <span className="flex items-center gap-2">
          {worker.displayName}
          <span className="text-xs font-normal text-muted">
            ({subset.length} file{subset.length === 1 ? "" : "s"}
            {subset.length > 0 ? ` · ${formatBytes(subset.reduce((n, m) => n + m.size_bytes, 0))}` : ""})
          </span>
        </span>
        <IconChevronDown width={16} height={16} className="transition-transform group-open:rotate-180" />
      </summary>
      <div className="border-t border-border">
        {subset.length === 0 ? (
          <p className="px-4 py-3 text-sm text-muted">No models on this worker.</p>
        ) : (
          <>
            {groups.map((group) => {
              const openKey = openGroupKey(group, worker.id);
              return (
                <ModelGroupRow
                  key={openKey}
                  group={group}
                  worker={worker}
                  isOpen={openGroupKeys.includes(openKey)}
                  onToggle={() => toggleGroupOpen(openKey)}
                  fit={fit}
                  catalog={catalog}
                />
              );
            })}
            {orphans.length > 0 && (
              // Every entry here is an MTP draft whose paired base isn't
              // in this worker's subset (orphanDrafts) -- most often
              // because its hf_repo doesn't match any registered base's,
              // so buildModelGroups never nested it under a group at all.
              // Still gets its own labeled subsection rather than
              // rendering as anonymous standalone badges indistinguishable
              // from a normal quant file.
              <div className="border-t-2 border-border/80">
                <div className="px-4 pt-3 pb-1 text-[11px] text-muted">
                  <span className="font-semibold text-fg">MTP companions</span>
                  <span className="text-muted/70"> — no matching base model on this worker</span>
                </div>
                <TierRow
                  label="MTP"
                  subtitle={`${orphans.length} file${orphans.length === 1 ? "" : "s"}`}
                  quants={orphans}
                  worker={worker}
                  fit={fit}
                  catalog={catalog}
                />
              </div>
            )}
          </>
        )}
      </div>
    </details>
  );
}

function ModelGroupRow({
  group,
  worker,
  isOpen,
  onToggle,
  fit,
  catalog,
}: {
  group: ModelGroup;
  worker: Worker;
  isOpen: boolean;
  onToggle: () => void;
  fit: FitPrompt;
  catalog: ModelCatalog;
}) {
  const { locations, paramLookupBusyId, paramLookupErr, lookupParamCount } = catalog;
  // A companion MTP draft file that shares its hf_repo with more than one
  // quant in this group is attached to each of those quants' own
  // ModelQuantEntry.drafts (buildModelGroups) so ModelPicker.tsx can offer
  // it as a pairing for any of them -- but it's still just one physical
  // file on disk, so de-dupe by id before listing/counting it here. Without
  // this, a 2-quant group sharing 1 draft rendered that draft's row twice
  // (with a duplicate React key) and double-counted it in the aggregate.
  const seenDraftIds = new Set<string>();
  const uniqueDrafts = group.quants
    .flatMap((q) => q.drafts)
    .filter((d) => (seenDraftIds.has(d.id) ? false : (seenDraftIds.add(d.id), true)));
  const totalFiles = group.quants.length + uniqueDrafts.length;
  const totalBytes =
    group.quants.reduce((n, q) => n + q.base.size_bytes, 0) + uniqueDrafts.reduce((n, d) => n + d.size_bytes, 0);
  // Params is the same across every quant sibling (same underlying model,
  // just quantized differently) -- shown once here instead of repeating it
  // on every badge. The smallest quant (quants[0], after buildModelGroups'
  // own sort) stands in as the group's representative value, same
  // convention sortModelGroups already uses for author/family/size sorts --
  // its own param-count lookup/backfill button lives here too, for the
  // same reason.
  const repModel = group.quants[0].base;
  const groupParamsB = modelParamsB(repModel);
  const isEstimatedGroupParams = groupParamsB !== null && typeof repModel.metadata.param_count !== "number";
  const tiers = groupQuantsByTier(group.quants);
  // "author / repo-name" the way HF shows it, the name linking to the model
  // card -- taken from the representative quant's own repo rather than
  // group.label, which strips a "-GGUF" suffix for grouping purposes. A
  // manually-registered local model has no repo, so it keeps group.label.
  const slash = repModel.hf_repo?.indexOf("/") ?? -1;
  const repoAuthor = repModel.hf_repo && slash > 0 ? repModel.hf_repo.slice(0, slash) : null;
  const repoName = repModel.hf_repo && slash > 0 ? repModel.hf_repo.slice(slash + 1) : group.label;

  return (
    // border-t (not just the individual rows' own hairline) is what
    // actually separates one group from the next -- without it here, a
    // group header sat flush against the previous group's last row with
    // nothing visually marking the boundary between them.
    <div className="border-t-2 border-border/80 first:border-t-0">
      {/* Collapsed by default: one line with just the quant codes. Clicking
          anywhere on the line that isn't its own link/button toggles the
          full tier view below. */}
      <div
        onClick={(e) => {
          if ((e.target as HTMLElement).closest("a, button")) return;
          onToggle();
        }}
        className={`flex cursor-pointer flex-wrap items-center gap-2 px-4 hover:bg-surface-raised/40 ${isOpen ? "pt-3 pb-2" : "py-2.5"}`}
      >
        <span className="text-[13.5px]">
          {repoAuthor && <span className="text-muted">{repoAuthor} / </span>}
          {repModel.hf_repo ? (
            <a
              href={hfRepoUrl(repModel.hf_repo)}
              target="_blank"
              rel="noreferrer"
              className="font-semibold text-fg hover:text-accent hover:underline"
              title="Open the model card on Hugging Face"
            >
              {repoName}
            </a>
          ) : (
            <span className="font-semibold text-fg">{repoName}</span>
          )}
        </span>
        <span className="text-xs text-muted">· {group.family}</span>
        {groupParamsB !== null && (
          <span className="inline-flex items-center rounded border border-border bg-surface-raised px-1.5 py-0.5 font-mono text-xs font-bold text-fg">
            {formatParamsB(groupParamsB)}
          </span>
        )}
        {isEstimatedGroupParams && repModel.hf_repo && (
          <button
            type="button"
            disabled={paramLookupBusyId === repModel.id}
            onClick={() => lookupParamCount(repModel)}
            className="flex h-5 w-5 items-center justify-center rounded text-muted hover:bg-surface hover:text-accent disabled:opacity-50"
            title="Look up the real parameter count from Hugging Face"
            aria-label={`Look up real parameter count for ${group.label}`}
          >
            <IconRefreshCw
              width={12}
              height={12}
              className={paramLookupBusyId === repModel.id ? "animate-spin" : undefined}
            />
          </button>
        )}
        {!isOpen && (
          <span className="flex flex-wrap items-center gap-1">
            {group.quants.map((q) => {
              const state = fit.stateOf(worker.id, fitTargetKey(q.base));
              return (
                <span
                  key={q.base.id}
                  className="inline-flex items-center gap-1 rounded border border-border bg-surface px-1.5 py-0.5 font-mono text-[11px] font-semibold text-fg"
                >
                  <FitMark
                    state={state}
                    subject={resolveQuant(q.base) ?? q.base.filename}
                    onClick={() => fit.openForOne(fitItemForModel(q.base, locations), worker.id, state)}
                  />
                  {resolveQuant(q.base) ?? "?"}
                </span>
              );
            })}
            {uniqueDrafts.length > 0 && (
              <span className="rounded border border-dashed border-border px-1.5 py-0.5 font-mono text-[11px] text-muted">
                MTP
              </span>
            )}
          </span>
        )}
        <span className="flex-1" />
        <WillItFitButton
          onClick={() =>
            fit.openForAll(
              repoName,
              group.quants.map((q) => fitItemForModel(q.base, locations)),
              worker.id
            )
          }
        />
        <span className="font-mono text-[10.5px] text-muted/70">
          {totalFiles} file{totalFiles === 1 ? "" : "s"} · {formatBytes(totalBytes)}
        </span>
        <button
          type="button"
          onClick={onToggle}
          aria-expanded={isOpen}
          aria-label={`${isOpen ? "Collapse" : "Expand"} ${repoName}`}
          className="flex h-5 w-5 items-center justify-center rounded text-muted hover:text-accent"
        >
          <IconChevronDown width={14} height={14} className={`transition-transform ${isOpen ? "rotate-180" : ""}`} />
        </button>
      </div>
      {paramLookupErr[repModel.id] && (
        <div className="px-4 pb-1.5 text-xs text-danger">{paramLookupErr[repModel.id]}</div>
      )}
      {isOpen && (
        <>
          {tiers.map((tier) => (
            <TierRow
              key={tier.label}
              label={tier.label}
              subtitle={`${tier.quants.length} quant${tier.quants.length === 1 ? "" : "s"}`}
              quants={tier.quants.map((q) => q.base)}
              worker={worker}
              fit={fit}
              catalog={catalog}
            />
          ))}
          {uniqueDrafts.length > 0 && (
            <TierRow
              label="MTP"
              subtitle={`${uniqueDrafts.length} file${uniqueDrafts.length === 1 ? "" : "s"}`}
              quants={uniqueDrafts}
              worker={worker}
              fit={fit}
              catalog={catalog}
            />
          )}
        </>
      )}
    </div>
  );
}

// One tier's worth of badges: a bit-width band (see modelGrouping.ts's
// groupQuantsByTier) or the "MTP" band for draft/companion files, which
// don't get bit-width-sorted alongside real quants.
function TierRow({
  label,
  subtitle,
  quants,
  worker,
  fit,
  catalog,
}: {
  label: string;
  subtitle: string;
  quants: Model[];
  worker: Worker;
  fit: FitPrompt;
  catalog: ModelCatalog;
}) {
  return (
    <div className="flex items-start gap-3.5 border-t border-border/60 px-4 py-2 first:border-t-0">
      <div className="w-14 shrink-0 pt-0.5 text-[11px] font-semibold text-muted">
        {label}
        <span className="block text-[9.5px] font-medium text-muted/60">{subtitle}</span>
      </div>
      <div className="flex flex-1 flex-wrap content-start gap-y-2">
        {quants.map((m, i) => (
          <QuantBadge
            key={`${m.id}:${worker.id}`}
            m={m}
            worker={worker}
            isFirstInTier={i === 0}
            fit={fit}
            catalog={catalog}
          />
        ))}
      </div>
    </div>
  );
}

// Compact quant badge: state icon + quant code + size, nothing else --
// matches Hugging Face's own quant-table style rather than a filename-first
// row. The whole badge is the link to that exact file's HF page when one
// exists; a manually-registered local file (no hf_repo, nothing to link to)
// renders as a plain dashed-border span instead. Delete lives in a small
// hover-revealed corner button, since a badge has no room for a persistent
// one.
function QuantBadge({
  m,
  worker,
  isFirstInTier,
  fit,
  catalog,
}: {
  m: Model;
  worker: Worker;
  isFirstInTier: boolean;
  fit: FitPrompt;
  catalog: ModelCatalog;
}) {
  const { locations, deletingKey, handleDeleteModelFile } = catalog;
  const key = `${m.id}:${worker.id}`;
  const workerModelFile = findWorkerModelFile(m, worker);
  const modelState = workerModelFile?.state;
  const hfMatch = workerModelFile?.hf_match;
  const quant = resolveQuant(m) ?? "?";
  // The worker's live hash-verified match takes priority over the model's
  // own stored hf_repo/hf_file (which can point at a since-renamed/moved
  // file the hash lookup would catch). A superseded match is always also
  // `deleted`, but keeps a real link -- the repo/filename didn't go away,
  // they just now show different (newer) content than what's on disk here.
  const hasLiveLink = hfMatch && (!hfMatch.deleted || hfMatch.superseded);
  const hfLinkRepo = hasLiveLink ? hfMatch.repo_id : !hfMatch ? m.hf_repo : undefined;
  const hfLinkFile = hasLiveLink ? hfMatch.filename : !hfMatch ? m.hf_file : undefined;
  // A confirmed-gone (or superseded) HF source overrides whatever the
  // worker's own local state says -- "the exact file HF served this hash
  // from is gone / replaced" is more important to surface than "still
  // verified locally". Superseded checked first since it's always also
  // `deleted` -- checking `deleted` first would shadow it.
  const {
    Icon: StateIcon,
    className: stateClassName,
    label: stateLabel,
  } = hfMatch?.superseded
    ? { Icon: IconRefreshCw, className: "text-accent", label: "a newer version is available on Hugging Face" }
    : hfMatch?.deleted
      ? { Icon: IconAlertTriangle, className: "text-warning", label: "no longer available on Hugging Face" }
      : badgeState(modelState);
  const title = `${m.filename} · ${formatBytes(m.size_bytes)} · ${stateLabel} · added ${formatShortRelativeTime(m.created_at)}`;

  const content = (
    <>
      <StateIcon width={11} height={11} className={`shrink-0 ${stateClassName}`} />
      <span className="font-mono text-xs font-semibold">{quant}</span>
      <span className="font-mono text-[11px] tabular-nums text-muted">{formatBytes(m.size_bytes)}</span>
    </>
  );
  const badgeClassName =
    hfLinkRepo && hfLinkFile
      ? "inline-flex items-center gap-1.5 rounded-md border border-border bg-surface px-2 py-1 text-xs text-fg no-underline transition-colors hover:border-accent/30 hover:bg-surface-raised hover:text-accent"
      : "inline-flex items-center gap-1.5 rounded-md border border-dashed border-border bg-surface px-2 py-1 text-xs text-fg";

  return (
    <div
      className={`group/badge relative inline-flex items-center gap-1 ${isFirstInTier ? "" : "border-l border-border pl-2.5"}`}
    >
      {!isDraftModel(m) && (
        <FitMark
          state={fit.stateOf(worker.id, fitTargetKey(m))}
          subject={quant}
          onClick={() =>
            fit.openForOne(fitItemForModel(m, locations), worker.id, fit.stateOf(worker.id, fitTargetKey(m)))
          }
        />
      )}
      {hfLinkRepo && hfLinkFile ? (
        <a
          href={hfFileUrl(hfLinkRepo, hfLinkFile)}
          target="_blank"
          rel="noreferrer"
          className={badgeClassName}
          title={title}
        >
          {content}
        </a>
      ) : (
        <span className={badgeClassName} title={`${title} · no Hugging Face page to link to`}>
          {content}
        </span>
      )}
      <button
        type="button"
        disabled={deletingKey === key}
        onClick={() => handleDeleteModelFile(m, worker)}
        className="absolute -right-1.5 -top-1.5 flex h-4 w-4 items-center justify-center rounded-full border border-bg bg-danger-bg text-danger opacity-0 transition-opacity group-hover/badge:opacity-100 disabled:opacity-50"
        aria-label={`Delete ${m.filename} from ${worker.displayName}`}
        title={`Delete this file from ${worker.displayName} -- you can re-download or re-import it later`}
      >
        <IconX width={9} height={9} />
      </button>
    </div>
  );
}
