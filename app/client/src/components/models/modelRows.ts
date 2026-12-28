// Which registered file is which on a machine, and the order of the groups.

import { IconAlertTriangle, IconCheck, IconDash, IconRefreshCw } from "../icons";
import type { ModelGroup } from "../../modelGrouping";
import { modelParamsB } from "../../utils";
import { isDraftModel, type Model, type ModelDirFile, type Worker } from "../../types";
import type { SortDir, SortField } from "./sortOptions";

export function openGroupKey(group: ModelGroup, workerId: string): string {
  return `${group.key}::${workerId}`;
}

// Finds the ModelDirFile a worker actually reports for a given registered
// model. Path match first (the common case), then a SHA-256 fallback for
// hash-keyed models (id == the file's content hash, see deriveModelId/
// registerModel in app/server/src/db/repo.ts) -- mirrors app/server/src/routes/
// models.ts's /api/models/locations ownership check, which is how a worker
// ends up counted as an "owner" in the first place once the on-disk file has
// been manually renamed/moved (same content, different path). Without this
// fallback, callers that only matched by path would silently miss a renamed
// file's real entry -- see QuantBadge in WorkerModels.tsx (which would show "no
// state reported") and handleDeleteModelFile (which would send a stale path that
// no longer exists on disk, making the delete job a silent no-op).
export function findWorkerModelFile(m: Model, worker: Worker): ModelDirFile | undefined {
  const filename = m.source === "local" ? m.filename : m.hf_file;
  return (
    worker.modelFiles?.find((f) => f.path === filename) ??
    (/^[0-9a-f]{64}$/.test(m.id) ? worker.modelFiles?.find((f) => f.sha256?.toLowerCase() === m.id) : undefined)
  );
}

// Maps a worker-reported local model state (or its absence) to a small icon
// + tone for a compact quant badge -- same states app/worker/src's local-cache
// state machine defines (shared/types.ts's LocalModelState), just an icon
// glyph instead of a StatusPill/dot, since a badge only has room for one.
export function badgeState(state: string | undefined): { Icon: typeof IconCheck; className: string; label: string } {
  switch (state) {
    case "verified":
      return { Icon: IconCheck, className: "text-success", label: "verified" };
    case "hashing":
      return { Icon: IconRefreshCw, className: "text-accent animate-spin", label: "hashing" };
    case "unknown":
    case "modified":
      return { Icon: IconDash, className: "text-warning", label: state };
    case "corrupted":
    case "missing":
      return { Icon: IconAlertTriangle, className: "text-danger", label: state };
    case "detected":
      return { Icon: IconDash, className: "text-muted", label: "detected" };
    default:
      return { Icon: IconDash, className: "text-muted/50", label: "no state reported" };
  }
}

// Orders groups by a representative quant (the smallest, i.e. quants[0]
// after buildModelGroups' own size-ascending sort) using the same fields the
// old flat table's "Sort by" control offered -- applied to which group comes
// first, not to the quants/drafts within a group (those stay smallest-first).
export function sortModelGroups(groups: ModelGroup[], field: SortField, dir: SortDir): ModelGroup[] {
  const d = dir === "asc" ? 1 : -1;
  return [...groups].sort((a, b) => {
    const ra = a.quants[0].base;
    const rb = b.quants[0].base;
    switch (field) {
      case "author":
        return d * a.author.localeCompare(b.author);
      case "family":
        return d * a.family.localeCompare(b.family);
      case "size":
        return d * (ra.size_bytes - rb.size_bytes);
      case "params":
        return d * ((modelParamsB(ra) ?? -1) - (modelParamsB(rb) ?? -1));
      default:
        return d * (ra.created_at - rb.created_at);
    }
  });
}

// buildModelGroups only nests a draft under a base that's present in the
// same input list -- within one worker's subset that's almost always true,
// but a draft can in principle exist on a worker its paired base doesn't
// (rare, but the file registry doesn't enforce they travel together). Those
// would otherwise vanish from that worker's section entirely; surface them
// as their own standalone rows instead of silently dropping a registered model.
export function orphanDrafts(subset: Model[], groups: ModelGroup[]): Model[] {
  const paired = new Set<string>();
  for (const g of groups) for (const q of g.quants) for (const d of q.drafts) paired.add(d.id);
  return subset.filter((m) => isDraftModel(m) && !paired.has(m.id));
}
