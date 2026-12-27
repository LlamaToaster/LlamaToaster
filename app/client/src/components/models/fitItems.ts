// What the "Will it fit?" dialog is asked about, for a registered model and
// for a file on Hugging Face.

import { fitTargetKey } from "../../../../../shared/fitLevel.js";
import { type HfQuantChip, resolveQuant } from "../../modelGrouping";
import type { Model } from "../../types";
import type { FitItem } from "../modelFit/FitCheckDialog";
import type { FitMarkState } from "../modelFit/useModelFit";

/** Model id -> the machines that have its file. */
export type Locations = Record<string, string[]>;

/** The answers so far, and the two ways to open the dialog. */
export interface FitPrompt {
  stateOf: (workerId: string | undefined, key: string | null) => FitMarkState;
  openForOne: (item: FitItem, workerId: string | undefined, state: FitMarkState) => void;
  openForAll: (title: string, items: FitItem[], workerId: string | undefined) => void;
}

// "Will it fit?": a file is on a machine when its catalog row says so; the
// dialog only uses this to say what needs no download.
function hfFileIsOn(models: Model[], locations: Locations, repoId: string, file: string, workerId: string): boolean {
  return models.some((m) => m.hf_repo === repoId && m.hf_file === file && locations[m.id]?.includes(workerId));
}

export function fitItemForModel(m: Model, locations: Locations): FitItem {
  return {
    key: fitTargetKey(m)!,
    // The catalog row, not its Hugging Face path: the machine finds the file by
    // hash even when it was renamed, and needs no download for it.
    target: { model_id: m.id },
    label: resolveQuant(m) ?? m.filename,
    shards: 1,
    isLocalOn: (workerId) => !!locations[m.id]?.includes(workerId),
  };
}

export function fitItemForChip(repoId: string, chip: HfQuantChip, models: Model[], locations: Locations): FitItem {
  return {
    key: fitTargetKey({ hf_repo: repoId, hf_file: chip.file })!,
    target: { hf_repo: repoId, hf_file: chip.file, size_bytes: chip.sizeBytes },
    label: chip.label,
    shards: chip.files.length,
    isLocalOn: (workerId) => chip.files.every((f) => hfFileIsOn(models, locations, repoId, f.path, workerId)),
  };
}
