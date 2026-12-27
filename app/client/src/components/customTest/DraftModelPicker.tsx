// The companion draft model for a base model without an MTP head of its own.

import { isMtpDraftModel, type Model } from "../../types";
import { inputCls } from "./sweepForm";

export function DraftModelPicker({
  presentModels,
  selectedModel,
  mtpModelId,
  setMtpModelId,
}: {
  presentModels: Model[];
  selectedModel: Model | undefined;
  mtpModelId: string;
  setMtpModelId: (id: string) => void;
}) {
  // Every registered draft is listed (not hidden) so the user can see the
  // full set that exists, but only ones sharing the base model's own
  // hf_repo -- the real HF folder-structure signal a drafter file is
  // published under (e.g. unsloth's MTP/ subfolder lives inside the same
  // repo as its base quants) -- are selectable; the rest render disabled
  // with a reason via `fitReason`. Architecture "family" alone was tried
  // and rejected: Gemma-4-E2B and Gemma-4-E4B are both "Gemma" but ship
  // unrelated drafter files from separate repos (see modelGrouping.ts /
  // ModelPicker.tsx, which already pair this same way).
  function draftFitReason(draft: Model): string | null {
    if (!selectedModel?.hf_repo) {
      return "Selected model has no Hugging Face repo on record, so no draft can be confirmed to match it.";
    }
    if (!draft.hf_repo) {
      return "This draft has no Hugging Face repo on record, so it can't be confirmed to match the selected model.";
    }
    if (draft.hf_repo !== selectedModel.hf_repo) {
      return `From a different Hugging Face repo (${draft.hf_repo}) than the selected model (${selectedModel.hf_repo}) -- won't work as its --model-draft companion.`;
    }
    return null;
  }
  const mtpDraftCandidates = presentModels.filter((m) => isMtpDraftModel(m));

  return (
    <label className="flex flex-col gap-1.5 text-sm">
      <span className="text-muted">MTP model (draft)</span>
      <select
        value={mtpModelId}
        onChange={(e) => setMtpModelId(e.target.value)}
        className={`${inputCls} w-72`}
      >
        <option value="">none</option>
        {mtpDraftCandidates.map((m) => {
          const fitReason = draftFitReason(m);
          return (
            <option key={m.id} value={m.id} disabled={fitReason !== null} title={fitReason ?? undefined}>
              {m.filename} ({m.id.slice(0, 12)})
              {fitReason ? " -- doesn't match selected model" : ""}
            </option>
          );
        })}
      </select>
    </label>
  );
}
