// The sweep as JSON, to read or to paste one in.

import { type Dispatch, type SetStateAction, useState } from "react";
import { IconChevronDown } from "../icons";
import { type Sweep, validateSweepShape } from "./sweepForm";

export function RawJsonEditor({
  modelId,
  sweep,
  setSweep,
}: {
  modelId: string;
  sweep: Sweep;
  setSweep: Dispatch<SetStateAction<Sweep>>;
}) {
  const [jsonText, setJsonText] = useState("");
  const [jsonError, setJsonError] = useState("");

  function openAdvanced() {
    setJsonText(JSON.stringify(sweep, null, 2));
    setJsonError("");
  }

  function applyJson() {
    try {
      const parsed = JSON.parse(jsonText);
      const err = validateSweepShape(parsed);
      if (err) {
        setJsonError(err);
        return;
      }
      setSweep(parsed as Sweep);
      setJsonError("");
    } catch {
      setJsonError("Invalid JSON");
    }
  }

  return (
    <details
      className="group border-t border-border"
      onToggle={(e) => {
        if ((e.target as HTMLDetailsElement).open) openAdvanced();
      }}
    >
      <summary
        tabIndex={modelId ? undefined : -1}
        onClick={(e) => {
          if (!modelId) e.preventDefault();
        }}
        className="flex cursor-pointer items-center justify-between px-5 py-3 text-sm font-semibold text-muted"
      >
        Advanced: raw JSON
        <IconChevronDown width={16} height={16} className="transition-transform group-open:rotate-180" />
      </summary>
      <div className="flex flex-col gap-2 border-t border-border px-5 py-4">
        <textarea
          value={jsonText}
          onChange={(e) => setJsonText(e.target.value)}
          rows={14}
          spellCheck={false}
          className="w-full rounded-lg border border-border-strong bg-surface-raised p-3 font-mono text-xs text-fg outline-none focus:border-accent"
        />
        <div className="flex items-center gap-3">
          <button
            type="button"
            onClick={applyJson}
            className="self-start rounded-lg border border-border-strong px-3 py-1.5 text-sm font-semibold text-fg hover:border-accent/40 hover:text-accent"
          >
            Apply JSON to form
          </button>
          {jsonError && <span className="text-sm text-danger">{jsonError}</span>}
        </div>
      </div>
    </details>
  );
}
