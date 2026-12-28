// How many runs are averaged per combination.

import type { Sweep } from "./sweepForm";

export function RepeatsField({
  sweep,
  setField,
}: {
  sweep: Sweep;
  setField: <K extends keyof Sweep>(key: K, value: Sweep[K]) => void;
}) {
  return (
    <div className="border-t border-border pt-5">
      <div className="flex items-baseline justify-between">
        <label className="text-sm font-medium text-fg">Repeats (-r)</label>
        <span className="text-xs text-muted">
          Runs averaged per combination — higher smooths out noise, takes longer.
        </span>
      </div>
      <div className="mt-1.5 flex items-center gap-3">
        <button
          type="button"
          onClick={() => setField("repeats", Math.max(1, sweep.repeats - 1))}
          className="h-8 w-8 rounded-lg border border-border-strong text-fg hover:border-accent/40"
        >
          −
        </button>
        <input
          type="range"
          min={1}
          max={20}
          value={sweep.repeats}
          onChange={(e) => setField("repeats", Number(e.target.value))}
          className="flex-1"
        />
        <span className="w-10 text-center text-sm text-fg">{sweep.repeats}×</span>
        <button
          type="button"
          onClick={() => setField("repeats", sweep.repeats + 1)}
          className="h-8 w-8 rounded-lg border border-border-strong text-fg hover:border-accent/40"
        >
          +
        </button>
      </div>
      {sweep.repeats < 3 && (
        <p className="mt-2 text-[11px] leading-relaxed text-warning" role="alert">
          Fewer than 3 reports a standard deviation of exactly 0 — the stability gate would pass on a number that was
          never measured. A config needs at least 3 repeats to be scored at all; below that, every placement here will
          land in the "stability" rejection tally instead of a profile card.
        </p>
      )}
    </div>
  );
}
