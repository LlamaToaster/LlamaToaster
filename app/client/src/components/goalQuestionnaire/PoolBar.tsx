// Needed against free memory of one pool.

import type { PoolFit } from "../../vramEstimate";
import { formatMib } from "./format";

export function PoolBar({ label, fit }: { label: string; fit: PoolFit }) {
  const pct = fit.freeMib != null && fit.freeMib > 0 ? Math.min(100, (fit.neededMib / fit.freeMib) * 100) : null;
  const tone = fit.fits == null ? "text-muted" : fit.fits ? "text-success" : "text-danger";
  return (
    <div>
      <div className="flex items-baseline justify-between text-[11.5px]">
        <span className="text-muted">{label}</span>
        <span className={`font-mono font-semibold ${tone}`}>
          {formatMib(fit.neededMib)} needed
          {fit.freeMib != null ? ` / ${formatMib(fit.freeMib)} free` : " · no live reading yet"}
        </span>
      </div>
      <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-surface">
        <div
          className={`h-full ${fit.fits === false ? "bg-danger" : "bg-accent"}`}
          style={{ width: `${pct ?? 0}%` }}
        />
      </div>
    </div>
  );
}
