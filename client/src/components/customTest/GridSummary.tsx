// The grid as it will actually run. The LIVE COUNT is the real expansion, so
// the number here and the number of tests that execute never disagree.

import type { GoalsConfig } from "../../goals";
import type { SweepPrice } from "./useSweepPrice";

export function GridSummary({ goals, price: { expandedItems, priced } }: { goals: GoalsConfig; price: SweepPrice }) {
  return (
    <div className="border-t border-border pt-5">
      <div className="flex flex-wrap items-baseline justify-between gap-3">
        <span className="text-sm font-medium text-fg">Grid as it will run</span>
        <span className="font-mono text-xs text-muted">
          {expandedItems} test{expandedItems === 1 ? "" : "s"} · {priced.display}
        </span>
      </div>
      <p className="mt-2 text-xs leading-relaxed text-muted">
        <b className="text-fg">Held fields keep their reasons.</b> Threads are held at the machine default:
        Test A targets fully offloaded configurations where <span className="font-mono">-t</span> barely
        bites. On CPU-bound rows it is the dominant variable and stays an Expert-mode axis, with the running
        build’s own ISA dispatch recorded alongside those rows.
        {goals.target_ctx != null && (
          <>
            {" "}
            Depth percentages are anchored to your target:{" "}
            <span className="font-mono">depth % of your {goals.target_ctx.toLocaleString()} target</span>.
          </>
        )}
      </p>
      <p className="mt-2 text-xs leading-relaxed text-muted">
        Once this finishes, cards are ranked for{" "}
        <b className="text-fg">
          {goals.goal === "max_context"
            ? `Max context · ≥ ${Math.round((goals.speed_floor_frac ?? 0.5) * 100)} % TG`
            : goals.goal === "max_speed"
              ? "Max tok/s"
              : "Balanced"}
          {goals.target_ctx != null ? ` · ${goals.target_ctx.toLocaleString()}` : ""} ·{" "}
          {goals.workload}
        </b>
        . Changing the goal later re-scores instantly over stored results — never re-measurement.
      </p>
    </div>
  );
}
