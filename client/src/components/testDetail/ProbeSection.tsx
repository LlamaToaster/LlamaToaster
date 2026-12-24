// The "Context tests" section of a probe's page.

import { Link } from "react-router-dom";
import { useTestView } from "../../api/testView";
import type { Test, TestConfig } from "../../types";
import { ProbeAttempts } from "../ProbeAttempts";
import { ProbeFrontier } from "../ProbeFrontier";
import { MEMBER_CIRCLE_TONE, memberChipLabel, StatusCircle, TestStatusPill } from "../StatusPill";

// Which search a probe run actually ran. Only "frontier" produces a curve
// across context stops; every other mode answers with a single placement, for
// which the rung table alone is the whole story.
function probeMode(run: Test): string | undefined {
  return (run.config as TestConfig)?.probe?.mode;
}

// N2 -- a probe's own ladder(s). First, because a probe produces no
// scored cards, curve or sustained-state content: those sections all
// render empty for it, so its real results belong at the top. A batch
// of several search modes (see StatusPill.tsx's memberChipLabel) gets
// one section per member instead of just this page's own run, each
// showing rows as they happen (refreshKey, not run.status --
// see pollTick in TestDetail.tsx for why) or a "queued" placeholder for a
// scenario still waiting its turn behind another one on the worker.
export function ProbeSection({
  run,
  testId,
  members,
  refreshKey,
}: {
  run: Test;
  testId: string;
  members: Test[];
  refreshKey: number;
}) {
  const { testPath } = useTestView();
  return (
    <section className="mt-6">
      <h2 className="text-sm font-semibold text-muted">Context tests</h2>
      <div className="mt-3 flex flex-col gap-5">
        {members.length > 1
          ? members.map((m) => (
              <div key={m.id}>
                <div className="mb-1.5 flex flex-wrap items-center gap-2">
                  <StatusCircle tone={MEMBER_CIRCLE_TONE[m.status]} />
                  <span className="text-[12.5px] font-semibold text-fg">{memberChipLabel(m)}</span>
                  <TestStatusPill status={m.status} />
                  {m.id !== testId && (
                    <Link to={testPath(m.id)} className="text-xs text-accent hover:underline">
                      Open ↗
                    </Link>
                  )}
                </div>
                {m.status === "scheduled" ? (
                  <p className="rounded-xl border border-border bg-surface p-4 text-sm text-muted">
                    Queued, waiting its turn behind another scenario on this worker…
                  </p>
                ) : (
                  <div className="flex flex-col gap-3">
                    {probeMode(m) === "frontier" && <ProbeFrontier testId={m.id} refreshKey={refreshKey} />}
                    <ProbeAttempts testId={m.id} refreshKey={refreshKey} />
                  </div>
                )}
              </div>
            ))
          : (
              <div className="flex flex-col gap-3">
                {probeMode(run) === "frontier" && <ProbeFrontier testId={testId} refreshKey={refreshKey} />}
                <ProbeAttempts testId={testId} refreshKey={refreshKey} />
              </div>
            )}
      </div>
    </section>
  );
}
