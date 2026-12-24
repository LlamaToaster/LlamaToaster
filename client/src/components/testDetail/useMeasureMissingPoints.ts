import { useState } from "react";
import { ETA_UNAVAILABLE, priceMatrix } from "../../../../shared/pricing";
import { CURVE_DEFAULT_N_GEN } from "../../../../shared/types";
import { api } from "../../api/client";
import type { Test } from "../../types";

/** Enqueues the context points a curve is still missing, and says how that went. */
export function useMeasureMissingPoints(run: Test | null) {
  const [measureMsg, setMeasureMsg] = useState("");

  // N1's trigger story: uncovered ladder cells are priced under §0.6, then
  // enqueued as ONE runtime-kind run through the normal trigger route, so
  // every §0.5 guard applies unchanged -- a run per context would 409 against
  // itself past the first via the duplicate-trigger guard. Nothing auto-runs.
  async function measureMissingPoints(contexts: number[]): Promise<void> {
    if (!run?.worker_id) {
      setMeasureMsg("This run has no machine attached, so there is nothing to enqueue against.");
      return;
    }
    const config = run.config as { sweep?: { n_gen?: number[]; repeats?: number } } | undefined;
    if (!config?.sweep) {
      setMeasureMsg("This run stored no grid, so a curve point cannot inherit its placement.");
      return;
    }

    // A curve measures decode at each context, so it cannot inherit a
    // prompt-only grid's n_gen of 0 -- the server rejects that outright. The
    // ETA below is priced from the SAME number that gets sent, so the
    // estimate describes the run that will actually happen.
    const curveNGen = config.sweep.n_gen?.find((n) => n > 0) ?? CURVE_DEFAULT_N_GEN;

    setMeasureMsg("Pricing uncovered ladder cells…");
    let priceLabel = "";
    try {
      const rates = await api.getModelRates(run.model_id, run.worker_id);
      const priced = priceMatrix(
        contexts.map((ctx) => ({
          nPrompt: ctx,
          nGen: curveNGen,
          repeats: config.sweep!.repeats ?? 1,
          ppRate: rates.pp,
          tgRate: rates.tg,
        }))
      );
      priceLabel = ` — ${priced.display}`;
    } catch {
      priceLabel = ` — ${ETA_UNAVAILABLE}`;
    }
    setMeasureMsg(`Enqueueing ${contexts.length} curve point(s)${priceLabel}…`);

    try {
      await api.triggerTest({
        model_id: run.model_id,
        worker_id: run.worker_id,
        kind: "runtime",
        curve_point: { effective_ctx: contexts, n_gen: curveNGen },
        sweep: config.sweep as never,
      });
      setMeasureMsg(
        `Enqueued ${contexts.length} curve point(s) as one run${priceLabel}. Cells already covered were never re-measured.`
      );
    } catch (err) {
      setMeasureMsg(`The points were refused — ${err instanceof Error ? err.message : String(err)}`);
    }
  }

  return { measureMsg, measureMissingPoints };
}
