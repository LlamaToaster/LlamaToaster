// How many tests the sweep expands into, and how long they should take.

import { useEffect, useMemo, useState } from "react";
import { ETA_UNAVAILABLE, priceMatrix } from "../../../../shared/pricing";
import { countSweepItems, expandSweep } from "../../../../shared/sweep";
import { api } from "../../api/client";
import type { ModelRatesResponse } from "../../types";
import type { Sweep } from "./sweepForm";

export type SweepPrice = ReturnType<typeof useSweepPrice>;

export function useSweepPrice(modelId: string, workerId: string, sweep: Sweep) {
  // The LIVE count is the actual expansion -- this page builds one flat
  // cross-product by hand (K x V included: there's no curated-preset concept
  // here, that's the Benchmark page's job), so nothing needs pruning before
  // expandSweep sees it. A quantized pair crossed with flash_attn:"off" is
  // still silently skipped per-item by expandSweep itself (shared/sweep.ts's
  // isValidCombo), which is why the count below can be lower than the raw
  // axis product without anything here having to reconcile it.
  const expandedItems = useMemo(() => {
    try {
      return countSweepItems(sweep);
    } catch {
      return 0;
    }
  }, [sweep]);

  // §0.6 -- the ETA prices from a {server, spec:"off"} rate first, then a
  // labeled llama-bench rate, then not at all. No number renders without its
  // source, so the label travels with the rate.
  const [rates, setRates] = useState<ModelRatesResponse | null>(null);
  useEffect(() => {
    let cancelled = false;
    setRates(null);
    if (!modelId || !workerId) return;
    api
      .getModelRates(modelId, workerId)
      .then((r) => {
        if (!cancelled) setRates(r);
      })
      .catch(() => {
        /* pricing is advisory; a failed lookup renders "ETA unavailable" */
      });
    return () => {
      cancelled = true;
    };
  }, [modelId, workerId]);

  const priced = useMemo(() => {
    if (!rates) return { seconds: null, display: `${ETA_UNAVAILABLE} — no measured rates for this pairing yet` };
    const items = expandSweep(sweep);
    return priceMatrix(
      items.map((item) => ({
        nPrompt: item.n_prompt,
        nGen: item.n_gen,
        repeats: sweep.repeats,
        ppRate: rates.pp,
        tgRate: rates.tg,
      }))
    );
  }, [rates, sweep]);

  return { expandedItems, priced };
}
