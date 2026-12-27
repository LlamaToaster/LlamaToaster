import type { ChartConfiguration } from "chart.js";
import type { ResultRow } from "../../types";

/** The bar chart under a test's table, or null without results. */
export function resultsChartConfig(resultByIdx: Map<number, ResultRow[]>): ChartConfiguration<"bar"> | null {
  const chartIdxs = [...resultByIdx.keys()].sort((a, b) => a - b);
  // Grouped bar chart: one category per sweep combination (idx), with PP
  // and TG bars paired side by side instead of interleaved same-colored
  // bars. barPercentage/categoryPercentage are fixed fractions of whatever
  // width Chart.js allocates per category, not measured pixel widths, so
  // they're correct on the very first paint and always fit the container
  // regardless of sweep size -- categoryPercentage narrows as the test
  // count grows so labels/bars don't get crushed, and stays capped for
  // small sweeps so a couple of bars don't stretch across the whole chart.
  const categoryPercentage = chartIdxs.length <= 3 ? 0.35 : chartIdxs.length <= 8 ? 0.55 : 0.85;
  return chartIdxs.length
    ? {
        type: "bar",
        data: {
          labels: chartIdxs.map((idx) => {
            const r = resultByIdx.get(idx)![0];
            return `#${idx + 1} p${r.n_prompt} n${r.n_gen} t${r.n_threads} ngl${r.n_gpu_layers}`;
          }),
          datasets: [
            {
              label: "PP tok/s",
              data: chartIdxs.map(
                (idx) => resultByIdx.get(idx)!.find((r) => r.test_type === "pp")?.avg_tps ?? null
              ),
              backgroundColor: "#6ea8fe",
              barPercentage: 0.9,
              categoryPercentage,
            },
            {
              label: "TG tok/s",
              data: chartIdxs.map(
                (idx) => resultByIdx.get(idx)!.find((r) => r.test_type === "tg")?.avg_tps ?? null
              ),
              backgroundColor: "#86ef9e",
              barPercentage: 0.9,
              categoryPercentage,
            },
          ],
        },
        options: {
          maintainAspectRatio: false,
          responsive: true,
          scales: { y: { beginAtZero: true } },
          plugins: { legend: { display: true } },
        },
      }
    : null;
}
