// The plain results table for runs from before per-item tracking existed.

import type { ResultRow } from "../../types";
import { formatFlashAttn } from "../../utils";
import { Th } from "../Th";
import { LEGACY_COLUMN_DESCRIPTIONS } from "./columns";

export function LegacyResultsTable({ results }: { results: ResultRow[] }) {
  return (
    <section className="mt-6">
      <h2 className="text-sm font-semibold text-muted">Results</h2>
      <div className="mt-2 overflow-x-auto">
        <table className="w-full text-left text-xs">
          <thead>
            <tr className="border-b border-border text-muted">
              {[
                "test",
                "n_prompt",
                "n_gen",
                "threads",
                "ngl",
                "batch",
                "ubatch",
                "ctk",
                "ctv",
                "fa",
                "Tok/s",
                "stddev",
                "ram MiB",
                "vram MiB",
              ].map((h) => (
                <Th key={h} label={h} description={LEGACY_COLUMN_DESCRIPTIONS[h]} className="!px-3 !py-2" />
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-border">
            {results.map((r) => (
              <tr key={r.id}>
                <td className="px-3 py-2 text-fg">{r.test_type}</td>
                <td className="px-3 py-2 text-muted">{r.n_prompt}</td>
                <td className="px-3 py-2 text-muted">{r.n_gen}</td>
                <td className="px-3 py-2 text-muted">{r.n_threads}</td>
                <td className="px-3 py-2 text-muted">{r.n_gpu_layers}</td>
                <td className="px-3 py-2 text-muted">{r.batch_size}</td>
                <td className="px-3 py-2 text-muted">{r.ubatch_size}</td>
                <td className="px-3 py-2 text-muted">{r.cache_type_k}</td>
                <td className="px-3 py-2 text-muted">{r.cache_type_v}</td>
                <td className="px-3 py-2 text-muted">{formatFlashAttn(r.flash_attn)}</td>
                <td className="px-3 py-2 text-fg">{r.avg_tps.toFixed(2)}</td>
                <td className="px-3 py-2 text-muted">{r.stddev_tps.toFixed(2)}</td>
                <td className="px-3 py-2 text-muted">{r.ram_peak_mib}</td>
                <td className="px-3 py-2 text-muted">{r.vram_peak_mib === null ? "n/a" : r.vram_peak_mib}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
