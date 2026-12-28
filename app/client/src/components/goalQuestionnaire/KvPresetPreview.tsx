// The KV cache presets by name, and the pairs in one.

import { KV_PRESET_PAIRS, type KvPreset } from "../../goals";

export const KV_PRESET_LABEL: Record<KvPreset, string> = {
  compact: "Compact",
  basic: "Basic",
  extended: "Extended",
  comprehensive: "Comprehensive",
};

const KV_PRESET_BLURB: Record<KvPreset, string> = {
  compact: "Fast sanity check — baseline, mild, and the popular long-context setup.",
  basic: "Compact + BF16, to check it behaves like F16.",
  extended: "Basic + isolates K vs V impact and an aggressive-quantization data point. Default.",
  comprehensive:
    "Extended + every remaining corner: asymmetric quantization, a mid bit-width rung, and an alternative 4-bit codec.",
};

export function KvPresetPreview({ preset }: { preset: KvPreset }) {
  const pairs = KV_PRESET_PAIRS[preset];
  return (
    <div className="mt-2">
      <div className="flex flex-wrap items-center gap-1.5">
        {pairs.map(([k, v]) => (
          <span
            key={`${k}/${v}`}
            className="rounded-full border border-accent bg-accent/10 px-2.5 py-0.5 font-mono text-[11px] text-accent"
          >
            {k} / {v}
          </span>
        ))}
      </div>
      <p className="mt-1.5 text-[11px] leading-relaxed text-muted">{KV_PRESET_BLURB[preset]}</p>
    </div>
  );
}
