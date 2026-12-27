// The Targets card's choice of what stays fixed: context, offload or both.

const TARGETS_PIN_CHOICES: { value: "ctx" | "ngl" | "both"; label: string }[] = [
  { value: "ctx", label: "Context" },
  { value: "ngl", label: "Offload" },
  { value: "both", label: "Both" },
];

// Targets' pin choice: exactly one of Context / Offload / Both is ever
// selected -- there's no state where nothing is pinned (that combination is
// the Wizard card, not a Targets one). Disabled while ANY pin combination's
// probe is still running/held (targetsFamilyBusy), so a mid-run pin change
// can't leave one probe running invisibly under its old key while a second
// fires under the new one.
export function TargetsPinGroup({
  value,
  disabled,
  onChange,
}: {
  value: "ctx" | "ngl" | "both";
  disabled: boolean;
  onChange: (value: "ctx" | "ngl" | "both") => void;
}) {
  return (
    <div
      className={`inline-flex overflow-hidden rounded-lg border border-border-strong ${disabled ? "opacity-40" : ""}`}
      role="radiogroup"
      aria-label="Targets pin"
    >
      {TARGETS_PIN_CHOICES.map((choice) => (
        <button
          key={choice.value}
          type="button"
          role="radio"
          aria-checked={value === choice.value}
          disabled={disabled}
          title={disabled ? "A Targets run under a different pin combination is still in progress" : undefined}
          onClick={() => onChange(choice.value)}
          className={
            value === choice.value
              ? `bg-accent px-2 py-0.5 text-[10px] font-semibold text-accent-fg ${disabled ? "cursor-not-allowed" : ""}`
              : `bg-surface px-2 py-0.5 text-[10px] text-muted ${disabled ? "cursor-not-allowed" : "hover:text-fg"}`
          }
        >
          {choice.label}
        </button>
      ))}
    </div>
  );
}
