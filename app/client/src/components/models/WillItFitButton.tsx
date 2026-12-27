export function WillItFitButton({ onClick }: { onClick: () => void }) {
  return (
    <button
      type="button"
      onClick={onClick}
      className="inline-flex items-center gap-1 rounded-md border border-border-strong px-2 py-0.5 text-xs text-muted hover:border-accent/40 hover:text-accent"
      title="Check every quant against this machine"
    >
      Will it fit? <span aria-hidden="true">❓</span>
    </button>
  );
}
