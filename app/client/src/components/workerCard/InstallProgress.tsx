// Progress shown on a busy machine card: a build download, or any other job phase.

import { useEffect, useRef, useState } from "react";
import type { ActiveJobReport } from "../../types";
import { IconDownload } from "../icons";
import { formatBytes } from "../../utils";

// Live progress bar for an in-flight build install (or any serial job in its
// downloading/extracting phase) -- same treatment as the Models page's active
// downloads: percent, bytes/total, and an EMA-smoothed speed. Samples arrive
// via the workers poll (~5s apart, carried on worker.activeJobProgress), so
// speed is computed from consecutive samples rather than per-chunk.
export function InstallProgressBar({ progress }: { progress: ActiveJobReport }) {
  const [speed, setSpeed] = useState<number | undefined>(undefined);
  const prevRef = useRef<{ t: number; bytes: number } | null>(null);
  useEffect(() => {
    if (progress.phase !== "downloading" || typeof progress.bytes !== "number") return;
    const now = Date.now();
    const prev = prevRef.current;
    if (prev && now > prev.t && progress.bytes > prev.bytes) {
      const instant = ((progress.bytes - prev.bytes) * 1000) / (now - prev.t);
      // EMA alpha ~0.35 over a ~5s sampling cadence: responsive enough to
      // move within a few polls, smooth enough not to strobe on jitter.
      setSpeed((s) => (s === undefined ? instant : s * 0.65 + instant * 0.35));
    }
    prevRef.current = { t: now, bytes: progress.bytes };
  }, [progress.bytes, progress.phase]);

  const total = typeof progress.total_bytes === "number" && progress.total_bytes > 0 ? progress.total_bytes : null;
  const pct = total !== null ? Math.min(100, Math.round(((progress.bytes ?? 0) / total) * 100)) : null;
  return (
    <div className="mt-3 bg-surface px-3 py-2">
      <div className="flex items-center justify-between gap-2 text-[13px]">
        <div className="flex min-w-0 items-center gap-2">
          <IconDownload width={13} height={13} className="shrink-0 text-accent" />
          <span className="truncate text-fg">{progress.detail || "llama.cpp build"}</span>
        </div>
        <div className="whitespace-nowrap font-mono text-xs tabular-nums text-muted">
          {pct !== null && total !== null
            ? `${pct}% · ${formatBytes(progress.bytes ?? 0)} / ${formatBytes(total)}`
            : formatBytes(progress.bytes ?? 0)}
          {progress.phase !== "downloading" ? ` · ${progress.phase}` : ""}
        </div>
      </div>
      <div className="mt-1.5 h-1 w-full overflow-hidden rounded-full bg-bg">
        {pct !== null ? (
          <div className="h-full rounded-full bg-accent transition-[width]" style={{ width: `${pct}%` }} />
        ) : (
          <div className="progress-indeterminate h-full w-full rounded-full" />
        )}
      </div>
      <div className="mt-1 text-right font-mono text-xs tabular-nums text-muted/70">
        {progress.phase === "downloading" && speed !== undefined ? `${formatBytes(speed)}/s` : ""}
      </div>
    </div>
  );
}

// Animated "something is happening" card for any serial-job phase that
// isn't a byte-progress download/extract (those keep InstallProgressBar's
// percent treatment above): model loading, benchmarking without a run link,
// finalizing, or simply "busy" before the first progress beat arrives.
// Indeterminate bar + spinner so the page never looks frozen while a build
// downloads, installs, or loads.
export function BusyPhaseCard({ phase, detail }: { phase?: string; detail?: string }) {
  const label = detail || (phase ? `${phase}…` : "working…");
  return (
    <div className="mt-3 bg-surface px-3 py-2">
      <div className="flex items-center gap-2 text-[13px]">
        <span
          aria-hidden
          className="h-3 w-3 flex-none animate-spin rounded-full border-2 border-accent border-t-transparent"
        />
        <span className="truncate capitalize text-fg">{label}</span>
      </div>
      <div className="mt-1.5 h-1 w-full overflow-hidden rounded-full bg-bg">
        <div className="progress-indeterminate h-full w-full rounded-full" />
      </div>
    </div>
  );
}
