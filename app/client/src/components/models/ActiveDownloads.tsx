// Downloads in flight, with progress, speed, Pause and Cancel.

import type { Worker } from "../../types";
import { formatBytes } from "../../utils";
import { IconDownload, IconPause, IconX } from "../icons";
import type { Downloads } from "./useDownloads";

export function ActiveDownloads({ downloads, workers }: { downloads: Downloads; workers: Worker[] }) {
  const { downloading, progress, speeds, queuedKeys, handlePauseDownload, handleResumeDownload, handleCancelDownload } =
    downloads;
  return (
    <section className="mt-8">
      <h2 className="text-sm font-semibold text-muted">Active downloads</h2>
      <div className="mt-3 flex flex-col overflow-hidden">
        {Object.entries(downloading).map(([key, state], i) => {
          const prog = progress[key];
          const speed = speeds[key];
          const isQueued = !!queuedKeys[key];
          const pct = prog?.total != null ? Math.min(100, Math.round((prog.bytes / prog.total) * 100)) : null;
          const totalBytes = prog?.total ?? state.file.size_bytes ?? null;
          const statLabel = state.paused
            ? "Paused"
            : isQueued
              ? "Queued"
              : pct !== null
                ? `${pct}% · ${formatBytes(prog?.bytes ?? 0)}${totalBytes != null ? ` / ${formatBytes(totalBytes)}` : ""}`
                : "Starting…";
          return (
            <div
              key={key}
              className={`grid grid-cols-[minmax(200px,1fr)_auto_auto_auto] items-center gap-x-4 px-4 py-2 ${i > 0 ? "border-t border-border" : ""}`}
            >
              <div className="min-w-0">
                <div className="flex items-center gap-2">
                  <IconDownload width={13} height={13} className="shrink-0 text-accent" />
                  <span className="truncate text-[13px] text-fg">{state.file.path}</span>
                  <span className="shrink-0 truncate text-[11px] text-muted">
                    {state.repoId} → {workers.find((w) => w.id === state.workerId)?.displayName ?? state.workerId}
                  </span>
                </div>
                <div className="mt-1 h-1 w-full overflow-hidden rounded-full bg-surface-raised">
                  {state.paused || isQueued ? (
                    <div className="h-full w-full rounded-full bg-surface-raised" />
                  ) : pct !== null ? (
                    <div className="h-full rounded-full bg-accent transition-[width]" style={{ width: `${pct}%` }} />
                  ) : (
                    <div className="progress-indeterminate h-full w-full rounded-full" />
                  )}
                </div>
              </div>
              <div className="whitespace-nowrap font-mono text-xs tabular-nums text-muted">{statLabel}</div>
              <div className="whitespace-nowrap font-mono text-xs tabular-nums text-muted/70">
                {!state.paused && speed !== undefined ? `${formatBytes(speed)}/s` : ""}
              </div>
              <div className="flex items-center justify-end gap-1">
                {state.paused ? (
                  <button
                    type="button"
                    onClick={() => void handleResumeDownload(key)}
                    className="whitespace-nowrap rounded border border-border-strong px-1.5 py-1 text-[11px] text-fg hover:border-accent/40 hover:text-accent"
                  >
                    Resume
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={() => void handlePauseDownload(key)}
                    className="flex h-6 w-6 items-center justify-center rounded text-muted hover:bg-surface hover:text-accent"
                    title="Pause"
                    aria-label={`Pause downloading ${state.file.path}`}
                  >
                    <IconPause width={13} height={13} />
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => {
                    if (window.confirm(`Cancel downloading ${state.file.path}? The partial file will be deleted.`)) {
                      void handleCancelDownload(key);
                    }
                  }}
                  className="flex h-6 w-6 items-center justify-center rounded text-muted hover:bg-danger-bg hover:text-danger"
                  title="Cancel"
                  aria-label={`Cancel downloading ${state.file.path}`}
                >
                  <IconX width={13} height={13} />
                </button>
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}
