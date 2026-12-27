// One running download as the Models page remembers it, kept across a page refresh.

import type { HfFileEntry } from "../../types";

export interface DownloadState {
  repoId: string;
  workerId: string;
  startedAt: number;
  file: HfFileEntry;
  // Identifies this download's worker_jobs row -- lets the poll effect match
  // this exact job in worker.activeDownloads (rather than string-matching
  // detail against repoId/file.path, which used to be the only way to tell
  // downloads apart when a worker could only ever run one job at a time) and
  // lets the Pause button target the right job.
  jobId: string;
  // Set once the user pauses this download -- worker.activeDownloads
  // legitimately stops including it forever at that point (same as a real
  // completion/failure), so this flag is what tells the poll effect to stop
  // waiting for it to reappear and show a Resume affordance instead of
  // finalizing the row away.
  paused?: boolean;
}

// Keyed by file path, mirrors `downloading` in useDownloads.ts -- persisted so an
// in-progress download survives a page refresh instead of vanishing from the
// UI while it keeps running server/worker-side regardless. See the poll
// effect there for how a persisted-but-orphaned entry (no live
// handleDownload call left to notice its completion) gets reconciled.
const DOWNLOADS_STORAGE_KEY = "llamatoaster:active-downloads";

export function loadPersistedDownloads(): Record<string, DownloadState> {
  try {
    const raw = localStorage.getItem(DOWNLOADS_STORAGE_KEY);
    return raw ? (JSON.parse(raw) as Record<string, DownloadState>) : {};
  } catch {
    return {};
  }
}

export function persistDownloads(downloads: Record<string, DownloadState>): void {
  try {
    localStorage.setItem(DOWNLOADS_STORAGE_KEY, JSON.stringify(downloads));
  } catch {
    /* localStorage unavailable -- downloads just won't survive a refresh */
  }
}

// `downloading`/`progress`/`speeds` in useDownloads.ts used to be keyed by bare filename
// alone, which collided whenever two downloads shared a filename -- common
// for GGUF quants, since many uploaders reuse fixed names like
// "model.Q4_K_M.gguf" across different repos -- or when the same repo/file
// was sent to two different workers at once. Either case silently merged two
// unrelated transfers into one dictionary slot. Matches the worker's own
// `${hf_repo}/${hf_file}` progressKey (see app/worker/src/jobs/download.ts's
// executeDownloadModelJob), prefixed with the worker id.
export function downloadKey(workerId: string, repoId: string, path: string): string {
  return `${workerId}::${repoId}/${path}`;
}
