// Where Firefox differs from the Chromium browsers. The same bundles run in both
// (build.mjs writes a manifest for each), so the code asks here at run time.

/** Firefox's sidebar, its counterpart to Chrome's side panel. open, close and toggle need a user gesture. */
export interface SidebarAction {
  open(): Promise<void>;
  close(): Promise<void>;
  toggle(): Promise<void>;
}

/** Null in browsers that have Chrome's side panel instead. */
export function sidebarAction(): SidebarAction | null {
  return (globalThis as { chrome?: { sidebarAction?: SidebarAction } }).chrome?.sidebarAction ?? null;
}

export function isFirefox(userAgent: string = globalThis.navigator?.userAgent ?? ""): boolean {
  return /\bFirefox\/\d/.test(userAgent);
}
