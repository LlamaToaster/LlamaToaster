import type { HelperApp } from "./helper";

// The worker reports process names as the OS gives them ("com.apple.WebKit.WebContent",
// "plugin-container", "Brave Browser Helper (Aperitif Renderer)"). On a bar they should read as the
// app the user knows, and an app's processes should add up as one.

/** Processes whose name says nothing about the app they belong to. */
const KNOWN: [RegExp, string][] = [
  [/^com\.apple\.WebKit\.(WebContent|Networking|GPU)$/i, "Safari / WebKit"],
  [/^plugin-container$/i, "Firefox"],
  [/^firefox$/i, "Firefox"],
];

/** The name an app goes by on a bar. */
export function appLabel(raw: string): string {
  const name = raw.trim();
  for (const [re, label] of KNOWN) if (re.test(name)) return label;
  // Chromium/Electron helpers: "Brave Browser Helper (Renderer)", "Claude Helper" -> the app itself.
  const helper = name.replace(/\s+Helper(\s*\(.*\))?$/i, "").replace(/\.app$/i, "");
  return helper.replace(/^com\.apple\./i, "") || name;
}

/**
 * Apps from several sources (RAM and GPU memory on a machine where they are one pool) as one list, biggest
 * first. An app's processes within a source add up; between sources the larger figure wins, because the
 * GPU's allocations may already be part of what the process holds in RAM and adding them would count twice.
 */
export function mergeApps(...lists: (HelperApp[] | null | undefined)[]): HelperApp[] {
  const best = new Map<string, number>();
  for (const list of lists) {
    const own = new Map<string, number>();
    for (const a of list ?? []) {
      const name = appLabel(a.name);
      own.set(name, (own.get(name) ?? 0) + a.mib);
    }
    for (const [name, mib] of own) best.set(name, Math.max(best.get(name) ?? 0, mib));
  }
  return [...best].map(([name, mib]) => ({ name, mib })).sort((a, b) => b.mib - a.mib);
}
