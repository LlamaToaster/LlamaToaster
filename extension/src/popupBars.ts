// The popup's DOM helpers and its memory bars.

import { mergeApps } from "./appNames";
import type { HelperApp } from "./helper";

export const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
export const gb = (mib: number, digits = 1) => `${(mib / 1024).toFixed(digits)} GiB`;
/** "8 GB", "7.5 GB": whole sizes without a trailing ".0". */
export const size = (mib: number) => `${+(mib / 1024).toFixed(1)} GiB`;
/** Apps shown on a bar: RAM from 1 GB, VRAM from 512 MB (smaller ones stay in the grey "in use"). */
export const APP_MIN_MIB = { ram: 1024, vram: 512 } as const;
/** Barely-there tints so neighbouring apps tell apart; cycled in order of size. */
const APP_TINTS = 4;
/** Light grey = free (the bar itself), yellow from the left = LlamaToaster's
 * llama.cpp, dark grey at the right = everything else in use. The biggest
 * apps (from the worker's helper) are their own faintly tinted segments at
 * the right end, named on hover. */
export function setBar(id: string, llama: number, other: number, total: number, apps: HelperApp[] = []) {
  const pct = (v: number) => (total > 0 ? Math.max(0, Math.min(100, (v / total) * 100)) : 0);
  const l = pct(llama);
  const o = Math.min(pct(other), 100 - l);
  const [li, oi] = $(id).children as unknown as HTMLElement[];
  li.style.width = `${l}%`;
  oi.style.width = `${o}%`;
  // Apps can't add up to more than "in use" (the readings are a moment apart).
  const sum = apps.reduce((a, x) => a + x.mib, 0);
  const scale = sum > other && sum > 0 ? other / sum : 1;
  oi.replaceChildren(
    ...apps.map((a, i) => {
      const seg = document.createElement("b");
      seg.className = `app t${i % APP_TINTS}`;
      seg.style.flexBasis = `${other > 0 ? ((a.mib * scale) / other) * 100 : 0}%`;
      seg.title = `${a.name} · ${gb(a.mib)}`;
      return seg;
    })
  );
  oi.title = `in use ${gb(other)}${apps.length ? ` · of which ${apps.map((a) => `${a.name} ${gb(a.mib)}`).join(", ")}` : ""}`;
  $(id).title =
    `${llama > 0 ? `LlamaToaster ${gb(llama)} · ` : ""}in use ${gb(other)} · free ${gb(Math.max(0, total - llama - other))}`;
}

/** The helper's app list for a bar: above the bar's threshold, LlamaToaster's own llama.cpp left out (it has the yellow segment). */
export function barApps(list: HelperApp[] | null | undefined, min: number, alsoGpu?: HelperApp[] | null): HelperApp[] {
  // Named as the user knows them, an app's processes as one; a second list (GPU memory on a shared pool) is merged in.
  return mergeApps(list, alsoGpu).filter((a) => a.mib >= min && !/^llama-/i.test(a.name));
}
/** Fills a value cell: plain strings are dimmed hardware names, [text] is a bold memory amount. */
export function parts(id: string, ...bits: (string | [string])[]) {
  $(id).replaceChildren(
    ...bits.map((b) => {
      const el = document.createElement(Array.isArray(b) ? "b" : "span");
      el.className = Array.isArray(b) ? "amt" : "hw";
      el.textContent = Array.isArray(b) ? b[0] : b;
      return el;
    })
  );
}
