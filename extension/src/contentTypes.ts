// The content script's model of a Hugging Face model page.

import type { FitAnswer } from "./fit";
import type { ModelFacts } from "./hfHeader";

export interface Chip {
  label: string;
  /** The size Hugging Face prints on the chip (GB, 1e9), to tell same-named files apart. */
  gb: number | null;
  button: HTMLElement;
  mark: HTMLSpanElement;
  file: string | null;
  /** The files that make up the model (fileMap.ts modelParts). */
  parts?: string[];
  /** The repo's files that may be a separate n-gram table (fileMap.ts tableCandidates). */
  tables?: { path: string; bytes: number }[];
  /** "skipped": an MTP head, a DFlash/DSpark/EAGLE3 draft or an n-gram table, not a model: no mark, no check of its own. */
  state: "idle" | "pending" | "done" | "error" | "skipped";
  facts: ModelFacts | null;
  answer: FitAnswer | null;
  error: string | null;
  /** The header is far longer than usual: a click on the chip reads it. */
  longHeader?: boolean;
  progress: string | null;
}

export interface PageState {
  repo: string;
  sha: string | null;
  /** The repo's file list, asked for once per page. */
  listing: Promise<Listing> | null;
  chips: Chip[];
  running: boolean;
  /** Marks are shown only once every chip has an answer. */
  ready: boolean;
  /** A check was started here (toaster clicked, or auto mode): chips that
   * appear later ("show more") are checked too. */
  armed: boolean;
  /** The restore from cached headers was tried for this page. */
  restoreTried?: boolean;
  bar: ToasterBar | null;
}

export interface ToasterBar {
  root: HTMLDivElement;
  button: HTMLButtonElement;
  text: HTMLSpanElement;
  /** Hugging Face's heading row we draw over. */
  head: HTMLElement | null;
  spinGen: number;
  /** Under the toaster: what the model is, and the context slider. */
  info: ModelInfo;
}

export interface ModelInfo {
  root: HTMLDivElement;
  facts: HTMLDivElement;
  /** Shown while no safety margin is kept free in VRAM or RAM. */
  warn: HTMLDivElement;
  slider: HTMLInputElement;
  value: HTMLSpanElement;
  ticks: HTMLDivElement;
  /** The "More details" checkbox on the info row: the same setting as the popup's. */
  more: HTMLInputElement;
  /** The model's maximum context the slider is capped at (null until a header is read). */
  maxCtx: number | null;
}

export interface Listing {
  sha: string | null;
  files: { path: string; size: number | null }[];
}
