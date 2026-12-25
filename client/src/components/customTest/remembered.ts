// What Custom Test keeps in this browser: the last machine, its last model, and the sweep and goals of each pair.

import { type GoalsConfig, normalizeGoals } from "../../goals";
import { sanitizeSweep, type Sweep } from "./sweepForm";

// Keyed by workerId (a server-assigned UUID) since MULTIUSER_PLAN.md's pull
// queue -- old entries keyed by the previous Tailscale-derived worker name
// simply go unused and expire naturally; not worth an explicit migration for
// a device-local convenience cache.
function sweepStorageKey(modelId: string, workerId: string): string {
  return `llamatoaster:sweep:${modelId}:${workerId}`;
}

export function loadRememberedSweep(modelId: string, workerId: string): Sweep | null {
  try {
    const raw = localStorage.getItem(sweepStorageKey(modelId, workerId));
    return raw ? sanitizeSweep(JSON.parse(raw) as Sweep) : null;
  } catch {
    return null;
  }
}

// M5 -- the goals block is saved beside the grid, under its own key so a
// preset written before this amendment simply has no entry and loads as
// "unset" instead of silently gaining fabricated answers.
function goalsStorageKey(modelId: string, workerId: string): string {
  return `llamatoaster:goals:${modelId}:${workerId}`;
}

export function loadRememberedGoals(modelId: string, workerId: string): GoalsConfig | null {
  try {
    const raw = localStorage.getItem(goalsStorageKey(modelId, workerId));
    return raw ? (normalizeGoals(JSON.parse(raw)) ?? null) : null;
  } catch {
    return null;
  }
}

export function rememberGoals(modelId: string, workerId: string, goals: GoalsConfig): void {
  try {
    localStorage.setItem(goalsStorageKey(modelId, workerId), JSON.stringify(goals));
  } catch {
    /* localStorage unavailable -- not worth failing the run over */
  }
}

export function rememberSweep(modelId: string, workerId: string, sweep: Sweep): void {
  try {
    localStorage.setItem(sweepStorageKey(modelId, workerId), JSON.stringify(sweep));
  } catch {
    /* localStorage unavailable (private browsing, quota) -- not worth failing the run over */
  }
}

// Same "remember across visits" idea as the sweep above, but for the
// worker+model pairing itself -- last worker picked overall, and (since a
// worker's registered models differ) last model picked *for that worker*.
const LAST_WORKER_STORAGE_KEY = "llamatoaster:custom-test:last-worker";

function lastModelStorageKey(workerId: string): string {
  return `llamatoaster:custom-test:last-model:${workerId}`;
}

interface LastModelSelection {
  modelId: string;
  mtpModelId: string;
}

export function loadLastWorker(): string | null {
  try {
    return localStorage.getItem(LAST_WORKER_STORAGE_KEY);
  } catch {
    return null;
  }
}

export function rememberLastWorker(workerId: string): void {
  try {
    localStorage.setItem(LAST_WORKER_STORAGE_KEY, workerId);
  } catch {
    /* localStorage unavailable -- not worth failing over */
  }
}

export function loadLastModel(workerId: string): LastModelSelection | null {
  try {
    const raw = localStorage.getItem(lastModelStorageKey(workerId));
    return raw ? (JSON.parse(raw) as LastModelSelection) : null;
  } catch {
    return null;
  }
}

export function rememberLastModel(workerId: string, selection: LastModelSelection): void {
  try {
    localStorage.setItem(lastModelStorageKey(workerId), JSON.stringify(selection));
  } catch {
    /* localStorage unavailable -- not worth failing over */
  }
}
