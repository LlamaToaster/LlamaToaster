// JSON columns, read without throwing.

// Tolerates a corrupt/unexpected JSON blob by falling back to the given
// default rather than throwing -- a worker-supplied state push is validated
// before it's ever written (see app/server/src/validate-worker-state.ts), but a
// read-side parse failure (a hand-edited DB row, a future format change)
// should degrade to "nothing reported yet," not take the whole route down.
export function safeParseJson<T>(json: string | null, fallback: T): T {
  if (!json) return fallback;
  try {
    return JSON.parse(json) as T;
  } catch {
    return fallback;
  }
}

export function safeParseNumberArray(json: string): number[] | undefined {
  try {
    const parsed = JSON.parse(json);
    return Array.isArray(parsed) && parsed.every((v) => typeof v === "number") ? parsed : undefined;
  } catch {
    return undefined;
  }
}
