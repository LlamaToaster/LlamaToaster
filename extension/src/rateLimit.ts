// Hugging Face answers HTTP 429 when its rate limit is hit. The reply says
// how long to wait in Retry-After (seconds or a date) or in the RateLimit
// header ("api";r=0;t=298: t = seconds until the window resets). Shown to the
// user as a plain sentence instead of "HTTP 429".

const PREFIX = "Hugging Face rate limit hit";

interface HeaderSource {
  get(name: string): string | null;
}

/** Seconds to wait before the next try, from the reply's headers; null when it doesn't say. */
export function rateLimitWaitSeconds(headers: HeaderSource, now = Date.now()): number | null {
  const retry = headers.get("retry-after")?.trim();
  if (retry) {
    if (/^\d+$/.test(retry)) return Number(retry);
    const at = Date.parse(retry);
    if (Number.isFinite(at)) return Math.max(0, Math.ceil((at - now) / 1000));
  }
  const t = /(?:^|;)\s*t=(\d+)/.exec(headers.get("ratelimit") ?? "");
  return t ? Number(t[1]) : null;
}

/** How long to wait, rounded up: whole minutes from a minute on, steps of 10 s below it. */
export function waitSpan(waitSeconds: number): string {
  const tens = Math.max(10, Math.ceil(waitSeconds / 10) * 10);
  return tens < 60 ? `${tens} sec` : `${Math.ceil(waitSeconds / 60)} min`;
}

/** "Hugging Face rate limit hit. Try again in about 5 min." or "... Try again later." */
export function rateLimitMessage(waitSeconds: number | null): string {
  if (waitSeconds == null) return `${PREFIX}. Try again later.`;
  return `${PREFIX}. Try again in about ${waitSpan(waitSeconds)}.`;
}

/** The message for a 429 reply. */
export function rateLimitError(headers: HeaderSource, now = Date.now()): string {
  return rateLimitMessage(rateLimitWaitSeconds(headers, now));
}

export function isRateLimitMessage(message: string | null | undefined): boolean {
  return !!message?.startsWith(PREFIX);
}
