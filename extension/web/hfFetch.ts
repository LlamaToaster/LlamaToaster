// The web page calls the Hub straight from the browser. A request the Hub stalls
// on without failing would leave "Loading…" up for good, so each one gets the
// same 30 s limit the extension's background uses for a repo listing.

export const HF_TIMEOUT_MS = 30_000;

/** fetch with a time limit, unless the caller brings its own signal. */
export async function hfFetch(url: string, init: RequestInit = {}, timeoutMs = HF_TIMEOUT_MS): Promise<Response> {
  try {
    return await fetch(url, { ...init, signal: init.signal ?? AbortSignal.timeout(timeoutMs) });
  } catch (err) {
    if (err instanceof DOMException && err.name === "TimeoutError") {
      throw new Error(`Hugging Face did not answer within ${timeoutMs / 1000} s. Try again.`);
    }
    throw err;
  }
}
