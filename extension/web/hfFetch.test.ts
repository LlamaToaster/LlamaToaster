import { afterEach, describe, expect, it, vi } from "vitest";
import { hfFetch } from "./hfFetch";

/** A Hub that never answers: the request ends only when its signal aborts. */
function stalledFetch() {
  return vi.fn(
    (_url: string, init?: RequestInit) =>
      new Promise<Response>((_resolve, reject) => {
        init?.signal?.addEventListener("abort", () => reject(init.signal?.reason));
      })
  );
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("hfFetch", () => {
  it("gives up on a stalled request and says so in words", async () => {
    vi.stubGlobal("fetch", stalledFetch());
    await expect(hfFetch("https://huggingface.co/api/models", {}, 20)).rejects.toThrow(
      "Hugging Face did not answer within 0.02 s. Try again."
    );
  });

  it("keeps a caller's own signal instead of adding a limit", async () => {
    const fetchMock = vi.fn(async () => new Response("[]"));
    vi.stubGlobal("fetch", fetchMock);
    const ctl = new AbortController();
    await hfFetch("https://huggingface.co/api/models", { signal: ctl.signal });
    expect(fetchMock).toHaveBeenCalledWith("https://huggingface.co/api/models", { signal: ctl.signal });
  });

  it("passes other failures through unchanged", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => Promise.reject(new TypeError("Failed to fetch")))
    );
    await expect(hfFetch("https://huggingface.co/api/models")).rejects.toThrow(new TypeError("Failed to fetch"));
  });
});
