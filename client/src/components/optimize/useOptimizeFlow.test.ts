import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { renderHook, act } from "@testing-library/react";
import { useOptimizeFlow } from "./useOptimizeFlow";
import { api } from "../../api/client";

vi.mock("../../api/client", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../../api/client")>()),
  api: { getFlow: vi.fn(), getTest: vi.fn(), getFitPoints: vi.fn() },
}));

const getFlow = vi.mocked(api.getFlow);

// No run in the flow is active, so the loop waits its slow interval.
const IDLE_POLL_MS = 20_000;

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((r) => (resolve = r));
  return { promise, resolve };
}

async function flush() {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(0);
  });
}

function becomeVisible() {
  act(() => {
    document.dispatchEvent(new Event("visibilitychange"));
  });
}

beforeEach(() => {
  vi.useFakeTimers();
  getFlow.mockReset();
});

afterEach(() => {
  vi.useRealTimers();
});

describe("useOptimizeFlow polling", () => {
  // Audit 2026-11-15 G2: a focus during an in-flight load started a second loop
  // next to the first, and every such focus added another.
  it("keeps one poll loop when the tab comes back during a load", async () => {
    const first = deferred<{ tests: [] }>();
    getFlow.mockReturnValueOnce(first.promise as never).mockResolvedValue({ tests: [] } as never);
    renderHook(() => useOptimizeFlow("w1", "m1", "flow123456"));
    await flush();
    expect(getFlow).toHaveBeenCalledTimes(1);

    becomeVisible();
    becomeVisible();
    await flush();
    expect(getFlow).toHaveBeenCalledTimes(1);

    first.resolve({ tests: [] });
    await flush();
    await act(async () => {
      await vi.advanceTimersByTimeAsync(IDLE_POLL_MS);
    });
    expect(getFlow).toHaveBeenCalledTimes(2);
    await act(async () => {
      await vi.advanceTimersByTimeAsync(IDLE_POLL_MS);
    });
    expect(getFlow).toHaveBeenCalledTimes(3);
  });

  it("refreshes at once on focus between polls, replacing the pending one", async () => {
    getFlow.mockResolvedValue({ tests: [] } as never);
    renderHook(() => useOptimizeFlow("w1", "m1", "flow123456"));
    await flush();
    expect(getFlow).toHaveBeenCalledTimes(1);

    becomeVisible();
    await flush();
    expect(getFlow).toHaveBeenCalledTimes(2);
    await act(async () => {
      await vi.advanceTimersByTimeAsync(IDLE_POLL_MS);
    });
    expect(getFlow).toHaveBeenCalledTimes(3);
  });
});
