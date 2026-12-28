import { act, fireEvent, render, screen } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { ResultRow, Test, TestItem } from "../types";

const mocks = vi.hoisted(() => ({ getTest: vi.fn(), pauseTest: vi.fn(), getBatchMembers: vi.fn() }));
// Everything else the page and its panels ask for fails, which each of them
// has to survive: the page itself needs only getTest.
vi.mock("../api/client", () => ({
  api: new Proxy(mocks, {
    get: (target, name: string) =>
      Reflect.get(target, name) ?? (name.endsWith("Url") ? () => `/${name}` : () => Promise.reject(new Error(name))),
  }),
  ApiError: class extends Error {},
}));
vi.mock("chart.js/auto", () => ({
  Chart: class {
    destroy() {}
  },
}));
import { TestViewProvider, mainTestViewApi } from "../api/testView";
import { TestDetail } from "./TestDetail";

const run = (over: Partial<Test> = {}): Test =>
  ({
    id: "t1",
    kind: null,
    worker_name: "box",
    llama_cpp_build: "b1",
    llama_cpp_backend: "vulkan",
    model_id: "m",
    model_filename: "model.gguf",
    config: { model_id: "m", sweep: { repeats: 5 } },
    status: "running",
    started_at: 0,
    ...over,
  }) as unknown as Test;
const item = (idx: number, over: Partial<TestItem> = {}): TestItem =>
  ({
    id: `i${idx}`,
    idx,
    status: "queued",
    n_prompt: 512,
    n_gen: 128,
    n_threads: idx,
    n_gpu_layers: 99,
    n_cpu_moe: 0,
    batch_size: 2048,
    ubatch_size: 512,
    cache_type_k: "f16",
    cache_type_v: "f16",
    flash_attn: "on",
    mtp: "off",
    ...over,
  }) as unknown as TestItem;
const result = (idx: number, test_type: "pp" | "tg", avg_tps: number): ResultRow =>
  ({
    id: `r${idx}${test_type}`,
    idx,
    test_type,
    avg_tps,
    stddev_tps: 0,
    n_prompt: 512,
    n_gen: 128,
  }) as unknown as ResultRow;

const answer = (r: Test, items: TestItem[], results: ResultRow[] = []) =>
  mocks.getTest.mockResolvedValue({ run: r, items, results, paused: false, paused_since: null });
const passes = (ms = 1) => act(async () => void (await vi.advanceTimersByTimeAsync(ms)));
async function open(readOnly = false) {
  const page = (
    <Routes>
      <Route path="/tests/:id" element={<TestDetail />} />
    </Routes>
  );
  const view = render(
    <MemoryRouter initialEntries={["/tests/t1"]}>
      <TestViewProvider value={{ api: mainTestViewApi, readOnly, testPath: (id) => `/tests/${id}` }}>
        {page}
      </TestViewProvider>
    </MemoryRouter>
  );
  await passes();
  const column = (label: string) =>
    [...view.container.querySelectorAll("thead tr:first-child th")].findIndex((th) =>
      th.textContent?.startsWith(label)
    );
  // Each item is two rows: its values and its progress strip.
  const cells = (label: string) =>
    [...view.container.querySelectorAll("tbody tr:nth-child(odd)")].map((tr) => tr.children[column(label)].textContent);
  return { ...view, cells };
}

beforeEach(() => {
  vi.useFakeTimers();
  vi.setSystemTime(60_000);
  mocks.getBatchMembers.mockResolvedValue({ members: [] });
  mocks.pauseTest.mockResolvedValue({});
});
afterEach(() => vi.useRealTimers());

describe("TestDetail", () => {
  it("keeps the last prompt speed on screen while the same item generates", async () => {
    answer(run(), [item(0, { status: "processing", live_tps: 321.5 }), item(1)]);
    const { cells } = await open();
    expect(cells("PP tok/s")).toEqual(["321.5", "—"]);
    answer(run(), [item(0, { status: "generating", live_tps: 20 }), item(1)]);
    await passes(2_000);
    expect(cells("PP tok/s")).toEqual(["321.5", "—"]);
    expect(cells("TG tok/s")).toEqual(["20.0", "—"]);
    expect(screen.getByText(/Est\. remaining \(rough\)/)).toBeTruthy();
  });

  it("filters and sorts the finished table", async () => {
    answer(
      run({ status: "partial" }),
      [
        item(0, { status: "done" }),
        item(1, { status: "failed_oom", error: "out of memory" }),
        item(2, { status: "done" }),
      ],
      [result(0, "tg", 30), result(2, "tg", 10)]
    );
    const { cells } = await open();
    expect(cells("#")).toEqual(["1", "2", "3"]);
    fireEvent.click(screen.getByText("TG tok/s"));
    expect(cells("TG tok/s")).toEqual(["—", "10.00", "30.00"]);
    fireEvent.click(screen.getByRole("button", { name: "Failed (1)" }));
    expect(cells("#")).toEqual(["2"]);
    fireEvent.click(screen.getByRole("button", { name: "Queued (0)" }));
    expect(screen.getByText("No tests match the current filter.")).toBeTruthy();
  });

  it("offers Pause to the owner and nothing to an observer", async () => {
    answer(run(), [item(0)]);
    const own = await open();
    fireEvent.click(screen.getByRole("button", { name: "Pause" }));
    await passes();
    expect(mocks.pauseTest).toHaveBeenCalledWith("t1");
    expect(screen.getByRole("button", { name: "Resume" })).toBeTruthy();
    own.unmount();
    await open(true);
    expect(screen.queryByRole("button", { name: /^(Pause|Resume|Stop)$/ })).toBeNull();
  });

  it("shows a context test's own section instead of the item table, one per batch member", async () => {
    const probe = (id: string, status: Test["status"]) =>
      run({
        id,
        kind: "probe",
        status,
        config: { sweep: {}, probe: { mode: "keep_context" } } as unknown as Test["config"],
      });
    mocks.getBatchMembers.mockResolvedValue({ members: [probe("t1", "running"), probe("t2", "scheduled")] });
    answer(probe("t1", "running"), [item(0)]);
    await open();
    expect(screen.getByText("Context tests")).toBeTruthy();
    expect(screen.getByText(/Queued, waiting its turn/)).toBeTruthy();
    expect(screen.getAllByText("Open ↗")).toHaveLength(1);
    expect(screen.queryByText(/Total runs/)).toBeNull();
  });

  it("still shows results from before items were tracked", async () => {
    answer(run({ status: "done" }), [], [result(0, "pp", 100)]);
    const { container } = await open();
    expect(screen.getByText("Results")).toBeTruthy();
    expect(container.querySelectorAll("tbody tr")).toHaveLength(1);
  });
});
