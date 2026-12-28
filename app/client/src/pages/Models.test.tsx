import { act, fireEvent, render, screen, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Model, Worker } from "../types";

const mocks = vi.hoisted(() => ({
  listModels: vi.fn(),
  listWorkers: vi.fn(),
  getModelLocations: vi.fn(),
  searchHf: vi.fn(),
  listHfFiles: vi.fn(),
  downloadHfFile: vi.fn(),
  pauseDownload: vi.fn(),
  getDownloadStatus: vi.fn(),
  deleteModelFileFromWorker: vi.fn(),
  getJobStatus: vi.fn(),
  registerModel: vi.fn(),
}));
vi.mock("../api/client", () => ({
  api: new Proxy(mocks, {
    get: (target, name: string) => Reflect.get(target, name) ?? (() => Promise.reject(new Error(name))),
  }),
  ApiError: class extends Error {},
}));
import { Models } from "./Models";

const model = (id: string, quant: string, repo = "maker/Some-8B-GGUF"): Model =>
  ({
    id,
    filename: `${id}.gguf`,
    source: "huggingface",
    hf_repo: repo,
    hf_file: `${id}.gguf`,
    size_bytes: 1000,
    metadata: { quant },
    created_at: 0,
  }) as unknown as Model;
const worker = (id: string, over: Partial<Worker> = {}): Worker =>
  ({ id, displayName: id, activeDownloads: [], modelFiles: [], ...over }) as unknown as Worker;
const repo = (id: string) => ({ id, downloads: 1, likes: 1 });

const passes = (ms = 1) => act(async () => void (await vi.advanceTimersByTimeAsync(ms)));
async function open() {
  render(
    <MemoryRouter>
      <Models />
    </MemoryRouter>
  );
  await passes(10);
}
const button = (name: string | RegExp) => screen.getByRole("button", { name });

beforeEach(() => {
  vi.useFakeTimers();
  localStorage.clear();
  sessionStorage.clear();
  vi.spyOn(window, "confirm").mockReturnValue(true);
  mocks.listModels.mockResolvedValue([model("a", "Q4_K_M"), model("b", "Q8_0")]);
  mocks.listWorkers.mockResolvedValue([worker("box")]);
  mocks.getModelLocations.mockResolvedValue({ locations: { a: ["box"], b: ["box"] }, unreachable: [] });
  // Never instant, as over a network.
  mocks.searchHf.mockImplementation(
    () => new Promise((r) => setTimeout(() => r({ results: [repo("maker/First-8B-GGUF")], nextCursor: null }), 5))
  );
  mocks.listHfFiles.mockResolvedValue([{ path: "First-Q4_K_M.gguf", size_bytes: 1000 }]);
  mocks.downloadHfFile.mockResolvedValue({ job_id: "j" });
  mocks.pauseDownload.mockResolvedValue({});
  mocks.deleteModelFileFromWorker.mockResolvedValue({ job_id: "d" });
});
afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
});

describe("Models", () => {
  it("deletes a file from one machine and re-reads the list only once that is done", async () => {
    mocks.getJobStatus.mockResolvedValueOnce({ status: "claimed" }).mockResolvedValue({ status: "completed" });
    await open();
    fireEvent.click(button("Expand Some-8B-GGUF"));
    fireEvent.click(button("Delete a.gguf from box"));
    await passes();
    expect(mocks.deleteModelFileFromWorker).toHaveBeenCalledWith("box", "a.gguf");
    mocks.getModelLocations.mockResolvedValue({ locations: { b: ["box"] }, unreachable: [] });
    await passes(2_000);
    expect(button("Delete a.gguf from box")).toBeTruthy();
    await passes(2_000);
    expect(screen.queryByRole("button", { name: "Delete a.gguf from box" })).toBeNull();
    expect(button("Delete b.gguf from box")).toBeTruthy();
  });

  it("follows a download from the queue to the end, then re-reads the list", async () => {
    mocks.getDownloadStatus.mockResolvedValue({ status: "pending" });
    await open();
    fireEvent.click(screen.getByText(/1 downloads/));
    await passes();
    fireEvent.click(button("Download Q4_K_M"));
    await passes();
    expect(mocks.downloadHfFile).toHaveBeenCalledWith("box", "maker/First-8B-GGUF", "First-Q4_K_M.gguf");
    const row = () => within(screen.getByText("Active downloads").parentElement!);
    expect(row().getByText("Queued")).toBeTruthy();

    mocks.listWorkers.mockResolvedValue([
      worker("box", {
        activeDownloads: [{ job_id: "j", bytes: 250, total_bytes: 1000 }],
      } as unknown as Partial<Worker>),
    ]);
    await passes(2_000);
    expect(row().getByText(/^25% · /)).toBeTruthy();

    mocks.listWorkers.mockResolvedValue([worker("box")]);
    mocks.getDownloadStatus.mockResolvedValue({ status: "completed" });
    mocks.listModels.mockClear();
    await passes(6_000);
    expect(screen.queryByText("Active downloads")).toBeNull();
    expect(mocks.listModels).toHaveBeenCalled();
  });

  it("asks for a machine before downloading when there are several", async () => {
    mocks.listWorkers.mockResolvedValue([worker("box"), worker("other")]);
    Element.prototype.scrollIntoView = vi.fn();
    await open();
    fireEvent.click(screen.getByText(/1 downloads/));
    await passes();
    fireEvent.click(button("Download Q4_K_M"));
    expect(screen.getByText("Choose a worker above before downloading.")).toBeTruthy();
    expect(mocks.downloadHfFile).not.toHaveBeenCalled();
  });

  it("drops the answer of a search that a newer one has replaced", async () => {
    await open();
    const query = screen.getByPlaceholderText("e.g. llama-3-8b");
    const search = (q: string, ms: number) => {
      mocks.searchHf.mockImplementationOnce(
        () => new Promise((r) => setTimeout(() => r({ results: [repo(`maker/${q}-GGUF`)], nextCursor: null }), ms))
      );
      fireEvent.change(query, { target: { value: q } });
      fireEvent.submit(query.closest("form")!);
    };
    search("slow", 500);
    search("fast", 100);
    await passes(1_000);
    expect(screen.getByText("fast-GGUF")).toBeTruthy();
    expect(screen.queryByText("slow-GGUF")).toBeNull();
  });

  it("remembers open groups and filters for the next visit", async () => {
    await open();
    fireEvent.click(button("Expand Some-8B-GGUF"));
    fireEvent.change(screen.getByLabelText("Author"), { target: { value: "maker" } });
    document.body.innerHTML = "";
    await open();
    expect(button("Collapse Some-8B-GGUF")).toBeTruthy();
    expect((screen.getByLabelText("Author") as HTMLSelectElement).value).toBe("maker");
  });

  it("refuses to register a model with broken metadata", async () => {
    await open();
    fireEvent.change(screen.getByLabelText("Metadata JSON"), { target: { value: "{broken" } });
    fireEvent.submit(screen.getByLabelText("Metadata JSON").closest("form")!);
    await passes();
    expect(screen.getByText("Invalid metadata JSON")).toBeTruthy();
    expect(mocks.registerModel).not.toHaveBeenCalled();
  });

  it.each([
    ["another machine", "other"],
    ["no machine", ""],
  ])("resumes a download on its own machine with %s selected", async (_, selected) => {
    mocks.listWorkers.mockResolvedValue([worker("box"), worker("other")]);
    mocks.getDownloadStatus.mockResolvedValue({ status: "claimed" });
    Element.prototype.scrollIntoView = vi.fn();
    await open();
    const picker = screen.getByLabelText("Download to worker");
    fireEvent.change(picker, { target: { value: "box" } });
    fireEvent.click(screen.getByText(/1 downloads/));
    await passes();
    fireEvent.click(button("Download Q4_K_M"));
    await passes();
    fireEvent.click(button("Pause downloading First-Q4_K_M.gguf"));
    await passes();
    fireEvent.change(picker, { target: { value: selected } });
    mocks.downloadHfFile.mockClear().mockResolvedValue({ job_id: "j2" });
    fireEvent.click(button("Resume"));
    await passes();
    expect(mocks.downloadHfFile.mock.calls).toEqual([["box", "maker/First-8B-GGUF", "First-Q4_K_M.gguf"]]);
    // The same row goes on, under the new job.
    expect(screen.getAllByRole("button", { name: /^Pause downloading/ })).toHaveLength(1);
    expect(screen.queryByRole("button", { name: "Resume" })).toBeNull();
    expect(screen.queryByText("Choose a worker above before downloading.")).toBeNull();
    fireEvent.click(button("Pause downloading First-Q4_K_M.gguf"));
    await passes();
    expect(mocks.pauseDownload).toHaveBeenLastCalledWith("box", "j2");
  });

  describe("with a size filter that matches next to nothing", () => {
    // An endless listing of 8B models, with a 70B one on the pages named.
    const listing = (...with70B: number[]) => {
      mocks.searchHf.mockImplementation(({ cursor }: { cursor?: string }) => {
        const page = cursor ? Number(cursor) : 0;
        const results = [repo(`maker/P${page}-8B-GGUF`)];
        if (with70B.includes(page)) results.push(repo(`maker/Big${page}-70B-GGUF`));
        const answer = { results, nextCursor: String(page + 1) };
        return new Promise((r) => setTimeout(() => r(answer), 5));
      });
    };
    // The page's other such slider, above this one, filters the models already here.
    const sizeFrom = (stop: string) =>
      fireEvent.change(screen.getAllByLabelText("Minimum parameters").at(-1)!, { target: { value: stop } });
    const only70B = () => sizeFrom("7"); // 32B and up
    const asked = () => mocks.searchHf.mock.calls.length;
    // In small steps: the page only reacts to an answer between them.
    const settle = async () => {
      for (let i = 0; i < 40; i++) await passes(10);
    };
    beforeEach(() => {
      // Full by itself, so that nothing is fetched before the filter is set.
      const first = Array.from({ length: 15 }, (_, i) => repo(`maker/M${i}-8B-GGUF`));
      mocks.searchHf.mockImplementation(
        () => new Promise((r) => setTimeout(() => r({ results: first, nextCursor: "1" }), 5))
      );
    });

    it("stops after eight pages, and looks through eight more on each Next", async () => {
      await open();
      listing(12);
      mocks.searchHf.mockClear();
      only70B();
      await settle();
      expect(asked()).toBe(8);
      expect(screen.getByText(/try Next, or widen the filter above/)).toBeTruthy();

      fireEvent.click(button("Next →"));
      await settle();
      expect(asked()).toBe(16);
      expect(screen.getByText("Big12-70B-GGUF")).toBeTruthy();
      expect(screen.getByText(/click Next to keep looking/)).toBeTruthy();
    });

    it("fills up a short page on Next before moving on, so that nothing is skipped", async () => {
      await open();
      listing();
      mocks.searchHf.mockClear();
      const shown = () => screen.queryAllByText(/^P\d+-8B-GGUF$/).map((a) => a.textContent);
      fireEvent.click(button("Next →"));
      await settle();
      expect(asked()).toBe(8);
      expect(screen.getByText("Page 2")).toBeTruthy();
      expect(shown()).toEqual([1, 2, 3, 4, 5, 6, 7, 8].map((n) => `P${n}-8B-GGUF`));

      fireEvent.click(button("Next →"));
      await settle();
      expect(asked()).toBe(15);
      expect(screen.getByText("Page 2")).toBeTruthy();
      expect(shown()).toHaveLength(15);
      expect(screen.queryByText(/click Next to keep looking|No further results/)).toBeNull();

      fireEvent.click(button("Next →"));
      await settle();
      expect(screen.getByText("Page 3")).toBeTruthy();
      expect(shown()[0]).toBe("P16-8B-GGUF");
    });

    it("looks again after a new search", async () => {
      await open();
      listing();
      only70B();
      await settle();
      mocks.searchHf.mockClear();
      fireEvent.submit(screen.getByPlaceholderText("e.g. llama-3-8b").closest("form")!);
      await settle();
      expect(asked()).toBe(1 + 8);
    });

    it("looks again after the filter is changed", async () => {
      await open();
      listing();
      only70B();
      await settle();
      mocks.searchHf.mockClear();
      sizeFrom("6");
      await settle();
      expect(asked()).toBe(8);
    });
  });
});
