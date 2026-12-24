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
      worker("box", { activeDownloads: [{ job_id: "j", bytes: 250, total_bytes: 1000 }] } as unknown as Partial<Worker>),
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
});
