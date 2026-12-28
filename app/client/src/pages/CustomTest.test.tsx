import { act, fireEvent, render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Model, Worker } from "../types";

const mocks = vi.hoisted(() => ({
  listModels: vi.fn(),
  listWorkers: vi.fn(),
  getModelLocations: vi.fn(),
  getWorkerVram: vi.fn(),
  triggerTest: vi.fn(),
}));
vi.mock("../api/client", () => ({
  api: new Proxy(mocks, {
    get: (target, name: string) => Reflect.get(target, name) ?? (() => Promise.reject(new Error(name))),
  }),
  ApiError: class extends Error {},
}));
import { CustomTest } from "./CustomTest";

const GB = 1024 ** 3;
const model = (id: string, repo: string, metadata: object): Model =>
  ({
    id,
    filename: `${id}.gguf`,
    source: "huggingface",
    hf_repo: repo,
    hf_file: `${id}.gguf`,
    size_bytes: 8 * GB,
    metadata: { quant: "Q4_K_M", ...metadata },
    created_at: 0,
  }) as unknown as Model;
const base = model("base", "maker/base", { n_layer: 32 });
const draft = model("draft", "maker/base", { n_layer: 4, mtp_role: "draft" });
const otherDraft = model("other", "maker/other", { n_layer: 4, mtp_role: "draft" });

const nvidia = { name: "NVIDIA GeForce RTX 3080", vendor: "nvidia" };
const intel = { name: "Intel UHD 770", vendor: "intel" };
const worker = (id: string, gpu: object[], backend = "cuda"): Worker =>
  ({
    id,
    displayName: id,
    platform: "win",
    backend,
    activeDownloads: [],
    modelFiles: [],
    hardware: { platform: "win32", cpu: { model: "cpu", cores: 8 }, gpu, mem_total_bytes: 32 * GB },
  }) as unknown as Worker;

const saved = {
  n_prompt: [777],
  n_gen: [64],
  threads: [3],
  n_gpu_layers: [33],
  batch_size: [512],
  ubatch_size: [256],
  cache_type_k: ["f16"],
  cache_type_v: ["f16"],
  flash_attn: ["on"],
  repeats: 2,
};
const remember = (workerId: string, draftId = "", sweep: object | null = saved) => {
  localStorage.setItem("llamatoaster:custom-test:last-worker", workerId);
  localStorage.setItem(
    `llamatoaster:custom-test:last-model:${workerId}`,
    JSON.stringify({ modelId: "base", mtpModelId: draftId })
  );
  if (sweep) localStorage.setItem(`llamatoaster:sweep:base:${workerId}`, JSON.stringify(sweep));
};

const passes = (ms = 1) => act(async () => void (await vi.advanceTimersByTimeAsync(ms)));
async function open() {
  render(
    <MemoryRouter>
      <CustomTest />
    </MemoryRouter>
  );
  for (let i = 0; i < 5; i++) await passes();
}
async function submit() {
  fireEvent.click(screen.getByRole("button", { name: "Trigger test" }));
  await passes();
}
const sent = () => mocks.triggerTest.mock.calls.at(-1)![0];

beforeEach(() => {
  vi.useFakeTimers();
  localStorage.clear();
  mocks.listModels.mockResolvedValue([base, draft, otherDraft]);
  mocks.listWorkers.mockResolvedValue([worker("one", [nvidia]), worker("two", [nvidia, intel])]);
  const everywhere = ["one", "two", "cpu"];
  mocks.getModelLocations.mockResolvedValue({
    locations: { base: everywhere, draft: everywhere, other: everywhere },
    unreachable: [],
  });
  mocks.getWorkerVram.mockResolvedValue({ vram_free_before_mib: 20000, gpu_memory_total_mib: 24000 });
  mocks.triggerTest.mockResolvedValue({ id: "t1" });
});
afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
  for (const m of Object.values(mocks)) m.mockReset();
});

describe("CustomTest", () => {
  it("asks for a model and a machine before it sends anything", async () => {
    await open();
    await submit();
    expect(screen.getByText("Pick a model and a worker first")).toBeTruthy();
    expect(mocks.triggerTest).not.toHaveBeenCalled();
  });

  it("restores the last pair with its sweep, and sends no goals nobody answered", async () => {
    remember("one");
    await open();
    await submit();
    expect(sent()).toMatchObject({ model_id: "base", worker_id: "one", sweep: saved });
    expect(sent().goals).toBeUndefined();
    expect(sent().mtp_model_id).toBeUndefined();
    expect(screen.getByRole("link", { name: "View test →" }).getAttribute("href")).toBe("/tests/t1");
  });

  it("starts a new pair from no and full offload, and remembers it once sent", async () => {
    remember("one", "", null);
    await open();
    await submit();
    expect(sent().sweep.n_gpu_layers).toEqual([0, 33]);
    expect(JSON.parse(localStorage.getItem("llamatoaster:sweep:base:one")!)).toEqual(sent().sweep);
  });

  it("starts from no offload on a machine without a GPU", async () => {
    mocks.listWorkers.mockResolvedValue([worker("cpu", [], "cpu")]);
    remember("cpu", "", null);
    await open();
    await submit();
    expect(sent().sweep.n_gpu_layers).toEqual([0]);
  });

  it("restores the draft model, fills in its layers, and offers only drafts of the same repo", async () => {
    remember("one", "draft", { ...saved, mtp: ["on"] });
    await open();
    expect(screen.getByText("Draft GPU layers (-ngld)")).toBeTruthy();
    const options = [...(screen.getByLabelText("MTP model (draft)") as HTMLSelectElement).options];
    expect(options.map((o) => [o.value, o.disabled])).toEqual([
      ["", false],
      ["draft", false],
      ["other", true],
    ]);
    await submit();
    expect(sent().mtp_model_id).toBe("draft");
    expect(sent().sweep.n_gpu_layers_draft).toEqual([5]);
  });

  it("asks before it uses a GPU that needs another build", async () => {
    remember("two");
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(false);
    await open();
    const gpu = screen.getByLabelText("GPU") as HTMLSelectElement;
    fireEvent.change(gpu, { target: { value: "1" } });
    expect(gpu.value).toBe("");
    await submit();
    expect(sent().main_gpu).toBeUndefined();

    confirm.mockReturnValue(true);
    fireEvent.change(gpu, { target: { value: "1" } });
    expect(gpu.value).toBe("1");
    await submit();
    expect(sent().main_gpu_backend).toBe("vulkan");
    expect(sent().main_gpu).toBeTypeOf("number");

    fireEvent.change(gpu, { target: { value: "0" } });
    await submit();
    expect(sent()).toMatchObject({ main_gpu: 0, main_gpu_backend: undefined });
    expect(confirm).toHaveBeenCalledTimes(2);
  });

  it("warns when the layers do not fit the free memory, and lowers them on request", async () => {
    mocks.getWorkerVram.mockResolvedValue({ vram_free_before_mib: 4000, gpu_memory_total_mib: 8000 });
    remember("one");
    await open();
    expect(screen.getByText("May not fit in free VRAM.")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: /^Cap GPU layers/ }));
    expect(screen.queryByText("May not fit in free VRAM.")).toBeNull();
    await submit();
    expect(sent().sweep.n_gpu_layers[0]).toBeLessThan(33);
  });

  it("checks pasted JSON before it replaces the sweep", async () => {
    remember("one");
    await open();
    const details = screen.getByText("Advanced: raw JSON").closest("details")!;
    details.open = true;
    fireEvent(details, new Event("toggle"));
    const editor = details.querySelector("textarea")!;
    expect(JSON.parse(editor.value).n_prompt).toEqual([777]);

    const apply = screen.getByRole("button", { name: "Apply JSON to form" });
    fireEvent.change(editor, { target: { value: '{"n_prompt":[]}' } });
    fireEvent.click(apply);
    expect(screen.getByText("n_prompt must be a non-empty array of numbers")).toBeTruthy();

    const pasted = { ...saved, n_prompt: [99], mtp: ["off"], n_gpu_layers_draft: [0], n_cpu_moe: [0] };
    fireEvent.change(editor, { target: { value: JSON.stringify(pasted) } });
    fireEvent.click(apply);
    await submit();
    expect(sent().sweep).toEqual(pasted);
  });
});
