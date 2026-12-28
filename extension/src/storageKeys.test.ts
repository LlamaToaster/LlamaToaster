import { describe, expect, it, vi } from "vitest";
import { storedKeys } from "./storageKeys";

describe("storedKeys", () => {
  it("asks for the keys alone where the browser has getKeys", async () => {
    const get = vi.fn();
    const keys = await storedKeys({ get, getKeys: async () => ["settings", "facts:a/b.gguf@main"] });
    expect(keys).toEqual(["settings", "facts:a/b.gguf@main"]);
    expect(get).not.toHaveBeenCalled();
  });

  it("falls back to reading everything where it has not", async () => {
    const get = vi.fn(async () => ({ settings: {}, "facts:a/b.gguf@main": { v: 6 } }));
    expect(await storedKeys({ get } as never)).toEqual(["settings", "facts:a/b.gguf@main"]);
    expect(get).toHaveBeenCalledWith(null);
  });
});
