// The "Add a model manually" panel.

import { type FormEvent, useState } from "react";
import { api } from "../../api/client";
import type { ModelMetadata, ModelSource } from "../../types";
import { IconChevronDown } from "../icons";
import { loadManualAddOpen, persistManualAddOpen } from "./displayPrefs";

const emptyForm = {
  source: "local" as ModelSource,
  id: "",
  filename: "",
  size_bytes: "",
  hf_repo: "",
  hf_file: "",
  metadata: "",
};

export function AddModelForm({ loadModels }: { loadModels: () => Promise<void> }) {
  const [form, setForm] = useState(emptyForm);
  const [addMsg, setAddMsg] = useState("");
  const [manualAddOpen, setManualAddOpen] = useState(loadManualAddOpen);

  async function handleAdd(e: FormEvent) {
    e.preventDefault();
    setAddMsg("");
    let metadata: ModelMetadata = {};
    if (form.metadata.trim()) {
      try {
        metadata = JSON.parse(form.metadata);
      } catch {
        setAddMsg("Invalid metadata JSON");
        return;
      }
    }
    try {
      await api.registerModel({
        source: form.source,
        id: form.id || undefined,
        filename: form.filename || undefined,
        size_bytes: Number(form.size_bytes) || 0,
        hf_repo: form.hf_repo || undefined,
        hf_file: form.hf_file || undefined,
        metadata,
      });
      setAddMsg("Registered ✓");
      setForm(emptyForm);
      await loadModels();
    } catch (err) {
      setAddMsg(`Error: ${err instanceof Error ? err.message : String(err)}`);
    }
  }

  return (
    <details
      className="group mt-8 border-t border-border"
      open={manualAddOpen}
      onToggle={(e) => {
        const open = e.currentTarget.open;
        setManualAddOpen(open);
        persistManualAddOpen(open);
      }}
    >
      <summary className="flex cursor-pointer items-center justify-between px-5 py-3 text-sm font-semibold text-muted">
        Add a model manually
        <IconChevronDown width={16} height={16} className="transition-transform group-open:rotate-180" />
      </summary>
      <form onSubmit={handleAdd} className="flex flex-col gap-3 border-t border-border px-5 py-4">
        <div className="flex flex-wrap gap-3">
          <label className="flex flex-col gap-1.5 text-sm">
            <span className="text-muted">Source</span>
            <select
              value={form.source}
              onChange={(e) => setForm({ ...form, source: e.target.value as ModelSource })}
              className="rounded-lg border border-border-strong bg-surface px-3 py-1.5 text-fg outline-none focus:border-accent"
            >
              <option value="local">local</option>
              <option value="huggingface">huggingface</option>
            </select>
          </label>
          <label className="flex flex-col gap-1.5 text-sm">
            <span className="text-muted">ID (sha256, optional)</span>
            <input
              value={form.id}
              onChange={(e) => setForm({ ...form, id: e.target.value })}
              placeholder="sha256:…"
              className="rounded-lg border border-border-strong bg-surface px-3 py-1.5 text-fg outline-none focus:border-accent"
            />
          </label>
          <label className="flex flex-col gap-1.5 text-sm">
            <span className="text-muted">Filename</span>
            <input
              value={form.filename}
              onChange={(e) => setForm({ ...form, filename: e.target.value })}
              placeholder="model.gguf"
              className="rounded-lg border border-border-strong bg-surface px-3 py-1.5 text-fg outline-none focus:border-accent"
            />
          </label>
          <label className="flex flex-col gap-1.5 text-sm">
            <span className="text-muted">Size bytes</span>
            <input
              value={form.size_bytes}
              onChange={(e) => setForm({ ...form, size_bytes: e.target.value })}
              type="number"
              placeholder="0"
              className="w-32 rounded-lg border border-border-strong bg-surface px-3 py-1.5 text-fg outline-none focus:border-accent"
            />
          </label>
        </div>
        {form.source === "huggingface" && (
          <div className="flex flex-wrap gap-3">
            <label className="flex flex-col gap-1.5 text-sm">
              <span className="text-muted">HF repo</span>
              <input
                value={form.hf_repo}
                onChange={(e) => setForm({ ...form, hf_repo: e.target.value })}
                placeholder="user/repo"
                className="rounded-lg border border-border-strong bg-surface px-3 py-1.5 text-fg outline-none focus:border-accent"
              />
            </label>
            <label className="flex flex-col gap-1.5 text-sm">
              <span className="text-muted">HF file</span>
              <input
                value={form.hf_file}
                onChange={(e) => setForm({ ...form, hf_file: e.target.value })}
                placeholder="model-q4_k_m.gguf"
                className="rounded-lg border border-border-strong bg-surface px-3 py-1.5 text-fg outline-none focus:border-accent"
              />
            </label>
          </div>
        )}
        <label className="flex flex-col gap-1.5 text-sm">
          <span className="text-muted">Metadata JSON</span>
          <input
            value={form.metadata}
            onChange={(e) => setForm({ ...form, metadata: e.target.value })}
            placeholder='{"arch":"llama","quant":"q4_k_m"}'
            className="rounded-lg border border-border-strong bg-surface px-3 py-1.5 text-fg outline-none focus:border-accent"
          />
        </label>
        <div className="flex items-center gap-3">
          <button
            type="submit"
            className="self-start rounded-lg bg-accent px-4 py-1.5 text-sm font-semibold text-accent-fg"
          >
            Register
          </button>
          {addMsg && <span className="text-sm text-muted">{addMsg}</span>}
        </div>
      </form>
    </details>
  );
}
