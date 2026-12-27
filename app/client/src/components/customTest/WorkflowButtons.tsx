// Shortcuts that rewrite part of the grid, and the concurrency ladder.

import { type Dispatch, type SetStateAction, useState } from "react";
import { api } from "../../api/client";
import type { GoalsConfig } from "../../goals";
import { type Sweep, WORKLOAD_SIZE_PRESETS } from "./sweepForm";

export function WorkflowButtons({
  goals,
  sweep,
  setSweep,
  threadsMax,
  modelId,
  workerId,
  setLastRunId,
}: {
  goals: GoalsConfig;
  sweep: Sweep;
  setSweep: Dispatch<SetStateAction<Sweep>>;
  threadsMax: number;
  modelId: string;
  workerId: string;
  setLastRunId: (id: string) => void;
}) {
  const [workflowMsg, setWorkflowMsg] = useState("");

  // N6 -- the CPU-focused preset template. Threads are the DOMINANT variable
  // on CPU-bound rows (M7 says so explicitly), so this is where -t stops being
  // held and starts being an axis; ngl is pinned at 0 to keep it that way.
  function applyCpuTemplate(): void {
    const ladder = [...new Set([1, 2, 4, Math.max(1, threadsMax - 1), threadsMax])]
      .filter((n) => n >= 1 && n <= threadsMax)
      .sort((a, b) => a - b);
    setSweep((current) => ({
      ...current,
      threads: ladder,
      n_gpu_layers: [0],
      n_cpu_moe: [0],
      n_gpu_layers_draft: [0],
      mtp: ["off"],
    }));
    setWorkflowMsg(
      `CPU template applied: threads varied across ${ladder.join(", ")} with ngl pinned at 0. The running build's own ISA dispatch is recorded on these rows, so two CPUs on the same build tag are no longer silently comparable.`
    );
  }

  // M2 -- Test B's prompt sizes are PRE-SELECTED around the stated target, so
  // the default matrix is centred on the user's own question rather than a
  // fixed ladder.
  function applyTargetSizes(): void {
    const target = goals.target_ctx;
    if (target == null) {
      setWorkflowMsg("State a target context first — that is what the sizes are anchored to.");
      return;
    }
    const around = [...new Set([Math.round(target / 8), Math.round(target / 2), target])]
      .filter((n) => n >= 128)
      .sort((a, b) => a - b);
    setSweep((current) => ({ ...current, n_prompt: around }));
    setWorkflowMsg(`Prompt sizes pre-selected around your ${target.toLocaleString()} target: ${around.join(", ")}.`);
  }

  // Sets -p/-n to the pair that matches the stated workload shape's own
  // premise (see WORKLOAD_SIZE_PRESETS) -- an explicit action, not a
  // reactive rewrite on workload change, matching this form's existing
  // "nothing changes until you press a workflow button" posture.
  function applyWorkloadSizes(): void {
    const preset = WORKLOAD_SIZE_PRESETS[goals.workload];
    setSweep((current) => ({ ...current, n_prompt: preset.n_prompt, n_gen: preset.n_gen }));
    setWorkflowMsg(
      `Prompt/gen sizes set for the "${goals.workload}" workload: -p ${preset.n_prompt.join(
        ", "
      )} · -n ${preset.n_gen.join(", ")}. This changes what gets measured -- it does not touch the wPP/wTG scoring weights, which are applied separately.`
    );
  }

  // N5 -- the concurrency ladder. Rows land as ordinary results with
  // `concurrency` set; the knee is derived on read, never stored as a verdict.
  async function startKneeLadder(): Promise<void> {
    if (!modelId || !workerId) {
      setWorkflowMsg("Pick a model and a machine first.");
      return;
    }
    const nPrompt = goals.target_ctx ?? sweep.n_prompt[0] ?? 4096;
    const nGen = sweep.n_gen[0] ?? 128;
    setWorkflowMsg("Enqueueing the concurrency ladder…");
    try {
      const run = await api.triggerTest({
        model_id: modelId,
        worker_id: workerId,
        kind: "runtime",
        knee: { n_prompt: nPrompt, n_gen: nGen, slots: [1, 2, 4, 8], repeats: 1 },
        sweep,
      });
      setLastRunId(run.id);
      setWorkflowMsg(
        "Concurrency ladder scheduled at slots 1 · 2 · 4 · 8. The knee is the smallest slot count whose TTFT p95 exceeds 2× its slots = 1 value — derived from the stored rows, never asserted."
      );
    } catch (err) {
      setWorkflowMsg(err instanceof Error ? err.message : String(err));
    }
  }

  // Each states what it does to the grid rather than silently rewriting it.
  return (
    <div className="border-t border-border pt-5">
      <span className="text-sm font-medium text-fg">Workflows</span>
      <div className="mt-3 flex flex-wrap gap-2">
        <button
          type="button"
          onClick={applyCpuTemplate}
          className="rounded-lg border border-border-strong px-3 py-1.5 text-xs font-semibold text-fg hover:border-accent/40 hover:text-accent"
        >
          CPU-focused template
        </button>
        <button
          type="button"
          onClick={applyTargetSizes}
          aria-disabled={goals.target_ctx == null}
          title={
            goals.target_ctx == null
              ? "State a target context in Q2 first — that is what the sizes anchor to"
              : "Pre-selects prompt sizes around your stated target"
          }
          className="rounded-lg border border-border-strong px-3 py-1.5 text-xs font-semibold text-fg hover:border-accent/40 hover:text-accent"
        >
          Sizes around my target
        </button>
        <button
          type="button"
          onClick={applyWorkloadSizes}
          title={`Sets -p/-n to match the "${goals.workload}" workload shape's own premise, instead of leaving the sweep at whatever it was before you picked a workload`}
          className="rounded-lg border border-border-strong px-3 py-1.5 text-xs font-semibold text-fg hover:border-accent/40 hover:text-accent"
        >
          Sizes for my workload
        </button>
        <button
          type="button"
          onClick={() => void startKneeLadder()}
          disabled={!modelId || !workerId}
          className="rounded-lg border border-border-strong px-3 py-1.5 text-xs font-semibold text-fg hover:border-accent/40 hover:text-accent disabled:opacity-50"
        >
          Start concurrency ladder
        </button>
      </div>
      {workflowMsg && <p className="mt-2 text-xs leading-relaxed text-muted">{workflowMsg}</p>}
    </div>
  );
}
