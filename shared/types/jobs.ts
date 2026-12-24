// The jobs a worker takes from the queue.

import type { Backend } from "./backends.js";
import type { FitCheckJobPayload, FitMapJobPayload } from "./fit.js";
import type { Model } from "./models.js";
import type { TestProbeJobPayload } from "./probe.js";
import type { MeasureQualityJobPayload } from "./quality.js";
import type { CurvePointSpec, FillCurveSpec, SweepConfig } from "./tests.js";

export interface InstallBuildJobPayload {
  tag: string;
  asset_name: string;
  download_url: string;
  // GitHub-reported size of asset_name's zip -- lets the worker show an
  // accurate progress bar before the first response header arrives.
  // Optional: an older server queueing a fresh install simply omits it.
  size_bytes?: number;
  // CUDA builds need their matching cudart redistributable (the cublas/
  // cudart DLLs) extracted next to the binaries or they can't load at all
  // (see LlamaCppRelease.cudart_assets). The server resolves the pairing
  // from its cached GitHub data -- never from a browser-supplied URL --
  // and the worker re-validates the host before downloading. Absent for
  // every non-CUDA build and any platform without a cudart zip.
  cudart_name?: string;
  cudart_url?: string;
  cudart_size_bytes?: number;
}

export interface DownloadModelJobPayload {
  hf_repo: string;
  hf_file: string;
  // Resolved by the server when the download is queued (HF index, else HF's
  // tree API). The download callback must report exactly this hash; the
  // worker verifies against it too. Absent on jobs queued before this existed.
  expected_sha256?: string | null;
}

export interface BenchmarkJob {
  run_id: string;
  model: Model;
  mtp_model?: Model;
  // The WHOLE sweep -- the worker loops it (one job per run, MULTIUSER_PLAN.md §1.1).
  sweep: Omit<SweepConfig, "model_id">;
  main_gpu?: number;
  llama_cpp_build: string; // tag; resolved to a path from installed_builds
  llama_cpp_backend: Backend;
  // Set on runtime-kind runs: "context_curve" executes N1's server-path
  // choreography for exactly one point; "knee" executes N5's load-driver
  // ladder. Absent = ordinary sweep execution.
  // "fill_curve" measures prefill along one context's fill, one curve per item.
  mode?: "sweep" | "context_curve" | "knee" | "fill_curve" | "speed_run" | "thread_sweep";
  curve_point?: CurvePointSpec;
  knee_spec?: KneeSpec;
  fill_curve?: FillCurveSpec;
  speed_run?: import("../speedRun.js").SpeedRunSpec;
  thread_sweep?: import("../speedRun.js").ThreadSweepSpec;
  // Items already terminal when this job was claimed -- set by the server at
  // claim time, so a requeued job (its worker crashed or lost the lease)
  // resumes instead of re-measuring them (audit 2026-10-11 N6). Older
  // servers never send it; older workers ignore it.
  completed_idx?: number[];
}

// N5 -- concurrency-knee ladder. Prompt/gen cells are fixed from the M2
// target; slots is Expert-editable ({1,2,4,8} default).
export interface KneeSpec {
  n_prompt: number;
  n_gen: number;
  repeats?: number;
  slots?: number[];
}

// activate_build/delete_build aren't in the plan's own Appendix A QueueJob
// union, but WorkerCard.tsx's Activate/Delete build buttons are real,
// actively-used functionality (not a minor edge feature) -- the worker's
// inbound HTTP server (the old /llama-cpp/activate, DELETE /llama-cpp/:tag)
// is gone under the pull model, so these have to become queue jobs like
// everything else, or the feature silently breaks. Kept minimal on purpose:
// both payloads are just the tag the worker already knows how to resolve
// against its own installed-build registry (worker/src/llama-builds.ts).
export interface ActivateBuildJobPayload {
  tag: string;
}

export interface DeleteBuildJobPayload {
  tag: string;
}

export type QueueJob =
  | { job_id: string; type: "benchmark"; payload: BenchmarkJob }
  | { job_id: string; type: "install_build"; payload: InstallBuildJobPayload }
  | { job_id: string; type: "activate_build"; payload: ActivateBuildJobPayload }
  | { job_id: string; type: "delete_build"; payload: DeleteBuildJobPayload }
  | { job_id: string; type: "download_model"; payload: DownloadModelJobPayload }
  | { job_id: string; type: "delete_model_file"; payload: { filename: string } }
  // Triggers a full model directory reconciliation on the worker
  | { job_id: string; type: "refresh_models"; payload: Record<string, never> }
  // No payload -- just a signal. Queued (not sent via HeartbeatResponse.control
  // like cancel/pause) so it takes its place behind whatever job is already
  // running instead of yanking the process mid-benchmark.
  | { job_id: string; type: "shutdown_worker"; payload: Record<string, never> }
  | { job_id: string; type: "run_probe"; payload: TestProbeJobPayload }
  | { job_id: string; type: "measure_quality"; payload: MeasureQualityJobPayload }
  | { job_id: string; type: "fit_map"; payload: FitMapJobPayload }
  | { job_id: string; type: "fit_check"; payload: FitCheckJobPayload }
  // The Serve page. Serial like a test, so they order correctly against tests; a
  // load job ends when the model is ready and the process outlives the job.
  | { job_id: string; type: "daemon_load"; payload: import("../daemonTypes.js").DaemonLoadJobPayload }
  | { job_id: string; type: "daemon_unload"; payload: Record<string, never> };
