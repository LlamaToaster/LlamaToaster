// The tools the assistant may call, and running them for the caller.

import { HF_REPO_PATTERN, searchHfGgufModels, listHfGgufFiles } from "../../hf.js";
import { repo } from "../../db/repo.js";
import type { CommunityAggregateFilters } from "../../../../../shared/types.js";
import { HF_TOOL_TIMEOUT_MS } from "./config.js";

// Given to the model so it can look up real, current Hugging Face listings --
// repo ids, download/like counts, actual GGUF file sizes per quant -- instead
// of guessing from training data, which goes stale fast as new model
// generations ship (see hf.ts's header comment).
export const TOOLS = [
  {
    type: "function",
    function: {
      name: "search_huggingface_gguf_models",
      description:
        "Search Hugging Face for GGUF model repos matching a query. Use this before naming a specific " +
        "model in an answer -- it returns real, currently-existing repo ids with download/like counts, " +
        "which is far more reliable than recalling a model name from training data that may be outdated " +
        "or no longer the current generation.",
      parameters: {
        type: "object",
        properties: {
          query: { type: "string", description: "Search terms, e.g. 'qwen instruct 4b' or 'gemma gguf'." },
        },
        required: ["query"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "list_huggingface_gguf_files",
      description:
        "List the actual .gguf files in a specific Hugging Face repo, with real file sizes in bytes and " +
        "parsed quantization (e.g. Q4_K_M). Use this to pick a quant that actually fits a given RAM/VRAM " +
        "budget instead of guessing a size.",
      parameters: {
        type: "object",
        properties: {
          repo_id: { type: "string", description: "e.g. 'bartowski/Qwen_Qwen3.5-4B-GGUF'" },
        },
        required: ["repo_id"],
      },
    },
  },
  // The assistant's only window
  // into other users' data, and it can only ever see aggregates -- every row
  // repo.communityRepo returns is restricted to users who opted in, excludes
  // the caller's own contribution, and carries no username, account id or
  // machine id. It does carry contributorCount, which the assistant should
  // quote rather than presenting a one-machine row as a consensus (rows may
  // describe a single contributor unless the operator raises
  // COMMUNITY_MIN_CONTRIBUTORS -- see db/repo/community.ts). Requires
  // sign-in (see runTool below); with AUTH_ENABLED off or no session, both
  // tools return an error result instead of data.
  {
    type: "function",
    function: {
      name: "list_community_facets",
      description:
        "Discover what community benchmark data currently exists (models, backends, platforms, GPUs) -- " +
        "use this BEFORE get_community_aggregates to find a valid filter value instead of guessing one. " +
        "A value may be backed by as few as a single contributor -- always mention its contributor_count " +
        "rather than assuming it represents many people. Requires the user to be signed in.",
      parameters: { type: "object", properties: {} },
    },
  },
  {
    type: "function",
    function: {
      name: "get_community_aggregates",
      description:
        "Get anonymised, aggregated benchmark throughput (avg tok/s, avg RAM/VRAM) contributed by OTHER " +
        "users who opted in to sharing, optionally filtered by model_id/backend/platform/gpu_model. A row " +
        "may represent as few as a single contributor -- ALWAYS state its contributor_count when reporting " +
        "a number from this tool, never attribute a row to an individual, never speculate about who a " +
        "single-contributor row might belong to, and never combine two rows to try to narrow a group down " +
        "further. Requires the user to be signed in.",
      parameters: {
        type: "object",
        properties: {
          model_id: {
            type: "string",
            description: "Filter to one model's sha256 id (see the Registered models section above).",
          },
          backend: { type: "string", description: "e.g. 'cuda', 'vulkan', 'metal', 'cpu'." },
          platform: { type: "string", description: "e.g. 'linux', 'darwin', 'win32'." },
          gpu_model: { type: "string", description: "e.g. 'RTX 4090'." },
        },
      },
    },
  },
];

// callerId: the authenticated caller's user id, or undefined with
// AUTH_ENABLED off / no session (the same convention throughout this
// file). The two community tools need it both to exclude the
// caller's own runs from an aggregate and because there is
// no "other users" concept to query at all without a real caller identity.
export async function runTool(name: string, rawArguments: string, callerId: string | undefined): Promise<unknown> {
  let args: Record<string, unknown>;
  try {
    args = JSON.parse(rawArguments || "{}");
  } catch {
    return { error: "could not parse tool arguments as JSON" };
  }

  if (name === "search_huggingface_gguf_models") {
    const query = typeof args.query === "string" ? args.query : "";
    try {
      return { results: (await searchHfGgufModels(query, HF_TOOL_TIMEOUT_MS, "ai-tool-search")).items };
    } catch (err) {
      return { error: err instanceof Error ? err.message : String(err) };
    }
  }

  if (name === "list_huggingface_gguf_files") {
    const repoId = typeof args.repo_id === "string" ? args.repo_id : "";
    if (!HF_REPO_PATTERN.test(repoId)) return { error: "invalid repo id" };
    try {
      return { files: await listHfGgufFiles(repoId, HF_TOOL_TIMEOUT_MS, "ai-tool-tree") };
    } catch (err) {
      return { error: err instanceof Error ? err.message : String(err) };
    }
  }

  if (name === "list_community_facets") {
    if (!callerId) return { error: "sign in to use community benchmark data" };
    if (!repo.appSettingsRepo.get().communitySharingAllowed) {
      return { error: "community benchmark sharing is currently disabled by the operator" };
    }
    return repo.communityRepo.listFacets(callerId);
  }

  if (name === "get_community_aggregates") {
    if (!callerId) return { error: "sign in to use community benchmark data" };
    if (!repo.appSettingsRepo.get().communitySharingAllowed) {
      return { error: "community benchmark sharing is currently disabled by the operator" };
    }
    const filters: CommunityAggregateFilters = {
      modelId: typeof args.model_id === "string" ? args.model_id : undefined,
      backend: typeof args.backend === "string" ? args.backend : undefined,
      platform: typeof args.platform === "string" ? args.platform : undefined,
      gpuModel: typeof args.gpu_model === "string" ? args.gpu_model : undefined,
    };
    return { aggregates: repo.communityRepo.listAggregates(callerId, filters) };
  }

  return { error: `unknown tool ${name}` };
}
