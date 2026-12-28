// Finding a registered model's file on this machine, or a stand-in holding its header.

import { existsSync } from "node:fs";
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from "node:path";
import type { Model } from "../../../../shared/types.js";
import { prepareHeaderModel, shardNames } from "../headerFit.js";
import { getWorkerHfHeaders, hfResolveUrl, validateHfFile, validateHfRepo } from "../hf.js";
import type { PreparedModel } from "../jobs/services.js";
import type { LocalModelCache } from "../local-cache.js";
import { log } from "../log.js";
import { chooseModelPath, resolveInsideRoot } from "../modelPath.js";
import type { WorkerConfig } from "./config.js";

export type LocalModels = ReturnType<typeof createLocalModels>;

export function createLocalModels({
  config,
  headerCacheDir,
  localModelCache,
}: {
  config: WorkerConfig;
  headerCacheDir: string;
  localModelCache: LocalModelCache;
}) {
  // Resolves a registered Model to a concrete file path under model_dir, by what
  // the local model cache knows the file to be before where it sits (see
  // chooseModelPath). A hand-dropped file commonly lives at a
  // different path than the canonical HF one -- e.g. "Qwen3.5-9B-PRISM-DQ.gguf"
  // at the repo root while its HF filename is "Qwen3.5-9B/Qwen3.5-9B-PRISM-DQ.gguf"
  // (subfolder) -- and resolving straight from hf_file alone is what produced
  // the "model file not found at F:\...\Qwen3.5-9B\Qwen3.5-9B-PRISM-DQ.gguf"
  // benchmark failure. Throws when the file at that path is known to be another
  // one; a model with no file at all gets its own path back, for the caller's
  // "not found" message.
  async function resolveModelPath(model: Model): Promise<string> {
    const { choice, name, root, direct } = await chooseLocalModel(model, {});
    if (choice.kind === "different") {
      throw new Error(
        `the file at ${name} is not this model: it hashes to ${choice.actual}, not ${model.id}. Remove or rename it, or refresh this machine's models if it was just replaced.`
      );
    }
    if (choice.kind === "none") return direct;
    if (choice.path !== name) {
      log.info(`model ${model.id}: resolved to ${choice.path} (model_dir-relative), not its own path ${name}`);
    }
    return resolve(root, choice.path);
  }

  // The containment rule, then chooseModelPath over this machine's file cache.
  async function chooseLocalModel(model: Model, opts: { exactOnly?: boolean }) {
    const name = model.source === "local" ? model.filename : (model.hf_file ?? model.filename);
    if (!name) {
      throw new Error(`model ${model.id} has no filename to resolve (source=${model.source})`);
    }
    const root = resolve(config.model_dir);
    const direct = resolve(root, name);
    const rel = relative(root, direct);
    if (rel.startsWith("..") || isAbsolute(rel)) {
      throw new Error(`model filename resolves outside model_dir: ${name}`);
    }
    const entries = await localModelCache.getAll();
    const choice = chooseModelPath(
      model,
      name.split(sep).join("/"),
      entries,
      (p) => existsSync(resolve(root, p)),
      opts
    );
    if (choice.kind === "found") {
      const chosen = relative(root, resolve(root, choice.path));
      if (chosen.startsWith("..") || isAbsolute(chosen)) {
        throw new Error(`model file resolves outside model_dir: ${choice.path}`);
      }
    }
    return { choice, name, root, direct };
  }

  // Same containment rule as resolveModelPath, applied to a raw filename
  // coming from a download/delete job rather than a registered Model.
  function resolveDownloadTarget(hfFile: string): string {
    const resolved = resolveInsideRoot(config.model_dir, hfFile);
    if (!resolved) throw new Error(`hf_file must name a file inside model_dir: ${hfFile}`);
    return resolved;
  }

  // A path llama-fit-params can size: the model file when this machine has it,
  // else a sparse placeholder holding its real header (app/worker/src/headerFit.ts).
  async function modelPathOrHeader(
    model: Model,
    slot: string,
    opts: { exactOnly?: boolean } = {}
  ): Promise<PreparedModel> {
    // A file that is known or suspected to be some other file doesn't count as
    // this model when its header can answer instead.
    const { choice, name, root, direct } = await chooseLocalModel(model, opts);
    const hasHfSource = !!model.hf_repo && !!model.hf_file;
    if (choice.kind === "found" && (choice.proven || !opts.exactOnly || !hasHfSource)) {
      const local = resolve(root, choice.path);
      // A split model is only here when every shard is; otherwise fit would fail on
      // the missing ones when the headers can answer.
      const localDir = dirname(local);
      const complete = shardNames(basename(local)).every((f) => existsSync(join(localDir, f)));
      if (complete || !hasHfSource) {
        return { path: local, source: "local", fetchedBytes: 0, cleanup: async () => {} };
      }
    }
    if (!model.hf_repo || !model.hf_file) {
      if (choice.kind === "different") {
        throw new Error(
          `the file at ${name} is not this model, and the model has no Hugging Face source to size it from`
        );
      }
      throw new Error(`model file not found at ${direct}, and the model has no Hugging Face source to size it from`);
    }
    validateHfRepo(model.hf_repo);
    validateHfFile(model.hf_file);
    const repoId = model.hf_repo;
    const hm = await prepareHeaderModel({
      dir: join(headerCacheDir, slot.replace(/[^A-Za-z0-9_-]/g, "_")),
      file: model.hf_file,
      urlFor: (f) => hfResolveUrl(repoId, f),
      headers: getWorkerHfHeaders(),
    });
    return { path: hm.path, source: "header", fetchedBytes: hm.fetchedBytes, cleanup: hm.cleanup };
  }

  return { resolveModelPath, resolveDownloadTarget, modelPathOrHeader };
}
