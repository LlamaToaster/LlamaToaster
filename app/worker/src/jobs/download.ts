import { createHash } from "node:crypto";
import { existsSync, mkdirSync, createWriteStream, createReadStream, unlinkSync, statSync } from "node:fs";
import { dirname } from "node:path";
import { Readable, Transform } from "node:stream";
import { pipeline } from "node:stream/promises";
import { setTimeout as sleepUntil } from "node:timers/promises";
import type { ModelDownloadCallbackInput, ActiveJobReport, DownloadModelJobPayload } from "../../../../shared/types.js";
import { dropSetAside, finishPart, keepExistingTarget, restoreSetAside, setAsidePath } from "../downloadVerify.js";
import { readGgufInfo } from "../gguf.js";
import { fetchExpectedSha256, getWorkerHfHeaders, hfResolveUrl, validateHfFile, validateHfRepo } from "../hf.js";
import type { LocalModelCache } from "../local-cache.js";
import { log } from "../log.js";
import type { lookupHashes } from "../model-scanner.js";

/** What a download may use of the worker process; tests pass their own. */
export interface DownloadServices {
  readonly workerName: string;
  readonly machineId: string;
  /** Where a file of this name goes. Throws for one that would land outside model_dir. */
  resolveTarget(hfFile: string): string;
  /** Hugging Face files the server knows by these hashes. */
  lookupHashes(sha256s: string[]): ReturnType<typeof lookupHashes>;
  cacheModelFile(entry: Parameters<LocalModelCache["upsert"]>[0]): Promise<void>;
  /** Registers the file with the server, with retries. False when that never got through. */
  reportResult(result: ModelDownloadCallbackInput): Promise<boolean>;
}

/** One download's own state. Several run at once, so none of it is shared (see process/downloads.ts's runDownloadJob). */
export interface DownloadControl {
  /** Aborted by a pause or a cancel. */
  readonly signal: AbortSignal;
  /** The abort is a cancel: nothing will resume, so the partial file goes too. */
  discardRequested(): boolean;
  report(patch: Partial<Omit<ActiveJobReport, "job_id">>): void;
}

// Hashes a file already fully on disk, streamed rather than read whole into
// memory (models are often multiple GB). Used by executeDownloadModelJob
// AFTER the download completes, not inline during the write -- a Range-
// resumed download only streams the NEW bytes, so hashing inline would only
// ever cover the tail written in this particular process run, not bytes
// written by an earlier attempt before a pause/restart. One full sequential
// read of the file is a bounded, known cost regardless of how many times a
// download was paused and resumed.
function hashFile(path: string): Promise<{ sha256: string; byteLength: number }> {
  return new Promise((resolve, reject) => {
    const hash = createHash("sha256");
    let byteLength = 0;
    const rs = createReadStream(path);
    rs.on("data", (chunk: Buffer) => {
      hash.update(chunk);
      byteLength += chunk.length;
    });
    rs.on("end", () => resolve({ sha256: hash.digest("hex"), byteLength }));
    rs.on("error", reject);
  });
}

/**
 * Downloads one model file, verifies it, and registers it with the server.
 * Throws when it did not get all the way, a pause and a cancel included.
 */
export async function executeDownloadModelJob(
  worker: DownloadServices,
  job: DownloadControl,
  payload: DownloadModelJobPayload
): Promise<void> {
  const { signal } = job;
  validateHfRepo(payload.hf_repo);
  validateHfFile(payload.hf_file);
  const target = worker.resolveTarget(payload.hf_file);
  const partPath = `${target}.part`;
  mkdirSync(dirname(target), { recursive: true });
  const progressKey = `${payload.hf_repo}/${payload.hf_file}`;
  const downloadStartedAt = Date.now();
  job.report({ phase: "downloading", bytes: 0, detail: progressKey });

  // Obtain expected SHA256 BEFORE download (spec: Before download obtain expected SHA256)
  let expectedSha256: string | null = null;
  try {
    // The server resolves it at enqueue time (and enforces it on the
    // callback); an older server doesn't, so fall back to asking HF.
    expectedSha256 = payload.expected_sha256 ?? (await fetchExpectedSha256(payload.hf_repo, payload.hf_file, signal));
    if (expectedSha256) log.info(`expected SHA256 for ${progressKey}: ${expectedSha256}`);
    else log.info(`no expected SHA256 available for ${progressKey} (non-LFS or HF lookup failed)`);
  } catch {
    // leave as null -> post-hash fallback to index existence check
  }

  try {
    // A .part left over from an earlier attempt (paused, crashed, or a
    // transient network drop) is resumed via an HTTP Range request rather
    // than restarted from byte 0 -- see the 206 handling below. If the
    // target itself already exists, the transfer is already done (e.g. this
    // job is a fresh re-queue of a download whose earlier attempt finished
    // downloading but never got registered -- see the "already present"
    // branch below); either way, hashing/metadata/registration always still
    // run afterward, since "the bytes are on disk" and "the catalog knows
    // about it" are two different things.
    let resumeFrom = 0;
    // Left by an attempt that died before it could put the file back.
    restoreSetAside(target);
    const hadTarget = existsSync(target);
    if (hadTarget) job.report({ phase: "finalizing", detail: "hashing" });
    let hashed = await keepExistingTarget(target, expectedSha256, hashFile);
    if (hashed) {
      log.info(`${progressKey} already present at ${target}, skipping re-download`);
    } else {
      if (hadTarget) {
        log.warn(
          `${progressKey}: the file at ${target} isn't the one wanted -- set aside as ${setAsidePath(target)} until the download is verified`
        );
        job.report({ phase: "downloading", detail: progressKey });
      }
      try {
        resumeFrom = statSync(partPath).size;
      } catch {
        resumeFrom = 0;
      }
      if (resumeFrom > 0) log.info(`resuming ${progressKey} from byte ${resumeFrom} (${partPath})`);
      else log.info(`downloading ${progressKey} -> ${target}`);

      const sourceUrl = hfResolveUrl(payload.hf_repo, payload.hf_file);
      // Resolver bucket benefits from HF_TOKEN (3000->5000 anonymous->free,
      // PRO 12000, Team 20000 etc) and benefits from precise RateLimit t= retry
      // (mirrors huggingface_hub 1.2.0+ smart retry for downloads).
      const baseHeaders: Record<string, string> = { "user-agent": "llamatoaster-worker" };
      if (resumeFrom > 0) baseHeaders.range = `bytes=${resumeFrom}-`;
      const headers = getWorkerHfHeaders(baseHeaders);
      let upstream = await fetch(sourceUrl, { headers, redirect: "follow", signal });
      // Smart 429 retry: parse RateLimit t= like huggingface_hub does for resolvers.
      if (upstream.status === 429) {
        const tRaw = upstream.headers.get("ratelimit") ?? upstream.headers.get("RateLimit") ?? "";
        const tm = tRaw.match(/t\s*=\s*(\d+)/i) ?? upstream.headers.get("retry-after")?.match(/(\d+)/);
        const waitSec = tm ? Number(tm[1]) : 15;
        const waitMs = Number.isFinite(waitSec) && waitSec > 0 && waitSec <= 300 ? waitSec * 1000 : 15000;
        log.warn(
          `[hf] download 429 for ${progressKey} (resolvers bucket) -- retrying after ${Math.ceil(waitMs / 1000)}s`
        );
        await sleepUntil(waitMs, undefined, { signal });
        upstream = await fetch(sourceUrl, { headers, redirect: "follow", signal });
      }
      if (!upstream.body || (!upstream.ok && upstream.status !== 206)) {
        throw new Error(`download failed: ${upstream.status} ${upstream.statusText}`);
      }

      // Some CDN edges/mirrors don't honor Range and just return 200 with
      // the full body -- appending that on top of existing bytes would
      // corrupt the file, so treat it as a fresh download instead of
      // trusting our own resumeFrom.
      const resumed = upstream.status === 206;
      if (resumeFrom > 0 && !resumed) {
        log.warn(`${progressKey}: server ignored the Range request, restarting from byte 0`);
        resumeFrom = 0;
      }

      const contentLength = Number(upstream.headers.get("content-length"));
      const totalBytes = Number.isFinite(contentLength) && contentLength > 0 ? contentLength + resumeFrom : undefined;
      if (totalBytes) job.report({ total_bytes: totalBytes });
      job.report({ bytes: resumeFrom });

      let received = resumeFrom;
      const tracker = new Transform({
        transform(chunk: Buffer, _enc, cb) {
          received += chunk.length;
          job.report({ bytes: received });
          cb(null, chunk);
        },
      });
      await pipeline(
        Readable.fromWeb(upstream.body as any),
        tracker,
        createWriteStream(partPath, { flags: resumed ? "a" : "w" })
      );
      const elapsedMs = Date.now() - downloadStartedAt;
      log.info(`downloaded ${progressKey} -> ${partPath} in ${elapsedMs}ms`);
      job.report({ phase: "finalizing", detail: "hashing" });
      hashed = await finishPart(partPath, target, expectedSha256, hashFile);
      try {
        if (dropSetAside(target)) log.warn(`${progressKey}: replaced the different file that was at ${target}`);
      } catch (err) {
        log.warn(
          `${progressKey}: couldn't remove ${setAsidePath(target)}: ${err instanceof Error ? err.message : String(err)}`
        );
      }
    }
    const { sha256, byteLength } = hashed!;

    // Download verification: compare expected vs actual (spec: After download calculate SHA256, compare, detect corruption)
    let verificationState: "verified" | "unknown" = "unknown";
    if (expectedSha256) {
      // keepExistingTarget/finishPart let nothing else this far.
      verificationState = "verified";
      log.info(`Download verified: ${progressKey} hash matches expected ${expectedSha256}`);
    } else {
      // Fallback: check HF index existence (covers mirrored/cached expected unavailable)
      try {
        const hashes = await worker.lookupHashes([sha256]);
        const match = hashes.get(sha256);
        if (match) {
          verificationState = "verified";
          log.info(`Download verified via HF index: ${progressKey} matches ${match.repo_id}/${match.filename}`);
        } else {
          verificationState = "unknown";
          log.info(`Download hash not found in HF index: ${progressKey}`);
        }
      } catch (err) {
        log.warn(`Hash lookup failed for ${progressKey}: ${err instanceof Error ? err.message : String(err)}`);
        verificationState = "unknown";
      }
    }

    job.report({ detail: "reading GGUF metadata" });
    const {
      n_layer,
      mtp_layers,
      quant,
      param_count,
      trained_ctx,
      n_head_kv,
      head_dim_k,
      head_dim_v,
      n_embd,
      n_head,
      sliding_window,
      sliding_window_pattern,
      shared_kv_layers,
      kv_layout,
      debugReason,
    } = await readGgufInfo(target);
    log.info(
      `gguf metadata for ${progressKey}: n_layer=${n_layer ?? "unknown"} mtp_layers=${mtp_layers ?? "unknown"} ` +
        `quant=${quant ?? "unknown"} ` +
        `param_count=${param_count ?? "unknown"} trained_ctx=${trained_ctx ?? "unknown"} ` +
        `n_head_kv=${n_head_kv ?? "unknown"} head_dim_k=${head_dim_k ?? "unknown"} ` +
        `head_dim_v=${head_dim_v ?? "unknown"} sliding_window=${sliding_window ?? "none"} ` +
        `sliding_window_pattern=${sliding_window_pattern ?? "unknown"} shared_kv_layers=${shared_kv_layers ?? "none"}` +
        `${debugReason ? ` (${debugReason})` : ""}`
    );

    // Update local cache with the new file info. Identity (hf_model_id) and
    // integrity (state) are recorded independently: this file came from
    // payload.hf_repo/payload.hf_file by construction, so that provenance is
    // stamped even when the hash couldn't be verified against anything yet
    // (no expected SHA + not indexed), so an "unknown"-state download keeps
    // its identity instead of waiting for a much later scan to re-derive it. GGUF
    // header metadata is stamped here too (with gguf_checked_at so a later
    // reconciliation's backfillGgufMetadata doesn't re-read it) -- the same
    // fields go to the server's catalog via the callback below, and keeping
    // a copy in the cache means this file's heartbeat reports them even if
    // the callback registration raced a scan.
    await worker.cacheModelFile({
      path: payload.hf_file,
      size: byteLength,
      mtime: statSync(target).mtimeMs,
      sha256,
      hf_model_id: `${payload.hf_repo}/${payload.hf_file}`,
      // This upsert *is* a fresh identity stamp -- stamping hf_checked_at now
      // means the entry won't look stale (and trigger a redundant re-lookup)
      // until the usual 24h re-verify window elapses.
      hf_checked_at: Date.now(),
      n_layer: n_layer ?? undefined,
      mtp_layers: mtp_layers ?? undefined,
      quant: quant ?? undefined,
      param_count: param_count ?? undefined,
      trained_ctx: trained_ctx ?? undefined,
      n_head_kv: n_head_kv ?? undefined,
      head_dim_k: head_dim_k ?? undefined,
      head_dim_v: head_dim_v ?? undefined,
      n_embd: n_embd ?? undefined,
      n_head: n_head ?? undefined,
      sliding_window: sliding_window ?? undefined,
      sliding_window_pattern: sliding_window_pattern ?? undefined,
      shared_kv_layers: shared_kv_layers ?? undefined,
      kv_layout: kv_layout ?? undefined,
      gguf_checked_at: Date.now(),
      last_verified: Date.now(),
      state: verificationState,
    });

    // No explicit "refresh" call needed here: collectState reads model_files
    // straight from localModelCache on every heartbeat/queue poll
    // (getModelFilesWithState), so the upsert above is visible to the server
    // within one beat.

    const reported = await worker.reportResult({
      worker: worker.workerName,
      machine_id: worker.machineId,
      hf_repo: payload.hf_repo,
      hf_file: payload.hf_file,
      ok: true,
      sha256,
      size_bytes: byteLength,
      n_layer,
      mtp_layers,
      quant,
      param_count,
      trained_ctx,
      n_head_kv,
      head_dim_k,
      head_dim_v,
      n_embd,
      n_head,
      sliding_window,
      sliding_window_pattern,
      shared_kv_layers,
      kv_layout,
    });
    if (!reported) {
      // The file is on disk and hashed, but the server never learned about
      // it -- surface this as a real job failure instead of letting
      // workerMain report {ok: true} for a download the catalog never
      // registered (see app/server/src/routes/workers.ts's registerModel call).
      throw new Error(`downloaded ${progressKey} but the completion callback never got through`);
    }
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    try {
      restoreSetAside(target);
    } catch (restoreErr) {
      log.warn(
        `${progressKey}: couldn't put ${setAsidePath(target)} back: ${restoreErr instanceof Error ? restoreErr.message : String(restoreErr)}`
      );
    }
    const discard = signal.aborted && job.discardRequested();
    if (discard) {
      // Cancel Download (routes/workers.ts's cancel route ->
      // requestDownloadDiscard) -- unlike a plain pause, the .part is
      // deleted: there's nothing to resume, this download is being thrown
      // away outright.
      try {
        unlinkSync(partPath);
        log.info(`model download cancelled for ${progressKey} (.part deleted)`);
      } catch (unlinkErr) {
        log.warn(
          `model download cancelled for ${progressKey}, but couldn't delete .part: ${
            unlinkErr instanceof Error ? unlinkErr.message : String(unlinkErr)
          }`
        );
      }
    } else if (signal.aborted) {
      // Paused (routes/workers.ts's pause route -> requestDownloadStop) --
      // the .part file is deliberately left in place so a fresh
      // download_model job for the same file resumes instead of restarting.
      // Still reported as a job failure (worker_jobs.status='failed', same
      // posture as a user-stopped benchmark job -- see requestStop's own
      // comment) since nothing further will happen for THIS job.
      const keptBytes = (() => {
        try {
          return statSync(partPath).size;
        } catch {
          return 0;
        }
      })();
      log.info(`model download paused for ${progressKey} (${keptBytes} bytes kept for resume)`);
    } else {
      log.error(`model download failed for ${progressKey}: ${message}`);
    }
    await worker.reportResult({
      worker: worker.workerName,
      machine_id: worker.machineId,
      hf_repo: payload.hf_repo,
      hf_file: payload.hf_file,
      ok: false,
      error: discard ? "cancelled by user" : signal.aborted ? "paused by user" : message,
    });
    throw err; // also mark the worker_jobs row itself failed
  }
}
