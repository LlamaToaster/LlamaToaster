// The model catalog: rows, who may see them, registration and metadata.

import { createHash } from "node:crypto";
import { getDb } from "../migrate.js";
import { ggufMetadataPatch } from "../../model-header.js";
import type { Model, ModelDirFile, ModelMetadata, RegisterModelInput } from "../../../../shared/types.js";
import { safeParseJson } from "./json.js";

interface ModelRow {
  id: string;
  filename: string;
  size_bytes: number;
  source: string;
  hf_repo: string | null;
  hf_file: string | null;
  metadata: string;
  created_at: number;
  hf_identity_locked: number;
}

function mapModel(row: ModelRow): Model {
  return {
    id: row.id,
    filename: row.filename,
    size_bytes: row.size_bytes,
    source: row.source as Model["source"],
    hf_repo: row.hf_repo ?? undefined,
    hf_file: row.hf_file ?? undefined,
    metadata: JSON.parse(row.metadata || "{}"),
    created_at: row.created_at,
    hf_identity_locked: row.hf_identity_locked === 1,
  };
}

export function deriveModelId(input: RegisterModelInput): string {
  const key =
    input.source === "huggingface"
      ? `hf:${input.hf_repo ?? ""}/${input.hf_file ?? ""}`
      : `local:${input.filename ?? ""}:${input.size_bytes ?? 0}`;
  return createHash("sha256").update(key).digest("hex");
}

export const modelRepo = {
  listModels(): Model[] {
    const rows = getDb()
      .prepare("SELECT * FROM models ORDER BY created_at DESC")
      .all() as ModelRow[];
    return rows.map(mapModel);
  },

  // The catalog stays global internally (content-addressed dedup, identity
  // locks), but what a signed-in user SEES is only the models that are
  // theirs: ones they registered, have results for (incl. imports), or have
  // on one of their own machines. Stops the catalog telling every tenant
  // what everyone else downloads. userId undefined = single-tenant/admin view.
  listModelsVisibleTo(userId: string | undefined): Model[] {
    if (userId === undefined) return this.listModels();
    const rows = getDb()
      .prepare(
        `SELECT m.* FROM models m
         WHERE m.created_by = ?
            OR EXISTS (SELECT 1 FROM model_registrations g WHERE g.model_id = m.id AND g.user_id = ?)
            OR EXISTS (SELECT 1 FROM results r WHERE r.model_id = m.id AND r.user_id = ?)
            OR m.id IN (
              SELECT json_extract(f.value, '$.sha256')
              FROM workers w, json_each(COALESCE(w.model_files_json, '[]')) f
              WHERE w.user_id = ?
            )
         ORDER BY m.created_at DESC`
      )
      .all(userId, userId, userId, userId) as ModelRow[];
    // The caller's own header reading (from their own machine's file) wins
    // over the shared consensus -- what they see about their own file can't
    // be poisoned by another tenant at all.
    const own = new Map(
      (
        getDb()
          .prepare(`SELECT model_id, fields_json FROM model_header_reports WHERE scope = ?`)
          .all(userId) as { model_id: string; fields_json: string }[]
      ).map((r) => [r.model_id, safeParseJson<Partial<ModelMetadata>>(r.fields_json, {})])
    );
    return rows.map((row) => {
      const model = mapModel(row);
      const mine = own.get(model.id);
      return mine ? { ...model, metadata: { ...model.metadata, ...mine } } : model;
    });
  },

  // The same rule as listModelsVisibleTo, for one id. Every route that takes a
  // model id from a caller checks this first and answers exactly as it would
  // for an unknown id, so a catalog row can't be used or probed by someone it
  // doesn't belong to (audit 2026-10-18 A11).
  isModelVisibleTo(userId: string | undefined, id: string): boolean {
    if (userId === undefined) return true;
    return !!getDb()
      .prepare(
        `SELECT 1 FROM models m
         WHERE m.id = ? AND (
              m.created_by = ?
           OR EXISTS (SELECT 1 FROM model_registrations g WHERE g.model_id = m.id AND g.user_id = ?)
           OR EXISTS (SELECT 1 FROM results r WHERE r.model_id = m.id AND r.user_id = ?)
           OR m.id IN (
             SELECT json_extract(f.value, '$.sha256')
             FROM workers w, json_each(COALESCE(w.model_files_json, '[]')) f
             WHERE w.user_id = ?
           )
         )`
      )
      .get(id, userId, userId, userId, userId);
  },

  // One row as listModelsVisibleTo would return it: the caller's own reading on
  // top of the shared record, or undefined if they can't see it.
  getModelVisibleTo(userId: string | undefined, id: string): Model | undefined {
    if (!this.isModelVisibleTo(userId, id)) return undefined;
    const model = this.getModel(id);
    if (!model || userId === undefined) return model;
    const own = getDb()
      .prepare(`SELECT fields_json FROM model_header_reports WHERE model_id = ? AND scope = ?`)
      .get(id, userId) as { fields_json: string } | undefined;
    return own ? { ...model, metadata: { ...model.metadata, ...safeParseJson<Partial<ModelMetadata>>(own.fields_json, {}) } } : model;
  },

  // A model as one specific machine should see it: the shared catalog row
  // with that machine's own reading of its own copy of the file (last
  // heartbeat's model_files_json entry for this hash) on top. Anything the
  // server decides for a job on that machine -- MTP capability, context
  // ceilings, the payload the worker receives -- goes through this, so no
  // other tenant's report can steer it (docs/PLAN_MODEL_METADATA_TRUST.md).
  // Falls back to the plain catalog row when the machine has no reading.
  getModelForWorker(id: string, workerId: string | null | undefined): Model | undefined {
    const model = this.getModel(id);
    if (!model || !workerId) return model;
    const row = getDb().prepare(`SELECT model_files_json FROM workers WHERE id = ?`).get(workerId) as
      | { model_files_json: string | null }
      | undefined;
    const files = safeParseJson<ModelDirFile[]>(row?.model_files_json ?? null, []);
    const own = files.find((f) => f.sha256 === id && f.state !== "missing");
    if (!own) return model;
    return { ...model, metadata: { ...model.metadata, ...ggufMetadataPatch(own) } };
  },

  getModel(id: string): Model | undefined {
    const row = getDb().prepare("SELECT * FROM models WHERE id = ?").get(id) as
      | ModelRow
      | undefined;
    return row ? mapModel(row) : undefined;
  },

  // Multi-user Stage 4 (MULTIUSER_PLAN.md §4.4): created_by is set on the
  // first insert. The conflict WHERE clause is the ownership enforcement: an
  // unclaimed model (created_by NULL -- single-tenant mode, or a shared
  // content-addressed row) stays updatable; once a model has a creator, only
  // that creator's calls may overwrite filename/hf_repo/hf_file/metadata --
  // anyone else's call silently no-ops (updateModelMetadata below remains the
  // always-open path for filling in a missing field, e.g. backfilling
  // n_layer). `IS` rather than `=` so two NULLs compare equal.
  //
  // Second WHERE clause: once hf_identity_locked is set (an actual in-app
  // download), the row's identity can only be changed by another real
  // download, never by queue.ts's registerHashVerifiedModelFiles
  // re-guessing the repo from a hash a fork/mirror also shares.
  //
  // opts.verifiedBy is the server's own proof of identity, never a client's
  // claim: "download" (workers.ts's download callback -- this worker fetched
  // exactly this hf_repo/hf_file and its sha256 matched; also locks the row)
  // or "index" (queue.ts's heartbeat path -- a live hf_gguf_index pair). A
  // verified write wins over ownership and hands the row back to the shared
  // catalog (created_by NULL), so a user who registered a file's hash first
  // can't keep the real download from correcting it, or later delete it out
  // from under everyone (audit 2026-10-11 N3). The lock rule still applies.
  registerModel(input: RegisterModelInput, opts: { verifiedBy?: "download" | "index" } = {}): Model {
    const id = input.id ?? deriveModelId(input);
    getDb()
      .prepare(
        `INSERT INTO models (id, filename, size_bytes, source, hf_repo, hf_file, metadata, created_by, created_at, hf_identity_locked)
         VALUES (@id, @filename, @size_bytes, @source, @hf_repo, @hf_file, @metadata, @created_by, @now, @locked)
         ON CONFLICT(id) DO UPDATE SET
           filename = excluded.filename,
           size_bytes = excluded.size_bytes,
           source = excluded.source,
           hf_repo = excluded.hf_repo,
           hf_file = excluded.hf_file,
           metadata = excluded.metadata,
           hf_identity_locked = excluded.hf_identity_locked,
           created_by = CASE WHEN @verified = 1 THEN NULL ELSE models.created_by END
         WHERE (models.created_by IS NULL OR models.created_by IS excluded.created_by OR @verified = 1)
           AND (models.hf_identity_locked = 0 OR excluded.hf_identity_locked = 1)`
      )
      .run({
        id,
        filename: input.filename ?? "",
        size_bytes: input.size_bytes ?? 0,
        source: input.source,
        hf_repo: input.hf_repo ?? null,
        hf_file: input.hf_file ?? null,
        metadata: JSON.stringify(input.metadata ?? {}),
        created_by: opts.verifiedBy ? null : (input.created_by ?? null),
        now: Date.now(),
        locked: opts.verifiedBy === "download" ? 1 : 0,
        verified: opts.verifiedBy ? 1 : 0,
      });
    return this.getModel(id)!;
  },

  // POST /api/models: a client registration only ever creates a row, never
  // changes an existing one -- a shared catalog row is written only by the
  // verified paths above. Returns null when the id is already taken.
  insertModelIfAbsent(input: RegisterModelInput): Model | null {
    const id = input.id ?? deriveModelId(input);
    const { changes } = getDb()
      .prepare(
        `INSERT INTO models (id, filename, size_bytes, source, hf_repo, hf_file, metadata, created_by, created_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
         ON CONFLICT(id) DO NOTHING`
      )
      .run(
        id,
        input.filename ?? "",
        input.size_bytes ?? 0,
        input.source,
        input.hf_repo ?? null,
        input.hf_file ?? null,
        JSON.stringify(input.metadata ?? {}),
        input.created_by ?? null,
        Date.now()
      );
    return changes > 0 ? this.getModel(id)! : null;
  },

  // A user added this model through POST /api/models (see the
  // model_registrations table). Idempotent.
  addModelRegistration(userId: string, modelId: string): void {
    getDb()
      .prepare(`INSERT INTO model_registrations (user_id, model_id, created_at) VALUES (?, ?, ?) ON CONFLICT DO NOTHING`)
      .run(userId, modelId, Date.now());
  },

  // Whether anyone other than `userId` has added this model.
  hasOtherModelRegistrations(modelId: string, userId: string): boolean {
    return !!getDb()
      .prepare(`SELECT 1 FROM model_registrations WHERE model_id = ? AND user_id != ? LIMIT 1`)
      .get(modelId, userId);
  },

  // Takes a model off one user's list without deleting the shared row: drops
  // their registration and, if they were its creator, hands the row to the
  // shared catalog (the others who added it still see it).
  removeModelRegistration(userId: string, modelId: string): void {
    const database = getDb();
    database.transaction(() => {
      database.prepare(`DELETE FROM model_registrations WHERE user_id = ? AND model_id = ?`).run(userId, modelId);
      database.prepare(`UPDATE models SET created_by = NULL WHERE id = ? AND created_by = ?`).run(modelId, userId);
    })();
  },

  hasModelRegistration(userId: string, modelId: string): boolean {
    return !!getDb()
      .prepare(`SELECT 1 FROM model_registrations WHERE user_id = ? AND model_id = ?`)
      .get(userId, modelId);
  },

  // The live index hash for a repo/file path, if the index has one.
  hfIndexLiveShaFor(repoId: string, filename: string): string | null {
    const row = getDb()
      .prepare(
        `SELECT sha256 FROM hf_gguf_index
         WHERE repo_id = ? AND filename = ? AND deleted_at IS NULL
         ORDER BY last_seen DESC LIMIT 1`
      )
      .get(repoId, filename) as { sha256: string } | undefined;
    return row?.sha256 ?? null;
  },

  // True when (sha256, repo_id, filename) is a live row of the server's own
  // HF index -- the server-side check that a worker's heartbeat hf_match is
  // real rather than self-asserted (routes/queue.ts).
  hfIndexHasLivePair(sha256: string, repoId: string, filename: string): boolean {
    return !!getDb()
      .prepare(
        `SELECT 1 FROM hf_gguf_index
         WHERE sha256 = ? AND repo_id = ? AND filename = ? AND deleted_at IS NULL`
      )
      .get(sha256, repoId, filename);
  },

  // Writes a model's whole metadata object as given (no merge) -- for callers
  // that already built the complete intended shape, e.g. hf-header.ts
  // replacing every header field with the server's own HF read.
  setModelMetadata(id: string, metadata: ModelMetadata): void {
    getDb().prepare("UPDATE models SET metadata = ? WHERE id = ?").run(JSON.stringify(metadata), id);
  },

  // Merges into a model's existing metadata rather than replacing it
  // wholesale like registerModel's upsert does -- used to backfill a single
  // derived field (e.g. n_layer) onto a model that predates it without
  // disturbing anything else already recorded (arch, quant, ...).
  updateModelMetadata(id: string, patch: Partial<ModelMetadata>): Model | undefined {
    const existing = this.getModel(id);
    if (!existing) return undefined;
    const metadata = JSON.stringify({ ...existing.metadata, ...patch });
    getDb().prepare("UPDATE models SET metadata = ? WHERE id = ?").run(metadata, id);
    return this.getModel(id);
  },

  // Multi-user Stage 4 (MULTIUSER_PLAN.md §4.4): internal-only read of a
  // model's creator, for DELETE /api/models/:id's ownership check --
  // deliberately not part of the public Model type (nothing in the UI needs
  // it yet). undefined means the model doesn't exist at all, distinct from
  // null (exists, but unclaimed -- single-tenant mode or a legacy row).
  getModelCreatedBy(id: string): string | null | undefined {
    const row = getDb().prepare(`SELECT created_by FROM models WHERE id = ?`).get(id) as
      | { created_by: string | null }
      | undefined;
    return row?.created_by;
  },

  // results.model_id is a foreign key (foreign_keys=ON, see migrate.ts) with
  // no ON DELETE clause, so SQLite rejects deleting a model any existing
  // result row still references -- check first so the route can return a
  // clean 409 instead of a raw SQLite constraint error.
  countResultsForModel(modelId: string): number {
    const row = getDb().prepare("SELECT COUNT(*) as n FROM results WHERE model_id = ?").get(modelId) as {
      n: number;
    };
    return row.n;
  },

  // A model deleted while a run against it is still in flight would let the
  // worker's eventual per-item terminal report (POST /api/runs/:id/items/:idx,
  // see routes/runs.ts) hit the same FK constraint above once it tries to
  // insert a `results` row for a model that's already gone -- that insert
  // would fail, the worker's safeItemTerminal would retry and give up, and
  // that item (and potentially the whole run) would be stuck "running"
  // forever with no result and no clear error. Block deletion up front
  // instead.
  // Scheduled counts too: its job already carries the model and will report
  // results against it once claimed (audit 2026-10-18 A4). runs.model_id has
  // no foreign key, so nothing below this check would stop the delete.
  countRunningTestsForModel(modelId: string): number {
    const row = getDb()
      .prepare("SELECT COUNT(*) as n FROM runs WHERE model_id = ? AND status IN ('running','scheduled')")
      .get(modelId) as { n: number };
    return row.n;
  },

  deleteModel(id: string): Model | undefined {
    const model = this.getModel(id);
    if (!model) return undefined;
    getDb().prepare("DELETE FROM models WHERE id = ?").run(id);
    getDb().prepare("DELETE FROM model_header_reports WHERE model_id = ?").run(id);
    return model;
  },
};
