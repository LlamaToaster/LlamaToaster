// Community aggregates: the one place where data crosses users.

import { getDb } from "../migrate.js";
import type { CommunityAggregateFilters, CommunityAggregateRow, CommunityFacets } from "../../../../shared/types.js";

// The k-anonymity floor communityRepo's aggregates are subject to: the
// minimum number of DISTINCT opted-in contributors a group must combine
// before it is returned at all. See communityRepo's own comment for why the
// default is 1 (no floor beyond consent) rather than BENCHMARKING_PLAN_V8.md
// §0.9's original 5. Read per call rather than at module load so a test (or
// an operator restarting with a different value) gets the current setting;
// the result is validated to a positive integer here because it is
// interpolated into SQL rather than bound as a parameter -- a HAVING
// threshold cannot be a bound parameter in the prepared statements below
// without reshuffling every existing positional argument.
export const DEFAULT_COMMUNITY_MIN_CONTRIBUTORS = 1;
export function communityMinContributors(): number {
  const raw = process.env.COMMUNITY_MIN_CONTRIBUTORS;
  if (raw == null || raw.trim() === "") return DEFAULT_COMMUNITY_MIN_CONTRIBUTORS;
  const n = Number(raw);
  if (!Number.isFinite(n) || !Number.isInteger(n) || n < 1) return DEFAULT_COMMUNITY_MIN_CONTRIBUTORS;
  return n;
}

// What another user's assistant may be told a model is called: only a row whose
// identity the server's own Hugging Face index backs, and its file name from there.
// Any other row's name is whatever its creator typed, and it would reach other
// users' AI context as instructions (audit 2026-11-01 E2). This also keeps a private
// local file's name out of community data.
//
// The identity is the file's own sha256 (downloads, scans), or the id the Add Model
// form derives from that same repo and file (deriveModelId): such a row holds
// nothing but the repo and file it is named after, so the index vouches for it
// just as well (audit 2026-11-15 F4). lt_sha256_hex is registered in migrate.ts.
const COMMUNITY_VERIFIED_MODEL = `EXISTS (SELECT 1 FROM hf_gguf_index i
               WHERE i.repo_id = m.hf_repo AND i.filename = m.hf_file AND i.deleted_at IS NULL
                 AND (i.sha256 = m.id OR m.id = lt_sha256_hex('hf:' || m.hf_repo || '/' || m.hf_file)))`;

// A worker reports its own hardware strings. Text fit for another user's assistant
// is short and looks like a product name; anything else reads as unknown.
function plainLabel(value: string | null): string | null {
  return value !== null && /^[\p{L}\p{N} ()._+\-/,:®™@]{1,64}$/u.test(value) ? value : null;
}

function labelledFacets(rows: { value: string; contributor_count: number }[]): { value: string; contributorCount: number }[] {
  return rows.flatMap((r) => {
    const value = plainLabel(r.value);
    return value === null ? [] : [{ value, contributorCount: r.contributor_count }];
  });
}

// Multi-user Stage 5 (MULTIUSER_PLAN.md §5.4) -- the AI assistant's one
// cross-tenant read (§5.3). Consent is still enforced HERE, in SQL
// (u.share_benchmarks = 1 / the consentWhere clause below) -- only opted-in
// users' rows are ever included, and the caller's own contribution is
// always excluded from their own results.
//
// BENCHMARKING_PLAN_V8.md §0.9 specified a hard k-anonymity floor of five
// distinct contributors per aggregate. That floor is now operator-tunable
// (COMMUNITY_MIN_CONTRIBUTORS, see communityMinContributors above) and
// defaults to 1 -- an aggregate may describe a single opted-in machine.
//
// Why the default moved: the group key is (model, backend, test_type,
// platform, gpu_model). Requiring five DISTINCT users on that exact
// combination suppressed effectively every row until the database is very
// large, which made the shared results base -- the entire point of the
// hosted instance -- answer nothing. What actually protects a contributor
// sits upstream of the floor and is still unconditional: the user's own
// flag (users.share_benchmarks, on by default, announced on the sign-in
// page, can always be turned off), a projection carrying no identity, account id
// or hostname, caller self-exclusion, and `build` deliberately kept out of
// the group key. Every row also carries contributor_count, so a consumer
// can say "one machine reported this" instead of implying a consensus.
//
// Set COMMUNITY_MIN_CONTRIBUTORS=5 to restore §0.9's original floor.
export const communityRepo = {
  // Matches the plan's own §5.4 SQL with one addition: ri.test_type is
  // added to the SELECT/GROUP BY on top of the plan's literal query. pp and
  // tg throughput are different units entirely (prompt processing vs.
  // generation) -- averaging them together, as the plan's SQL does, would
  // produce an avg_tps with no meaning. `build` stays OUT of the group key
  // exactly as the plan specifies (§5.4 point 4): it's high-cardinality and
  // near-unique per user at any given moment, which would re-identify
  // through the k-threshold same as a narrow filter would.
  listAggregates(callerId: string, filters: CommunityAggregateFilters = {}): CommunityAggregateRow[] {
    const rows = getDb()
      .prepare(
        `SELECT
           r.model_id AS model_id, m.hf_file AS model_filename,
           r.llama_cpp_backend AS backend,
           ri.test_type AS test_type,
           json_extract(w.hardware_json, '$.platform')     AS platform,
           json_extract(w.hardware_json, '$.gpu[0].model') AS gpu_model,
           COUNT(DISTINCT r.user_id)     AS contributor_count,
           COUNT(DISTINCT r.id)          AS run_count,
           ROUND(AVG(ri.avg_tps), 1)     AS avg_tps,
           ROUND(AVG(ri.ram_peak_mib))   AS avg_ram_peak_mib,
           ROUND(AVG(ri.vram_peak_mib))  AS avg_vram_peak_mib
         FROM runs r
         JOIN results ri ON ri.run_id = r.id
         JOIN models m  ON m.id = r.model_id
         LEFT JOIN workers w ON w.id = r.worker_id
         JOIN users u ON u.id = r.user_id AND u.share_benchmarks = 1
         WHERE r.user_id IS NOT NULL AND r.user_id <> ?
           -- Measured on a machine, not typed into a file: an import carries
           -- whatever numbers and filename its author wrote.
           AND ri.imported_bundle_id IS NULL
           AND ${COMMUNITY_VERIFIED_MODEL}
           AND (? IS NULL OR r.model_id = ?)
           AND (? IS NULL OR r.llama_cpp_backend = ?)
           AND (? IS NULL OR json_extract(w.hardware_json, '$.platform') = ?)
           AND (? IS NULL OR json_extract(w.hardware_json, '$.gpu[0].model') = ?)
         GROUP BY r.model_id, r.llama_cpp_backend, ri.test_type, platform, gpu_model
         HAVING COUNT(DISTINCT r.user_id) >= ${communityMinContributors()}
         ORDER BY avg_tps DESC`
      )
      .all(
        callerId,
        filters.modelId ?? null,
        filters.modelId ?? null,
        filters.backend ?? null,
        filters.backend ?? null,
        filters.platform ?? null,
        filters.platform ?? null,
        filters.gpuModel ?? null,
        filters.gpuModel ?? null
      ) as {
        model_id: string;
        model_filename: string | null;
        backend: string;
        test_type: string;
        platform: string | null;
        gpu_model: string | null;
        contributor_count: number;
        run_count: number;
        avg_tps: number;
        avg_ram_peak_mib: number | null;
        avg_vram_peak_mib: number | null;
      }[];
    return rows.map((row) => ({
      modelId: row.model_id,
      modelFilename: row.model_filename,
      backend: plainLabel(row.backend) ?? "unknown",
      testType: row.test_type,
      platform: plainLabel(row.platform),
      gpuModel: plainLabel(row.gpu_model),
      contributorCount: row.contributor_count,
      runCount: row.run_count,
      avgTps: row.avg_tps,
      avgRamPeakMib: row.avg_ram_peak_mib,
      avgVramPeakMib: row.avg_vram_peak_mib,
    }));
  },

  // Each dimension is counted on its own here (not listAggregates' full
  // group key), so a value appears the moment communityMinContributors()
  // distinct opted-in users have shared it -- regardless of which
  // model/backend they happened to run it with. Same floor as
  // listAggregates, enforced the same way: HAVING, not a post-filter, so a
  // value below the floor never reaches the caller at all.
  listFacets(callerId: string): CommunityFacets {
    const db = getDb();
    // Same import exclusion as listAggregates, read from the run: this query
    // has no results join.
    const consentWhere = `r.user_id IS NOT NULL AND r.user_id <> ? AND u.share_benchmarks = 1
           AND json_extract(r.config, '$.imported_bundle_id') IS NULL`;

    const models = db
      .prepare(
        `SELECT r.model_id AS model_id, m.hf_file AS filename, COUNT(DISTINCT r.user_id) AS contributor_count
         FROM runs r JOIN users u ON u.id = r.user_id JOIN models m ON m.id = r.model_id
         WHERE ${consentWhere} AND ${COMMUNITY_VERIFIED_MODEL}
         GROUP BY r.model_id
         HAVING COUNT(DISTINCT r.user_id) >= ${communityMinContributors()}`
      )
      .all(callerId) as { model_id: string; filename: string | null; contributor_count: number }[];

    // Every facet counts only runs on an index-backed model, as the aggregates
    // do: a label offered as a filter must lead to rows (audit 2026-11-15 F3).
    const backends = db
      .prepare(
        `SELECT r.llama_cpp_backend AS value, COUNT(DISTINCT r.user_id) AS contributor_count
         FROM runs r JOIN users u ON u.id = r.user_id JOIN models m ON m.id = r.model_id
         WHERE ${consentWhere} AND ${COMMUNITY_VERIFIED_MODEL}
         GROUP BY r.llama_cpp_backend
         HAVING COUNT(DISTINCT r.user_id) >= ${communityMinContributors()}`
      )
      .all(callerId) as { value: string; contributor_count: number }[];

    const platforms = db
      .prepare(
        `SELECT json_extract(w.hardware_json, '$.platform') AS value, COUNT(DISTINCT r.user_id) AS contributor_count
         FROM runs r JOIN users u ON u.id = r.user_id JOIN models m ON m.id = r.model_id LEFT JOIN workers w ON w.id = r.worker_id
         WHERE ${consentWhere} AND ${COMMUNITY_VERIFIED_MODEL} AND json_extract(w.hardware_json, '$.platform') IS NOT NULL
         GROUP BY value
         HAVING COUNT(DISTINCT r.user_id) >= ${communityMinContributors()}`
      )
      .all(callerId) as { value: string; contributor_count: number }[];

    const gpuModels = db
      .prepare(
        `SELECT json_extract(w.hardware_json, '$.gpu[0].model') AS value, COUNT(DISTINCT r.user_id) AS contributor_count
         FROM runs r JOIN users u ON u.id = r.user_id JOIN models m ON m.id = r.model_id LEFT JOIN workers w ON w.id = r.worker_id
         WHERE ${consentWhere} AND ${COMMUNITY_VERIFIED_MODEL} AND json_extract(w.hardware_json, '$.gpu[0].model') IS NOT NULL
         GROUP BY value
         HAVING COUNT(DISTINCT r.user_id) >= ${communityMinContributors()}`
      )
      .all(callerId) as { value: string; contributor_count: number }[];

    return {
      models: models.map((m) => ({ modelId: m.model_id, value: m.filename ?? m.model_id, contributorCount: m.contributor_count })),
      backends: labelledFacets(backends),
      platforms: labelledFacets(platforms),
      gpuModels: labelledFacets(gpuModels),
    };
  },
};
