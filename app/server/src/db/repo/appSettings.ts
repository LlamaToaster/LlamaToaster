// Operator-controlled settings.

import { allowlistOnlyDefault } from "../../auth-config.js";
import { getDb } from "../migrate.js";
import {
  type AppSettings,
  isValidProbeMaxLoads,
  isVramDiscrepancyPolicy,
  type VramDiscrepancyPolicy,
} from "../../../../../shared/types.js";
import { type BreadMarkStyle, DEFAULT_BREAD_MARK_STYLE, isBreadMarkStyle } from "../../../../../shared/breadMarks.js";

// appSettingsRepo.get()'s default when no admin override has ever been
// stored -- see that repo method's own comment for why this is a literal
// rather than an import from shared/probeLadder.ts's own PROBE_MAX_LOADS.
const DEFAULT_PROBE_MAX_LOADS = 40;

// A hand-edited or stale meta row degrades to the shipped style, never a broken mark.
function readBreadMarkStyle(raw: string | undefined): BreadMarkStyle {
  if (raw === undefined) return { ...DEFAULT_BREAD_MARK_STYLE };
  try {
    const parsed: unknown = JSON.parse(raw);
    return isBreadMarkStyle(parsed) ? parsed : { ...DEFAULT_BREAD_MARK_STYLE };
  } catch {
    return { ...DEFAULT_BREAD_MARK_STYLE };
  }
}

// Operator-controlled feature gates -- see shared/types.ts's AppSettings
// doc comment for what each field does. Backed by the `meta` key-value
// table (schema.sql) rather than a dedicated table: a handful of
// single-row/small-key-count settings, and `meta` already exists for
// exactly this kind of thing.
//
// 24 kept as a literal here (not imported from shared/probeLadder.ts's own
// PROBE_MAX_LOADS) so this documented meta-table default never silently
// drifts if that module's own default is ever tuned for a reason unrelated
// to "what should the admin-configurable cap start at" -- the two are
// meant to agree, but this is the value that actually ships as the
// default, deliberately independent of the ladder module's internals.
export const appSettingsRepo = {
  // The closed-beta gate runs on every authenticated request; it needs this
  // one flag, not the eight reads get() does.
  registrationAllowlistOnly(): boolean {
    const raw = (getDb().prepare(`SELECT value FROM meta WHERE key = 'registration_allowlist_only'`).get() as { value: string } | undefined)?.value;
    return raw !== undefined ? raw === "1" : allowlistOnlyDefault();
  },

  get(): AppSettings {
    const db = getDb();
    const read = (key: string): string | undefined =>
      (db.prepare(`SELECT value FROM meta WHERE key = ?`).get(key) as { value: string } | undefined)?.value;
    const rawPolicy = read("worker_vram_discrepancy_policy");
    const rawProbeMaxLoads = read("probe_max_loads");
    const parsedProbeMaxLoads = rawProbeMaxLoads === undefined ? NaN : Number(rawProbeMaxLoads);
    const rawAllowlistOnly = read("registration_allowlist_only");
    const registrationAllowlistOnly =
      rawAllowlistOnly !== undefined ? rawAllowlistOnly === "1" : allowlistOnlyDefault();
    return {
      communitySharingAllowed: read("community_sharing_allowed") === "1",
      communityUserChoiceAllowed: read("community_user_choice_allowed") !== "0",
      accountDeletionAllowed: read("account_deletion_allowed") !== "0",
      workerVramDiscrepancyPolicy: isVramDiscrepancyPolicy(rawPolicy)
        ? rawPolicy
        : "warn", // documented default -- the shipped v1 record-with-warning behavior
      probeMaxLoads: isValidProbeMaxLoads(parsedProbeMaxLoads)
        ? parsedProbeMaxLoads
        : DEFAULT_PROBE_MAX_LOADS, // documented default -- see that const's own comment
      breadMarksEnabled: read("bread_marks_enabled") !== "0",
      breadMarkStyle: readBreadMarkStyle(read("bread_mark_style")),
      registrationAllowlistOnly,
    };
  },

  setBreadMarksEnabled(enabled: boolean): AppSettings {
    getDb()
      .prepare(
        `INSERT INTO meta (key, value) VALUES ('bread_marks_enabled', ?)
         ON CONFLICT(key) DO UPDATE SET value = excluded.value`
      )
      .run(enabled ? "1" : "0");
    return appSettingsRepo.get();
  },

  // Callers validate with isBreadMarkStyle first; a bad value throws here.
  setBreadMarkStyle(style: BreadMarkStyle): AppSettings {
    if (!isBreadMarkStyle(style)) throw new Error("not a bread mark style");
    const clean: BreadMarkStyle = {
      golden: style.golden,
      darkFix: style.darkFix,
      step: style.step,
      falloff: style.falloff,
      direction: style.direction,
    };
    getDb()
      .prepare(
        `INSERT INTO meta (key, value) VALUES ('bread_mark_style', ?)
         ON CONFLICT(key) DO UPDATE SET value = excluded.value`
      )
      .run(JSON.stringify(clean));
    return appSettingsRepo.get();
  },

  // Single-field convenience for callers that only need the live cap (e.g.
  // measurements.ts's per-request validateProbeAttempts) without paying for
  // the other meta-table reads get() does on every call.
  getProbeMaxLoads(): number {
    return appSettingsRepo.get().probeMaxLoads;
  },

  setCommunitySharingAllowed(allowed: boolean): AppSettings {
    getDb()
      .prepare(
        `INSERT INTO meta (key, value) VALUES ('community_sharing_allowed', ?)
         ON CONFLICT(key) DO UPDATE SET value = excluded.value`
      )
      .run(allowed ? "1" : "0");
    return appSettingsRepo.get();
  },

  setCommunityUserChoiceAllowed(allowed: boolean): AppSettings {
    getDb()
      .prepare(
        `INSERT INTO meta (key, value) VALUES ('community_user_choice_allowed', ?)
         ON CONFLICT(key) DO UPDATE SET value = excluded.value`
      )
      .run(allowed ? "1" : "0");
    return appSettingsRepo.get();
  },

  setAccountDeletionAllowed(allowed: boolean): AppSettings {
    getDb()
      .prepare(
        `INSERT INTO meta (key, value) VALUES ('account_deletion_allowed', ?)
         ON CONFLICT(key) DO UPDATE SET value = excluded.value`
      )
      .run(allowed ? "1" : "0");
    return appSettingsRepo.get();
  },

  setWorkerVramDiscrepancyPolicy(policy: VramDiscrepancyPolicy): AppSettings {
    getDb()
      .prepare(
        `INSERT INTO meta (key, value) VALUES ('worker_vram_discrepancy_policy', ?)
         ON CONFLICT(key) DO UPDATE SET value = excluded.value`
      )
      .run(policy);
    return appSettingsRepo.get();
  },

  // Callers validate with isValidProbeMaxLoads before reaching here (same
  // division of labor as the other setters above) -- this throws rather
  // than silently clamping so a bug upstream surfaces immediately instead
  // of quietly storing a wrong-but-in-range number.
  setProbeMaxLoads(value: number): AppSettings {
    if (!isValidProbeMaxLoads(value)) {
      throw new Error(`probeMaxLoads must be an integer in [1, 200], got ${value}`);
    }
    getDb()
      .prepare(
        `INSERT INTO meta (key, value) VALUES ('probe_max_loads', ?)
         ON CONFLICT(key) DO UPDATE SET value = excluded.value`
      )
      .run(String(value));
    return appSettingsRepo.get();
  },

  setRegistrationAllowlistOnly(enabled: boolean): AppSettings {
    getDb()
      .prepare(
        `INSERT INTO meta (key, value) VALUES ('registration_allowlist_only', ?)
         ON CONFLICT(key) DO UPDATE SET value = excluded.value`
      )
      .run(enabled ? "1" : "0");
    return appSettingsRepo.get();
  },
};
