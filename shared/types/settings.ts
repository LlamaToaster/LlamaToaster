// Operator-controlled settings.

// Operator-controlled toggles, set from the admin/supervise dashboard (see
// routes/admin.ts's GET/POST /api/admin/settings) and stored in the `meta`
// key-value table (app/server/src/db/schema.sql) rather than a dedicated table.
// Absent key reads as the documented default on each field below (repo.ts's
// appSettingsRepo.get()).
// How a worker's own post-run VRAM-discrepancy detection (finalizeSweepItemResult's
// claimed-vs-actual offload check) translates into item outcomes:
//   warn                 -- record results normally, attach the warning (original behavior)
//   retry_once_then_fail -- re-run the item once (heals transient VRAM contention);
//                           a reproduced discrepancy marks the item failed, and the
//                           run-scoped persistent memo makes later items fail
//                           immediately instead of each paying their own retry
//   fail                 -- never record discrepancy results; mark the item failed
// Only the unambiguous signature triggers the hard actions: llama.cpp's own
// post-allocation buffer report contradicting the claim with ~0 bytes on the
// GPU buffer (~0 layers actually resident). Softer shortfalls (partial
// residency, or VRAM-sample-based detections without a buffer report) always
// stay at warn level regardless of policy -- too estimate-noisy to fail a run over.
export type VramDiscrepancyPolicy = "warn" | "retry_once_then_fail" | "fail";

// Single whitelist for every boundary that accepts one of these from the
// outside -- the admin settings POST, the meta-table read (a hand-edited DB
// row must degrade to the documented default, not poison heartbeats), and
// the worker's heartbeat ingestion.
export function isVramDiscrepancyPolicy(value: unknown): value is VramDiscrepancyPolicy {
  return value === "warn" || value === "retry_once_then_fail" || value === "fail";
}

// Single validity check for every boundary that accepts a probeMaxLoads
// value from the outside -- the admin settings POST, the meta-table read (a
// hand-edited DB row must degrade to the documented default, not poison a
// probe run), and the worker's heartbeat ingestion. Upper bound (200) is
// deliberately generous above the shipped default (24): high enough that no
// realistic ladder search ever hits it, low enough that a fat-fingered
// six-figure value on the admin dashboard can't turn one probe into an
// effectively unbounded sequence of real model loads (each one is a
// multi-second llama-server spawn).
export function isValidProbeMaxLoads(value: unknown): value is number {
  return typeof value === "number" && Number.isInteger(value) && value >= 1 && value <= 200;
}

export interface AppSettings {
  // Master switch for the whole community-benchmark feature -- default false
  // (nothing shared yet on a fresh deployment). When off, the AI assistant's
  // community tools (routes/ai.ts) refuse to run, and Settings hides the
  // whole "Community benchmark data" section entirely (not merely greys it
  // out -- see communityUserChoiceAllowed below for what governs the toggle
  // inside that section). Also enforced server-side
  // (POST /api/auth/share-benchmarks) so a direct API call can't bypass it.
  communitySharingAllowed: boolean;
  // Whether a user who opted out may opt back in -- default true. Each user's
  // own flag (users.share_benchmarks, schema.sql) defaults to on, and turning
  // it OFF is always possible while communitySharingAllowed is on: the sign-in
  // page promises that. Off here only blocks turning it back ON, in Settings
  // and server-side (POST /api/auth/share-benchmarks). Community aggregate
  // queries never consult this field. Only meaningful while
  // communitySharingAllowed is also on; the admin dashboard greys this toggle
  // out otherwise.
  communityUserChoiceAllowed: boolean;
  // Whether the self-service "delete my account" flow is exposed at all --
  // default true (matches the shipped v1 behavior). When false, Settings
  // hides the whole Danger zone section, and DELETE /api/auth/account
  // refuses server-side too.
  accountDeletionAllowed: boolean;
  // What workers do when a benchmark claims full GPU offload but provably
  // ran from system RAM -- default "warn" (record anyway with the warning,
  // the shipped v1 behavior). Set from the supervise dashboard; reaches
  // workers via HeartbeatResponse.app_settings.
  workerVramDiscrepancyPolicy: VramDiscrepancyPolicy;
  // Hard cap on how many real model loads a single N2 probe run may perform
  // (shared/probeLadder.ts's own PROBE_MAX_LOADS is the ladder's built-in
  // default of this same number) -- default 24. Set from the supervise
  // dashboard; reaches workers via HeartbeatResponse.app_settings and is
  // passed as nextLadderRung's `maxLoads` override, and is independently
  // enforced server-side when a worker reports probe attempts
  // (routes/measurements.ts's validateProbeAttempts) so a misbehaving or
  // stale worker can never report more loads than the current setting
  // allows.
  probeMaxLoads: number;
  // Whether the Models page draws "Will it fit?" answers as bread marks
  // (shared/breadMarks.ts) instead of the older check marks -- default true.
  breadMarksEnabled: boolean;
  // How the bread marks are drawn -- default DEFAULT_BREAD_MARK_STYLE. Set on
  // the admin console's Bread marks page.
  breadMarkStyle: import("../breadMarks.js").BreadMarkStyle;
  // Closed-beta sign-in gate: when true, only SUPERADMIN_IDENTITIES and
  // accounts listed in `beta_allowlist` can sign in to /app via OAuth.
  registrationAllowlistOnly: boolean;
}
