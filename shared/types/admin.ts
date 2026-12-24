// What the admin site shows.

// Multi-user Stage 5 (MULTIUSER_PLAN.md §5.1) -- the admin surface's own
// wire shapes, reachable only from the admin origin (supervise.*) by a
// superadmin-listed identity. Deliberately separate from the main app's
// Test/Worker types rather than reusing them with optional fields bolted on:
// this is cross-tenant data (every user's tests, not the caller's own), and a
// shared shape would risk a field meant only for admin eyes (userDisplayName,
// workerDisplayName) leaking into a response type the main app also uses.
export interface AdminStats {
  // Unique accounts -- one row per provider-independent user (schema.sql's
  // users table), so the row count IS the distinct-user count.
  users: number;
  // Unique machine configurations ever connected -- one row per machine_id,
  // excluding enrolments that never heartbeated even once.
  machines: number;
  // Unique models ACTUALLY TESTED -- distinct models referenced by at least
  // one run, NOT the full registered-models list (a downloaded-but-never-run
  // model must not inflate this).
  modelsTested: number;
  // Unique quant variants among ONLY the tested models above -- metadata.quant
  // where present, else parsed off the model filename (same pattern as
  // server/src/hf.ts's parseQuant / client/src/modelGrouping.ts's extractQuant).
  quants: number;
  // Individual sweep tests that reached a FINAL outcome (done/failed/
  // failed_oom/cancelled) -- pre-created-but-still-'queued'/in-flight items
  // must not count as performed yet. Includes partial runs' items per the
  // "at least partially completed" reading.
  tests: number;
  // Individual physical executions (items x repeats), not run/job rows --
  // matches client/src/pages/Dashboard.tsx's own "Total runs" vocabulary
  // ("runs" means repeats (-r), not sweep combinations or job rows).
  runs: number;
}

export interface AdminTestSummary {
  id: string;
  userId: string | null;
  userDisplayName: string | null;
  workerId: string | null;
  workerDisplayName: string | null;
  modelId: string;
  modelFilename: string | null;
  llamaCppBackend: string;
  status: string;
  error: string | null;
  startedAt: number;
  completedAt: number | null;
  itemsTotal: number;
  itemsDone: number;
  itemsFailed: number;
}

// GET /api/admin/runs's own filter querystring -- every field optional,
// unset means "don't filter on this."
export interface AdminTestFilters {
  userId?: string;
  workerId?: string;
  backend?: string;
  status?: string;
}

// GET /api/admin/users
export interface AdminUserSummary {
  id: string;
  displayName: string | null;
  avatarUrl: string | null;
  createdAt: number;
  lastLoginAt: number | null;
}

export interface BetaAllowlistEntry {
  id: string;
  provider: string;
  providerUserId: string | null;
  providerLogin: string | null;
  note: string | null;
  createdAt: number;
  claimedAt: number | null;
}

export interface BetaAccessRequest {
  id: string;
  provider: string;
  providerUserId: string;
  providerLogin: string | null;
  avatarUrl: string | null;
  firstSeenAt: number;
  lastSeenAt: number;
  attempts: number;
}

export type EmailSubscriberStatus = "pending" | "confirmed" | "unsubscribed";

export interface EmailSubscriberSummary {
  id: string;
  email: string;
  status: EmailSubscriberStatus;
  source: string | null;
  createdAt: number;
  confirmedAt: number | null;
  unsubscribedAt: number | null;
}

export interface AdminSubscribersResponse {
  counts: { confirmed: number; pending: number; unsubscribed: number };
  subscribers: EmailSubscriberSummary[];
}
