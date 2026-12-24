// Browser and worker sessions.

import { v4 as uuid } from "uuid";
import { getDb } from "../migrate.js";
import { generateRefreshToken, generateSessionId, hashToken } from "../../session.js";

interface SessionRow {
  id: string;
  user_id: string;
  token_hash: string;
  refresh_hash: string | null;
  prev_refresh_hash: string | null;
  rotated_at: number | null;
  expires_at: number;
  is_worker: number;
  worker_id: string | null;
  label: string | null;
  last_seen_at: number | null;
  created_at: number;
}

// Server-internal session shape (camelCase) -- the wire-facing SessionInfo
// (shared/types.ts) is a narrower, non-sensitive subset of this returned
// only by GET /api/sessions.
export interface SessionRecord {
  id: string;
  userId: string;
  expiresAt: number;
  // When the current refresh token replaced the previous one.
  rotatedAt: number | null;
  isWorker: boolean;
  workerId: string | null;
  label: string | null;
  lastSeenAt: number | null;
  createdAt: number;
}

function mapSession(row: SessionRow): SessionRecord {
  return {
    id: row.id,
    userId: row.user_id,
    expiresAt: row.expires_at,
    rotatedAt: row.rotated_at,
    isWorker: row.is_worker === 1,
    workerId: row.worker_id,
    label: row.label,
    lastSeenAt: row.last_seen_at,
    createdAt: row.created_at,
  };
}

// --- Multi-user Stage 2: sessions (MULTIUSER_PLAN.md §2.2/§2.5) ---
export const sessionRepo = {
  // Returns the token/refresh ONCE -- the only place either value ever
  // exists outside the client; only their hashes are persisted.
  create(
    userId: string,
    opts: { isWorker?: boolean; workerId?: string; label?: string } = {}
  ): { token: string; refresh: string | null; expiresAt: number } {
    const token = generateSessionId();
    const refresh = opts.isWorker ? generateRefreshToken() : null;
    const now = Date.now();
    const expiresAt = now + (opts.isWorker ? 90 : 30) * 24 * 3600 * 1000;
    getDb()
      .prepare(
        `INSERT INTO sessions
           (id, user_id, token_hash, refresh_hash, expires_at, is_worker, worker_id, label, last_seen_at, created_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
      )
      .run(
        uuid(),
        userId,
        hashToken(token),
        refresh ? hashToken(refresh) : null,
        expiresAt,
        opts.isWorker ? 1 : 0,
        opts.workerId ?? null,
        opts.label ?? null,
        now,
        now
      );
    return { token, refresh, expiresAt };
  },

  getByTokenHash(hash: string): SessionRecord | undefined {
    const row = getDb().prepare(`SELECT * FROM sessions WHERE token_hash = ?`).get(hash) as SessionRow | undefined;
    return row ? mapSession(row) : undefined;
  },

  getByRefreshHash(hash: string): SessionRecord | undefined {
    const row = getDb().prepare(`SELECT * FROM sessions WHERE refresh_hash = ?`).get(hash) as SessionRow | undefined;
    return row ? mapSession(row) : undefined;
  },

  // Replay detection (§2.5): a presented refresh token matching a PREVIOUS
  // (already-rotated-away) one means it was captured and reused.
  getByPrevRefreshHash(hash: string): SessionRecord | undefined {
    const row = getDb().prepare(`SELECT * FROM sessions WHERE prev_refresh_hash = ?`).get(hash) as
      | SessionRow
      | undefined;
    return row ? mapSession(row) : undefined;
  },

  // sessions.id is STABLE across rotation -- callers that stored it
  // earlier (e.g. workers.session_id, Stage 3) are never orphaned by a
  // later refresh, unlike rotating the primary key itself would.
  rotate(sessionId: string): { token: string; refresh: string; expiresAt: number } {
    const database = getDb();
    const current = database.prepare(`SELECT refresh_hash FROM sessions WHERE id = ?`).get(sessionId) as
      | { refresh_hash: string | null }
      | undefined;
    const token = generateSessionId();
    const refresh = generateRefreshToken();
    const now = Date.now();
    const expiresAt = now + 90 * 24 * 3600 * 1000;
    database
      .prepare(
        `UPDATE sessions SET token_hash = ?, refresh_hash = ?, prev_refresh_hash = ?, rotated_at = ?, expires_at = ? WHERE id = ?`
      )
      .run(hashToken(token), hashToken(refresh), current?.refresh_hash ?? null, now, expiresAt, sessionId);
    return { token, refresh, expiresAt };
  },

  revokeById(id: string): void {
    getDb().prepare(`DELETE FROM sessions WHERE id = ?`).run(id);
  },

  // Settings -> "Sign out everywhere else" (§2.5) -- keeps the caller's own
  // current session alive.
  revokeAllExcept(userId: string, exceptSessionId: string): void {
    getDb().prepare(`DELETE FROM sessions WHERE user_id = ? AND id != ?`).run(userId, exceptSessionId);
  },

  // Multi-user Stage 3 (MULTIUSER_PLAN.md §3.4): called on re-enrolment
  // (POST /api/device/start against an already-known machine_id) so a
  // fresh enrolment never leaves an old worker session live alongside the
  // new one -- closes the exact hole v3.3 had (its own review finding D6).
  revokeWorkerSessions(workerId: string): void {
    getDb().prepare(`DELETE FROM sessions WHERE worker_id = ? AND is_worker = 1`).run(workerId);
  },

  listForUser(userId: string): SessionRecord[] {
    const rows = getDb()
      .prepare(`SELECT * FROM sessions WHERE user_id = ? ORDER BY created_at DESC`)
      .all(userId) as SessionRow[];
    return rows.map(mapSession);
  },

  // Reusable session (§2.8): returns the most recent non-expired,
  // non-worker session for a user if one exists, so the OAuth callback can
  // hand back the SAME cookie on every login instead of minting a new
  // session row per page refresh. Workers are excluded -- a worker session
  // is a different identity space (it authenticates via its own refresh
  // token, never via this cookie) and must never be reused as a browser
  // session. Returns undefined when there's nothing to reuse (first login
  // ever, every session expired, all sessions are worker sessions).
  getActiveBrowserSession(userId: string): SessionRecord | undefined {
    const row = getDb()
      .prepare(
        `SELECT * FROM sessions
          WHERE user_id = ? AND is_worker = 0 AND expires_at > ?
          ORDER BY last_seen_at DESC, created_at DESC
          LIMIT 1`
      )
      .get(userId, Date.now()) as SessionRow | undefined;
    return row ? mapSession(row) : undefined;
  },

  // Issues a fresh access token for an existing session row, keeping the
  // same id/created_at/refresh_hash (§2.8). The raw token is only ever
  // returned here and at create() time -- the DB stores only its hash, so
  // this is the only way to get a usable token for a row that already
  // exists. Used by the OAuth callback to reuse a session across logins
  // instead of minting a new row each time.
  regenerateToken(sessionId: string): { token: string; expiresAt: number } {
    const token = generateSessionId();
    const now = Date.now();
    const expiresAt = now + 30 * 24 * 3600 * 1000;
    getDb()
      .prepare(
        `UPDATE sessions SET token_hash = ?, expires_at = ?, last_seen_at = ? WHERE id = ?`
      )
      .run(hashToken(token), expiresAt, now, sessionId);
    return { token, expiresAt };
  },

  // Sliding expiry (§2.5): extends expires_at to now + the session's own
  // lifetime, throttled to at most one write per hour per session so an
  // active user's every request doesn't turn into a write.
  touch(session: SessionRecord): void {
    const now = Date.now();
    if (session.lastSeenAt && now - session.lastSeenAt < 3600_000) return;
    const expiresAt = now + (session.isWorker ? 90 : 30) * 24 * 3600 * 1000;
    getDb().prepare(`UPDATE sessions SET last_seen_at = ?, expires_at = ? WHERE id = ?`).run(now, expiresAt, session.id);
  },

  // §1.7's own maintenance-sweep spec: "expired-session pruning -- which
  // v3.3 never had, so sessions would grow forever despite having an
  // expires_at index." Called from reaper.ts's runMaintenanceSweep, same
  // interval as the job-lease reaper. Returns the deleted count purely for
  // logging -- callers don't otherwise need it.
  pruneExpired(): number {
    return getDb().prepare(`DELETE FROM sessions WHERE expires_at < ?`).run(Date.now()).changes;
  },

  createLinkIntent(state: string, userId: string, sessionId: string, expiresAt: number): void {
    getDb()
      .prepare(
        `INSERT INTO oauth_link_intents (state_hash, user_id, session_id, expires_at, created_at) VALUES (?, ?, ?, ?, ?)`
      )
      .run(hashToken(state), userId, sessionId, expiresAt, Date.now());
  },

  // Single use: consuming deletes the row whether or not it is still valid,
  // so a state can never carry a link intent twice. Null when there is no
  // intent for this state or it has expired.
  consumeLinkIntent(state: string): { userId: string; sessionId: string } | null {
    const row = getDb()
      .prepare(`DELETE FROM oauth_link_intents WHERE state_hash = ? RETURNING user_id, session_id, expires_at`)
      .get(hashToken(state)) as { user_id: string; session_id: string; expires_at: number } | undefined;
    if (!row || row.expires_at < Date.now()) return null;
    return { userId: row.user_id, sessionId: row.session_id };
  },

  pruneExpiredLinkIntents(): number {
    return getDb().prepare(`DELETE FROM oauth_link_intents WHERE expires_at < ?`).run(Date.now()).changes;
  },
};
