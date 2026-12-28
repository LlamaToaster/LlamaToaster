import { v4 as uuid } from "uuid";
import { getDb } from "./migrate.js";
import type {
  BetaAccessRequest,
  BetaAllowlistEntry,
  EmailSubscriberStatus,
  EmailSubscriberSummary,
} from "../../../../shared/types.js";

interface AllowlistRow {
  id: string;
  provider: string;
  provider_user_id: string | null;
  provider_login: string | null;
  note: string | null;
  created_at: number;
  claimed_at: number | null;
}

function mapAllowlistRow(row: AllowlistRow): BetaAllowlistEntry {
  return {
    id: row.id,
    provider: row.provider,
    providerUserId: row.provider_user_id,
    providerLogin: row.provider_login,
    note: row.note,
    createdAt: row.created_at,
    claimedAt: row.claimed_at,
  };
}

function normalizeLogin(login: string | null | undefined): string | null {
  if (!login) return null;
  const cleaned = login.trim().replace(/^@+/, "").toLowerCase();
  return cleaned || null;
}

function normalizeProviderUserId(id: string | null | undefined): string | null {
  if (!id) return null;
  const cleaned = id.trim();
  return cleaned || null;
}

export const allowlistRepo = {
  list(): BetaAllowlistEntry[] {
    const rows = getDb()
      .prepare(
        `SELECT id, provider, provider_user_id, provider_login, note, created_at, claimed_at
         FROM beta_allowlist
         ORDER BY created_at DESC`
      )
      .all() as AllowlistRow[];
    return rows.map(mapAllowlistRow);
  },

  add(input: {
    provider?: string;
    providerUserId?: string | null;
    providerLogin?: string | null;
    note?: string | null;
  }): BetaAllowlistEntry {
    const provider = (input.provider ?? "github").trim().toLowerCase() || "github";
    const providerUserId = normalizeProviderUserId(input.providerUserId);
    const providerLogin = normalizeLogin(input.providerLogin);
    const note = input.note?.trim() || null;

    if (!providerUserId && !providerLogin) {
      throw new Error("providerUserId or providerLogin is required");
    }

    const db = getDb();
    // Return existing row (updating note if supplied) rather than throwing a raw
    // UNIQUE error when the operator adds someone who is already listed.
    const existing = (
      providerUserId
        ? db
            .prepare(
              `SELECT id, provider, provider_user_id, provider_login, note, created_at, claimed_at
               FROM beta_allowlist
               WHERE provider = ? AND provider_user_id = ?`
            )
            .get(provider, providerUserId)
        : db
            .prepare(
              `SELECT id, provider, provider_user_id, provider_login, note, created_at, claimed_at
               FROM beta_allowlist
               WHERE provider = ? AND LOWER(provider_login) = LOWER(?)`
            )
            .get(provider, providerLogin)
    ) as AllowlistRow | undefined;

    if (existing) {
      const nextNote = note ?? existing.note;
      const nextUid = existing.provider_user_id ?? providerUserId;
      const nextLogin = existing.provider_login ?? providerLogin;
      db.prepare(
        `UPDATE beta_allowlist
         SET provider_user_id = ?, provider_login = ?, note = ?
         WHERE id = ?`
      ).run(nextUid, nextLogin, nextNote, existing.id);
      const updated = db
        .prepare(
          `SELECT id, provider, provider_user_id, provider_login, note, created_at, claimed_at
           FROM beta_allowlist WHERE id = ?`
        )
        .get(existing.id) as AllowlistRow;
      return mapAllowlistRow(updated);
    }

    const id = uuid();
    const now = Date.now();
    db.prepare(
      `INSERT INTO beta_allowlist (id, provider, provider_user_id, provider_login, note, created_at, claimed_at)
       VALUES (?, ?, ?, ?, ?, ?, NULL)`
    ).run(id, provider, providerUserId, providerLogin, note, now);

    // Clear any matching pending access request once the account is approved.
    if (providerUserId) {
      db.prepare(`DELETE FROM beta_access_requests WHERE provider = ? AND provider_user_id = ?`).run(
        provider,
        providerUserId
      );
    } else if (providerLogin) {
      db.prepare(`DELETE FROM beta_access_requests WHERE provider = ? AND LOWER(provider_login) = LOWER(?)`).run(
        provider,
        providerLogin
      );
    }

    return {
      id,
      provider,
      providerUserId,
      providerLogin,
      note,
      createdAt: now,
      claimedAt: null,
    };
  },

  remove(id: string): boolean {
    const res = getDb().prepare(`DELETE FROM beta_allowlist WHERE id = ?`).run(id);
    return res.changes > 0;
  },

  removeByIdentifier(provider: string, identifier: string): boolean {
    const cleaned = identifier.trim().replace(/^@+/, "");
    if (!cleaned) return false;
    const db = getDb();
    const res = db
      .prepare(
        `DELETE FROM beta_allowlist
         WHERE id = ?
            OR (provider = ? AND provider_user_id = ?)
            OR (provider = ? AND LOWER(provider_login) = LOWER(?))`
      )
      .run(cleaned, provider, cleaned, provider, cleaned);
    return res.changes > 0;
  },

  // Read-only check for an account that already signed in: by its immutable id
  // only. An unclaimed login invite doesn't count until checkAndClaim binds it.
  isApproved(provider: string, providerUserId: string): boolean {
    return (
      getDb()
        .prepare(`SELECT 1 FROM beta_allowlist WHERE provider = ? AND provider_user_id = ?`)
        .get(provider, providerUserId) !== undefined
    );
  },

  // Atomically verifies whether (provider, providerUserId, providerLogin) is on
  // the beta allowlist. If matched by an unclaimed login invite (provider_user_id
  // IS NULL), binds provider_user_id immediately so future logins match the
  // immutable numeric ID and a GitHub username rename can never hijack the slot.
  checkAndClaim(provider: string, providerUserId: string, providerLogin: string | null): boolean {
    const db = getDb();
    const now = Date.now();
    const normalizedLogin = normalizeLogin(providerLogin);

    const tx = db.transaction((): boolean => {
      const byUid = db
        .prepare(
          `SELECT id, provider_login, claimed_at
           FROM beta_allowlist
           WHERE provider = ? AND provider_user_id = ?`
        )
        .get(provider, providerUserId) as
        { id: string; provider_login: string | null; claimed_at: number | null } | undefined;

      if (byUid) {
        db.prepare(
          `UPDATE beta_allowlist
           SET provider_login = COALESCE(?, provider_login),
               claimed_at = COALESCE(claimed_at, ?)
           WHERE id = ?`
        ).run(normalizedLogin, now, byUid.id);
        return true;
      }

      if (!normalizedLogin) return false;

      // Only match an UNCLAIMED login invite (provider_user_id IS NULL). If an
      // invite with that login was already claimed by a different numeric ID,
      // another account that later took over the same GitHub handle is rejected.
      const byLogin = db
        .prepare(
          `SELECT id
           FROM beta_allowlist
           WHERE provider = ? AND LOWER(provider_login) = LOWER(?) AND provider_user_id IS NULL`
        )
        .get(provider, normalizedLogin) as { id: string } | undefined;

      if (!byLogin) return false;

      db.prepare(
        `UPDATE beta_allowlist
         SET provider_user_id = ?, claimed_at = ?
         WHERE id = ?`
      ).run(providerUserId, now, byLogin.id);
      return true;
    });

    return tx();
  },
};

export const MAX_BETA_ACCESS_REQUESTS = 5_000;

interface AccessRequestRow {
  id: string;
  provider: string;
  provider_user_id: string;
  provider_login: string | null;
  avatar_url: string | null;
  first_seen_at: number;
  last_seen_at: number;
  attempts: number;
}

function mapAccessRequestRow(row: AccessRequestRow): BetaAccessRequest {
  return {
    id: row.id,
    provider: row.provider,
    providerUserId: row.provider_user_id,
    providerLogin: row.provider_login,
    avatarUrl: row.avatar_url,
    firstSeenAt: row.first_seen_at,
    lastSeenAt: row.last_seen_at,
    attempts: row.attempts,
  };
}

export const accessRequestRepo = {
  recordAttempt(input: {
    provider: string;
    providerUserId: string;
    providerLogin: string | null;
    avatarUrl: string | null;
  }): void {
    const db = getDb();
    const now = Date.now();
    const provider = input.provider.trim().toLowerCase() || "github";
    const providerUserId = input.providerUserId.trim();
    const providerLogin = normalizeLogin(input.providerLogin);
    if (!providerUserId) return;

    const existing = db
      .prepare(`SELECT id FROM beta_access_requests WHERE provider = ? AND provider_user_id = ?`)
      .get(provider, providerUserId) as { id: string } | undefined;

    if (existing) {
      db.prepare(
        `UPDATE beta_access_requests
         SET provider_login = COALESCE(?, provider_login),
             avatar_url = COALESCE(?, avatar_url),
             last_seen_at = ?,
             attempts = attempts + 1
         WHERE id = ?`
      ).run(providerLogin, input.avatarUrl, now, existing.id);
      return;
    }

    const total = (db.prepare(`SELECT COUNT(*) AS c FROM beta_access_requests`).get() as { c: number }).c;
    if (total >= MAX_BETA_ACCESS_REQUESTS) return;

    db.prepare(
      `INSERT INTO beta_access_requests
         (id, provider, provider_user_id, provider_login, avatar_url, first_seen_at, last_seen_at, attempts)
       VALUES (?, ?, ?, ?, ?, ?, ?, 1)`
    ).run(uuid(), provider, providerUserId, providerLogin, input.avatarUrl, now, now);
  },

  list(limit = 200): BetaAccessRequest[] {
    const rows = getDb()
      .prepare(
        `SELECT id, provider, provider_user_id, provider_login, avatar_url, first_seen_at, last_seen_at, attempts
         FROM beta_access_requests
         ORDER BY last_seen_at DESC
         LIMIT ?`
      )
      .all(limit) as AccessRequestRow[];
    return rows.map(mapAccessRequestRow);
  },

  approve(idOrIdentifier: string, note?: string | null): BetaAllowlistEntry | null {
    const db = getDb();
    const cleaned = idOrIdentifier.trim().replace(/^@+/, "");
    if (!cleaned) return null;

    const row = db
      .prepare(
        `SELECT id, provider, provider_user_id, provider_login, avatar_url, first_seen_at, last_seen_at, attempts
         FROM beta_access_requests
         WHERE id = ? OR provider_user_id = ? OR LOWER(provider_login) = LOWER(?)
         LIMIT 1`
      )
      .get(cleaned, cleaned, cleaned) as AccessRequestRow | undefined;

    if (!row) return null;

    const entry = allowlistRepo.add({
      provider: row.provider,
      providerUserId: row.provider_user_id,
      providerLogin: row.provider_login,
      note: note?.trim() || "approved from request",
    });
    db.prepare(`DELETE FROM beta_access_requests WHERE id = ?`).run(row.id);
    return entry;
  },

  dismiss(id: string): boolean {
    const res = getDb().prepare(`DELETE FROM beta_access_requests WHERE id = ?`).run(id);
    return res.changes > 0;
  },
};

interface SubscriberRow {
  id: string;
  email: string;
  status: EmailSubscriberStatus;
  source: string | null;
  confirm_token_hash: string | null;
  confirm_expires_at: number | null;
  last_sent_at: number | null;
  unsubscribe_token_hash: string;
  created_at: number;
  confirmed_at: number | null;
  unsubscribed_at: number | null;
}

function mapSubscriberRow(row: SubscriberRow): EmailSubscriberSummary {
  return {
    id: row.id,
    email: row.email,
    status: row.status,
    source: row.source,
    createdAt: row.created_at,
    confirmedAt: row.confirmed_at,
    unsubscribedAt: row.unsubscribed_at,
  };
}

// Minimum wait between confirmation emails to the same pending address, so an
// automated retry loop cannot flood one victim's inbox even across rotating IPs.
export const RESEND_COOLDOWN_MS = 5 * 60 * 1000;

export const subscriberRepo = {
  upsertPending(input: {
    email: string;
    source: string | null;
    confirmTokenHash: string;
    confirmExpiresAt: number;
    unsubscribeTokenHash: string;
    now?: number;
  }): { action: "send" | "throttled" | "already_confirmed" } {
    const db = getDb();
    const now = input.now ?? Date.now();
    const email = input.email.trim().toLowerCase();

    const existing = db.prepare(`SELECT * FROM email_subscribers WHERE email = ?`).get(email) as
      SubscriberRow | undefined;

    if (existing) {
      if (existing.status === "confirmed") {
        return { action: "already_confirmed" };
      }
      if (
        existing.status === "pending" &&
        existing.last_sent_at != null &&
        now - existing.last_sent_at < RESEND_COOLDOWN_MS
      ) {
        return { action: "throttled" };
      }
      db.prepare(
        `UPDATE email_subscribers
         SET status = 'pending',
             source = COALESCE(?, source),
             confirm_token_hash = ?,
             confirm_expires_at = ?,
             last_sent_at = ?,
             unsubscribe_token_hash = ?,
             unsubscribed_at = NULL
         WHERE id = ?`
      ).run(input.source, input.confirmTokenHash, input.confirmExpiresAt, now, input.unsubscribeTokenHash, existing.id);
      return { action: "send" };
    }

    db.prepare(
      `INSERT INTO email_subscribers
         (id, email, status, source, confirm_token_hash, confirm_expires_at, last_sent_at, unsubscribe_token_hash, created_at)
       VALUES (?, ?, 'pending', ?, ?, ?, ?, ?, ?)`
    ).run(
      uuid(),
      email,
      input.source,
      input.confirmTokenHash,
      input.confirmExpiresAt,
      now,
      input.unsubscribeTokenHash,
      now
    );
    return { action: "send" };
  },

  // Lifts the resend cooldown when the email was not sent, so that the next try
  // sends again instead of claiming one is on its way. Matching on the token
  // leaves a newer attempt for the same address alone.
  markSendFailed(confirmTokenHash: string): void {
    getDb()
      .prepare(`UPDATE email_subscribers SET last_sent_at = NULL WHERE confirm_token_hash = ?`)
      .run(confirmTokenHash);
  },

  confirmByTokenHash(
    tokenHash: string,
    now = Date.now()
  ): { ok: true; email: string } | { ok: false; reason: "invalid" | "expired" } {
    const db = getDb();
    const row = db
      .prepare(`SELECT id, email, status, confirm_expires_at FROM email_subscribers WHERE confirm_token_hash = ?`)
      .get(tokenHash) as
      { id: string; email: string; status: EmailSubscriberStatus; confirm_expires_at: number | null } | undefined;

    if (!row) return { ok: false, reason: "invalid" };
    if (row.confirm_expires_at != null && row.confirm_expires_at < now) {
      return { ok: false, reason: "expired" };
    }

    db.prepare(
      `UPDATE email_subscribers
       SET status = 'confirmed',
           confirmed_at = COALESCE(confirmed_at, ?),
           unsubscribed_at = NULL,
           confirm_token_hash = NULL,
           confirm_expires_at = NULL
       WHERE id = ?`
    ).run(now, row.id);
    return { ok: true, email: row.email };
  },

  unsubscribeByTokenHash(tokenHash: string, now = Date.now()): { ok: true; email: string } | { ok: false } {
    const db = getDb();
    const row = db
      .prepare(`SELECT id, email FROM email_subscribers WHERE unsubscribe_token_hash = ?`)
      .get(tokenHash) as { id: string; email: string } | undefined;
    if (!row) return { ok: false };
    db.prepare(
      `UPDATE email_subscribers
       SET status = 'unsubscribed',
           unsubscribed_at = ?,
           confirm_token_hash = NULL,
           confirm_expires_at = NULL
       WHERE id = ?`
    ).run(now, row.id);
    return { ok: true, email: row.email };
  },

  list(limit = 500): EmailSubscriberSummary[] {
    const rows = getDb()
      .prepare(
        `SELECT id, email, status, source, confirm_token_hash, confirm_expires_at,
                last_sent_at, unsubscribe_token_hash, created_at, confirmed_at, unsubscribed_at
         FROM email_subscribers
         ORDER BY created_at DESC
         LIMIT ?`
      )
      .all(limit) as SubscriberRow[];
    return rows.map(mapSubscriberRow);
  },

  counts(): { confirmed: number; pending: number; unsubscribed: number } {
    const rows = getDb().prepare(`SELECT status, COUNT(*) AS c FROM email_subscribers GROUP BY status`).all() as {
      status: EmailSubscriberStatus;
      c: number;
    }[];
    const counts = { confirmed: 0, pending: 0, unsubscribed: 0 };
    for (const r of rows) {
      if (r.status in counts) counts[r.status] = r.c;
    }
    return counts;
  },

  listConfirmedEmails(): string[] {
    const rows = getDb()
      .prepare(`SELECT email FROM email_subscribers WHERE status = 'confirmed' ORDER BY confirmed_at ASC`)
      .all() as { email: string }[];
    return rows.map((r) => r.email);
  },
};
