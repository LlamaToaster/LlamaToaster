// Accounts and their linked identities.

import { v4 as uuid } from "uuid";
import { getDb } from "../migrate.js";
import type { AuthUser } from "../../../../../shared/types.js";

interface UserRow {
  id: string;
  display_name: string | null;
  avatar_url: string | null;
  share_benchmarks: number;
  created_at: number;
  updated_at: number;
  last_login_at: number | null;
}

// Server-internal -- isSuperadmin is NOT a column,
// so a row alone can never populate it; every caller that needs a real
// AuthUser gets this back from getUser with isSuperadmin hardcoded false and
// is expected to override it with a `{ ...user, isSuperadmin }` spread (see
// app/server/src/auth-middleware.ts).
export type UserRecord = AuthUser & {
  shareBenchmarks: boolean;
  createdAt: number;
  updatedAt: number;
  lastLoginAt: number | null;
};

interface IdentityRow {
  id: string;
  user_id: string;
  provider: string;
  provider_user_id: string;
  provider_login: string | null;
  created_at: number;
}

export interface Identity {
  id: string;
  userId: string;
  provider: string;
  providerUserId: string;
  providerLogin: string | null;
  createdAt: number;
}

function mapUser(row: UserRow): UserRecord {
  return {
    id: row.id,
    displayName: row.display_name,
    avatarUrl: row.avatar_url,
    isSuperadmin: false, // always overridden by the caller -- see UserRecord's doc comment
    shareBenchmarks: row.share_benchmarks === 1,
    createdAt: row.created_at,
    updatedAt: row.updated_at,
    lastLoginAt: row.last_login_at,
  };
}

function mapIdentity(row: IdentityRow): Identity {
  return {
    id: row.id,
    userId: row.user_id,
    provider: row.provider,
    providerUserId: row.provider_user_id,
    providerLogin: row.provider_login,
    createdAt: row.created_at,
  };
}

// The owner of every machine approved on a server without logins
// (AUTH_ENABLED off). A worker session has to belong to a user
// (sessions.user_id), and without logins there is nobody to name, so these
// machines and their sessions go to this one fixed row. Every read in that
// mode ignores owners, so it never shows; once logins are on, a superadmin's
// login takes its machines over (claimLocalMachines below). Real ids are
// UUIDs, so this one can't collide with them.
export const LOCAL_OWNER_ID = "local";

// --- Users and their login identities ---
export const userRepo = {
  // Creates the LOCAL_OWNER_ID row the first time a machine is approved
  // without logins. Returns its id.
  ensureLocalOwner(): string {
    const now = Date.now();
    getDb()
      .prepare(`INSERT OR IGNORE INTO users (id, display_name, created_at, updated_at) VALUES (?, 'This server', ?, ?)`)
      .run(LOCAL_OWNER_ID, now, now);
    return LOCAL_OWNER_ID;
  },

  getUser(userId: string): UserRecord | undefined {
    const row = getDb().prepare(`SELECT * FROM users WHERE id = ?`).get(userId) as UserRow | undefined;
    return row ? mapUser(row) : undefined;
  },

  getIdentities(userId: string): Identity[] {
    const rows = getDb()
      .prepare(`SELECT * FROM identities WHERE user_id = ? ORDER BY created_at ASC`)
      .all(userId) as IdentityRow[];
    return rows.map(mapIdentity);
  },

  // Looked up before either upsertByIdentity or linkIdentity act -- lets
  // the CALLER (the OAuth callback route) decide what an existing link
  // means in context (a normal login vs. "this identity is already
  // somebody else's account, reject the link",
  // since naive auto-merge is unsafe) rather than baking that policy
  // into the data layer.
  findByIdentity(provider: string, providerUserId: string): UserRecord | undefined {
    const row = getDb()
      .prepare(
        `SELECT users.* FROM users
         JOIN identities ON identities.user_id = users.id
         WHERE identities.provider = ? AND identities.provider_user_id = ?`
      )
      .get(provider, providerUserId) as UserRow | undefined;
    return row ? mapUser(row) : undefined;
  },

  // Normal login/sign-up, one and the same -- a provider_user_id
  // never seen before creates a fresh users+identities row pair in one
  // transaction; a recognized one refreshes the mutable profile (a GitHub
  // username or avatar change) and last_login_at. The provider's id is the
  // stable key, so a rename never splits the account -- only the snapshot of
  // its login has to follow. users.display_name is that snapshot too: it is
  // what the sidebar footer and the admin console show, so it must be
  // refreshed here, not only identities.provider_login. COALESCE keeps the
  // stored avatar when a login comes back without one.
  upsertByIdentity(
    provider: string,
    profile: { providerUserId: string; login: string; avatarUrl: string | null }
  ): UserRecord {
    const database = getDb();
    const now = Date.now();
    const existing = database
      .prepare(`SELECT user_id FROM identities WHERE provider = ? AND provider_user_id = ?`)
      .get(provider, profile.providerUserId) as { user_id: string } | undefined;

    if (existing) {
      database
        .prepare(`UPDATE identities SET provider_login = ? WHERE provider = ? AND provider_user_id = ?`)
        .run(profile.login, provider, profile.providerUserId);
      database
        .prepare(
          `UPDATE users SET display_name = ?, avatar_url = COALESCE(?, avatar_url), last_login_at = ?, updated_at = ?
           WHERE id = ?`
        )
        .run(profile.login, profile.avatarUrl, now, now, existing.user_id);
      return this.getUser(existing.user_id)!;
    }

    const userId = uuid();
    const tx = database.transaction(() => {
      database
        .prepare(
          `INSERT INTO users (id, display_name, avatar_url, created_at, updated_at, last_login_at)
           VALUES (?, ?, ?, ?, ?, ?)`
        )
        .run(userId, profile.login, profile.avatarUrl, now, now, now);
      database
        .prepare(
          `INSERT INTO identities (id, user_id, provider, provider_user_id, provider_login, created_at)
           VALUES (?, ?, ?, ?, ?, ?)`
        )
        .run(uuid(), userId, provider, profile.providerUserId, profile.login, now);
    });
    tx();
    return this.getUser(userId)!;
  },

  // Settings -> "Connect another account". Assumes the caller has
  // already used findByIdentity to confirm this identity isn't linked to a
  // DIFFERENT user -- attaches it to userId (or, if it's already linked to
  // userId itself, just refreshes provider_login).
  linkIdentity(
    userId: string,
    provider: string,
    profile: { providerUserId: string; login: string; avatarUrl: string | null }
  ): UserRecord {
    const database = getDb();
    const now = Date.now();
    const existing = database
      .prepare(`SELECT user_id FROM identities WHERE provider = ? AND provider_user_id = ?`)
      .get(provider, profile.providerUserId) as { user_id: string } | undefined;

    if (existing) {
      database
        .prepare(`UPDATE identities SET provider_login = ? WHERE provider = ? AND provider_user_id = ?`)
        .run(profile.login, provider, profile.providerUserId);
    } else {
      database
        .prepare(
          `INSERT INTO identities (id, user_id, provider, provider_user_id, provider_login, created_at)
           VALUES (?, ?, ?, ?, ?, ?)`
        )
        .run(uuid(), userId, provider, profile.providerUserId, profile.login, now);
    }
    return this.getUser(userId)!;
  },

  // Settings' own toggle -- the one thing on the users row a
  // caller can write about themselves. Default is 1 (opt-in by default,
  // disclosed in Settings' own copy), so this only ever needs to flip it.
  setShareBenchmarks(userId: string, value: boolean): UserRecord {
    getDb()
      .prepare(`UPDATE users SET share_benchmarks = ?, updated_at = ? WHERE id = ?`)
      .run(value ? 1 : 0, Date.now(), userId);
    return this.getUser(userId)!;
  },

  // Security checklist's own "Account deletion ships in v1" item. A plain
  // `DELETE FROM users` would fail outright once PRAGMA foreign_keys=ON
  // meets `models.created_by` -- that column deliberately has NO ON DELETE
  // clause (see migrate.ts's own comment: a deleted user's created_by
  // attribution on a model nobody else has touched should block deletion
  // rather than silently orphan/cascade a shared catalog row). This makes
  // that explicit: reassign the caller's own models to ownerless (global,
  // same as any model with no known creator) FIRST, in the same
  // transaction, then delete the user -- which cascades sessions,
  // identities, workers, runs, results, and run_items automatically (all
  // declared ON DELETE CASCADE). Community aggregates need no
  // separate cleanup: they're computed live from runs/results, which are
  // already gone by the time any aggregate query runs again.
  deleteAccount(userId: string): void {
    const database = getDb();
    const tx = database.transaction(() => {
      database.prepare(`UPDATE models SET created_by = NULL WHERE created_by = ?`).run(userId);
      // Keyed by scope (a user id), not FK'd -- cleared by hand. A deleted
      // account's header readings must stop counting as votes.
      database.prepare(`DELETE FROM model_header_reports WHERE scope = ?`).run(userId);
      database.prepare(`DELETE FROM catalog_row_budget WHERE scope = ?`).run(userId);
      database.prepare(`DELETE FROM users WHERE id = ?`).run(userId);
    });
    tx();
  },
};

export const legacyHistoryRepo = {
  // Hands the machines approved while this server had no logins (owned by
  // LOCAL_OWNER_ID) to a superadmin, with their worker sessions, so they
  // keep working and show up under that account once logins are on. Called
  // on every superadmin login and a no-op once nothing is left; unlike
  // claimLegacyHistory below it has no one-shot flag, since a server can be
  // run without logins again later. The LOCAL_OWNER_ID row itself stays:
  // deleting it would cascade into anything else that names it. Returns how
  // many machines moved.
  claimLocalMachines(userId: string): number {
    const database = getDb();
    let moved = 0;
    database.transaction(() => {
      const now = Date.now();
      moved = database
        .prepare(`UPDATE workers SET user_id = ?, updated_at = ? WHERE user_id = ?`)
        .run(userId, now, LOCAL_OWNER_ID).changes;
      database
        .prepare(`UPDATE sessions SET user_id = ? WHERE user_id = ? AND is_worker = 1`)
        .run(userId, LOCAL_OWNER_ID);
    })();
    return moved;
  },

  // Everything created before AUTH_ENABLED existed (or while it was off) has
  // user_id/user_id-on-workers
  // NULL -- without this, the operator's entire pre-auth benchmark history
  // becomes invisible in the normal UI the moment they log in as a NEW user,
  // reachable only through a future admin view. One-shot, guarded by the meta
  // table (not a boot-time migration -- the claiming user's row has to exist
  // first, see routes/auth.ts's OAuth callback, which calls this right after
  // a superadmin-listed identity's login). Returns whether this call actually
  // performed the claim (false on every call after the first, or if some
  // other login already claimed it first) so the caller can log accordingly.
  claimLegacyHistory(userId: string): boolean {
    const database = getDb();
    let claimed = false;
    const tx = database.transaction(() => {
      const already = database.prepare(`SELECT 1 FROM meta WHERE key = 'legacy_history_claimed'`).get();
      if (already) return;
      database.prepare(`UPDATE runs SET user_id = ? WHERE user_id IS NULL`).run(userId);
      database.prepare(`UPDATE results SET user_id = ? WHERE user_id IS NULL`).run(userId);
      database.prepare(`UPDATE run_items SET user_id = ? WHERE user_id IS NULL`).run(userId);
      database.prepare(`UPDATE workers SET user_id = ? WHERE user_id IS NULL`).run(userId);
      database.prepare(`INSERT INTO meta (key, value) VALUES ('legacy_history_claimed', ?)`).run(userId);
      claimed = true;
    });
    tx();
    return claimed;
  },
};
