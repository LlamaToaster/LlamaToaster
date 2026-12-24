// Accounts, sign-in state, sessions and linked identities.

import type { AppSettings } from "./settings.js";

// --- Multi-user Stage 2: auth (MULTIUSER_PLAN.md §2) ---

// The shape req.user / GET /api/auth/status exposes -- never the raw `users`
// row (no created_at noise the client doesn't need). isSuperadmin is derived
// per-request from env + linked identities (§5.1), never a stored/cached
// column. shareBenchmarks IS exposed (unlike the rest of the raw row) --
// Settings' own toggle (§5.4) needs to know the caller's current value.
export interface AuthUser {
  id: string;
  displayName: string | null;
  avatarUrl: string | null;
  isSuperadmin: boolean;
  shareBenchmarks: boolean;
}

export interface AuthStatus {
  user: AuthUser | null;
  // Lets the client decide whether to show a login gate at all -- Stage 1
  // and Stage 2 are independently deployable (MULTIUSER_PLAN.md §2.3), so
  // these routes exist regardless of AUTH_ENABLED, and `user` alone can't
  // distinguish "nobody is logged in" from "logins aren't required here."
  authEnabled: boolean;
  // Operator-controlled feature gates (see AppSettings in settings.ts) -- always
  // present, computed regardless of authEnabled, so Settings.tsx can decide
  // what to show/allow without a second round trip.
  appSettings: AppSettings;
}

// GET /api/sessions -- one row per live session for the caller's own
// account. token_hash/refresh_hash/prev_refresh_hash never leave the server.
export interface SessionInfo {
  id: string;
  label: string | null;
  isWorker: boolean;
  createdAt: number;
  lastSeenAt: number | null;
  current: boolean;
}

// GET /api/auth/identities -- Settings' "Connected accounts" list for the
// caller's own account (§2.4). provider_user_id is never exposed to the
// client -- it's an internal key, not display data.
export interface IdentityInfo {
  provider: string;
  providerLogin: string | null;
  createdAt: number;
}
