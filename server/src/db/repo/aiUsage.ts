// The AI assistant's daily usage counters.

import { getDb } from "../migrate.js";

// --- Multi-user Stage 2: /api/ai/chat budget (MULTIUSER_PLAN.md §2.6) ---
export const aiUsageRepo = {
  // Upsert-and-increment the (user, day, hour) bucket -- called once per
  // request that actually reaches the provider (routes/ai.ts checks the
  // budget BEFORE calling this, so a request rejected for being over
  // budget is never counted against itself).
  recordUsage(userId: string, day: string, hour: number): void {
    getDb()
      .prepare(
        `INSERT INTO ai_usage (user_id, day, hour, count) VALUES (?, ?, ?, 1)
         ON CONFLICT (user_id, day, hour) DO UPDATE SET count = count + 1`
      )
      .run(userId, day, hour);
  },

  getHourCount(userId: string, day: string, hour: number): number {
    const row = getDb().prepare(`SELECT count FROM ai_usage WHERE user_id = ? AND day = ? AND hour = ?`).get(
      userId,
      day,
      hour
    ) as { count: number } | undefined;
    return row?.count ?? 0;
  },

  getUserDayCount(userId: string, day: string): number {
    const row = getDb().prepare(`SELECT SUM(count) as total FROM ai_usage WHERE user_id = ? AND day = ?`).get(
      userId,
      day
    ) as { total: number | null } | undefined;
    return row?.total ?? 0;
  },

  // No user_id filter -- the global circuit breaker (AI_LIMITS.globalPerDay)
  // protects the operator's provider budget regardless of who's calling.
  getGlobalDayCount(day: string): number {
    const row = getDb().prepare(`SELECT SUM(count) as total FROM ai_usage WHERE day = ?`).get(day) as
      | { total: number | null }
      | undefined;
    return row?.total ?? 0;
  },
};
