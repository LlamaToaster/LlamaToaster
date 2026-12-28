// Notes who still uses what is due for removal: the /api/runs/... aliases of
// the 2026-09-02 Run -> Test rename, and the shared WORKER_SHARED_TOKEN
// fallback. Each caller is logged once a day ("legacy" field), so two quiet
// weeks in the log show that both can go.
import type { FastifyBaseLogger, FastifyInstance } from "fastify";

const DAY_MS = 24 * 60 * 60 * 1000;
const MAX_KEYS = 1000;
const lastLogged = new Map<string, number>();

export type LegacyKind = "runs-path" | "shared-token";

export function noteLegacyUse(
  log: FastifyBaseLogger,
  kind: LegacyKind,
  key: string,
  detail: Record<string, unknown>
): void {
  const now = Date.now();
  const mapKey = `${kind}|${key}`;
  const last = lastLogged.get(mapKey);
  if (last !== undefined && now - last < DAY_MS) return;
  if (lastLogged.size >= MAX_KEYS) lastLogged.clear();
  lastLogged.set(mapKey, now);
  log.warn({ legacy: kind, ...detail }, `legacy ${kind} still in use`);
}

// For tests: forget what was already logged.
export function resetLegacyUseForTest(): void {
  lastLogged.clear();
}

// Logs requests that matched a legacy /api/runs/... route, by route and caller.
export function logLegacyRunsPaths(app: FastifyInstance): void {
  app.addHook("onRequest", async (req) => {
    const route = req.routeOptions.url;
    if (!route?.startsWith("/api/runs")) return;
    noteLegacyUse(req.log, "runs-path", `${req.method} ${route} ${req.ip}`, {
      route: `${req.method} ${route}`,
      ip: req.ip,
    });
  });
}
