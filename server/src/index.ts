// First: other modules read env vars as they load (see load-env.ts).
import "./load-env.js";
import Fastify from "fastify";
import fastifyStatic from "@fastify/static";
import fastifyCookie from "@fastify/cookie";
import fastifyRateLimit from "@fastify/rate-limit";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import { readFileSync, existsSync } from "node:fs";
import { testsRoutes } from "./routes/tests.js";
import { profilesRoutes } from "./routes/profiles.js";
import { measurementRoutes } from "./routes/measurements.js";
import { optimizeRoutes } from "./routes/optimize.js";
import { curveRoutes } from "./routes/curves.js";
import { comparisonRoutes } from "./routes/comparisons.js";
import { exchangeRoutes } from "./routes/exchange.js";
import { modelsRoutes } from "./routes/models.js";
import { resultsRoutes } from "./routes/results.js";
import { workersRoutes } from "./routes/workers.js";
import { daemonRoutes } from "./routes/daemon.js";
import { aiRoutes } from "./routes/ai.js";
import { queueRoutes } from "./routes/queue.js";
import { authRoutes } from "./routes/auth.js";
import { sessionRoutes } from "./routes/sessions.js";
import { deviceRoutes, deviceApprovalRoutes } from "./routes/device.js";
import { adminRoutes, isAdminHost } from "./routes/admin.js";
import { statsRoutes } from "./routes/stats.js";
import { rocmSupportRoutes } from "./routes/rocm-support.js";
import { installRoutes } from "./routes/install.js";
import { subscribeRoutes } from "./routes/subscribe.js";
import { closeDb, getDb } from "./db/migrate.js";
import { runMaintenanceSweep, REAP_INTERVAL_MS } from "./reaper.js";
import { pruneRunLogs } from "./run-logs.js";
import { authMiddleware } from "./auth-middleware.js";
import { checkAuthConfig } from "./auth-config.js";
import { allowlistRepo } from "./db/betaRepo.js";
import { repo } from "./db/repo.js";
import { UnauthorizedError } from "./errors.js";
import { appErrorHandler } from "./error-handler.js";
import { firstValueQuerystring } from "./querystring.js";
import { startHfIndexService, stopHfIndexService } from "./hf-index.js";
import { startHfHeaderService, stopHfHeaderService } from "./hf-header.js";
import { startRocmSupportService, stopRocmSupportService } from "./rocm-support.js";
import { isKnownSpaPath, robotsTxt, sitemapXml } from "./seo.js";

// Before anything is served: stops the start when the settings would leave a
// public deployment without a login.
const authConfig = ((): ReturnType<typeof checkAuthConfig> => {
  try {
    return checkAuthConfig();
  } catch (err) {
    console.error(`Refusing to start: ${err instanceof Error ? err.message : String(err)}`);
    process.exit(1);
  }
})();

const __dirname = dirname(fileURLToPath(import.meta.url));
const clientDist = join(__dirname, "..", "..", "client", "dist");
const adminDist = join(__dirname, "..", "..", "admin", "dist");
const landingDir = process.env.LANDING_DIR ? process.env.LANDING_DIR : undefined;

// Multi-user Stage 5 (MULTIUSER_PLAN.md §5.1) -- same derivation as
// routes/admin.ts's own ADMIN_HOSTNAME (re-declared here rather than
// imported: this is purely about which STATIC ROOT to serve, an unrelated
// concern from that file's auth/hostname gating, and importing across just
// for one constant isn't worth the coupling).
const ADMIN_HOSTNAME = process.env.ADMIN_PUBLIC_URL ? new URL(process.env.ADMIN_PUBLIC_URL).hostname : undefined;

const PORT = Number(process.env.PORT ?? 3000);
const HOST = process.env.BIND_HOST ?? "127.0.0.1";

// Fastify's default logger (pino) already timestamps every line, but its
// default level is "info" -- LOG_LEVEL=debug surfaces the app.log.debug()
// calls added throughout routes/ for run/item/worker-action lifecycles,
// which otherwise leave no trace in the process's own log output.
const app = Fastify({
  logger: {
    level: process.env.LOG_LEVEL ?? "info",
    timestamp: () => `,"time":"${new Date().toISOString()}"`,
  },
  // MULTIUSER_PLAN.md §6.1: once nginx sits in front of this process, req.ip
  // would otherwise be nginx's own loopback address for every request,
  // silently collapsing §2.6's per-IP rate limits (auth, device-flow) into
  // one shared global limit. Scoped to loopback specifically -- not a blanket
  // `true` -- so a direct connection from anywhere else (e.g. another
  // tailnet peer, in the still-supported Tailscale-only deployment mode)
  // can't spoof X-Forwarded-For to fake a different client identity; only a
  // request that already came from 127.0.0.1/::1 (nginx, by construction --
  // see BIND_HOST) gets its forwarded headers trusted at all.
  trustProxy: ["127.0.0.1", "::1"],
  // A repeated query parameter keeps its first value -- see querystring.ts.
  routerOptions: { querystringParser: firstValueQuerystring },
});

// The main dashboard SPA lives under /app (with base: "/app/" in client/vite.config.ts),
// leaving "/" free for the static marketing landing page (served directly by nginx in
// production, or via LANDING_DIR in single-process dev).
app.register(fastifyStatic, {
  root: clientDist,
  prefix: "/app/",
});

if (landingDir && existsSync(landingDir)) {
  app.register(fastifyStatic, {
    root: landingDir,
    prefix: "/",
    decorateReply: false,
    // The signup email uses the site's fonts, and a mail client loads them cross-origin.
    setHeaders: (reply, path) => {
      if (path.endsWith(".woff2")) reply.header("access-control-allow-origin", "*");
    },
  });
}

// Multi-user Stage 5 (MULTIUSER_PLAN.md §5.1): a SECOND static root, active
// only for requests whose Host matches the admin hostname -- Fastify (via
// find-my-way's built-in host-constraint strategy) tries constrained routes
// before the unconstrained one above, so admin. gets admin/dist and every
// other hostname keeps getting client/dist, with no explicit branching
// logic needed here. decorateReply: false avoids a "reply.sendFile already
// exists" clash with the registration above -- nothing here calls it
// directly. Skipped entirely (with a warning, not a crash) if
// ADMIN_PUBLIC_URL is set but `npm run build --prefix admin` hasn't been run
// yet -- registering @fastify/static against a directory that doesn't exist
// throws at startup otherwise, and this shouldn't take down the main site.
if (ADMIN_HOSTNAME) {
  if (existsSync(adminDist)) {
    app.register(fastifyStatic, {
      root: adminDist,
      prefix: "/",
      decorateReply: false,
      constraints: { host: ADMIN_HOSTNAME },
    });
  } else {
    app.log.warn(
      `ADMIN_PUBLIC_URL is set but ${adminDist} doesn't exist -- run "npm run build --prefix admin" first`
    );
  }
}

// Harmless to register unconditionally -- it only parses the Cookie header
// into req.cookies, which future auth cookies (lt_session, oauth_state) need
// regardless of whether AUTH_ENABLED is on. secret is only required for
// *signed* cookies, which nothing here uses.
app.register(fastifyCookie);

// global:false -- opt in per route via `config: { rateLimit: {...} }`
// (MULTIUSER_PLAN.md §2.6) rather than a blanket limit on every route,
// most of which (polled GETs, worker heartbeats) see far higher legitimate
// traffic than any of the specifically-budgeted routes below.
app.register(fastifyRateLimit, { global: false });

app.register(testsRoutes);
// BENCHMARKING_PLAN_V8.md M3 -- scored profile cards, pure post-processing
// over stored results (changing goals never re-measures).
app.register(profilesRoutes);
// N2/N4 -- worker-authed, idempotent probe and quality ingestion.
app.register(measurementRoutes);
app.register(optimizeRoutes);
// N1/N5 -- context curves and the concurrency knee, both derived on read.
app.register(curveRoutes);
// N3 -- model-vs-model comparison view with its blocking fairness checks.
app.register(comparisonRoutes);
// N7 -- export bundles that carry their own methods section, and per-row
// validated import.
app.register(exchangeRoutes);
app.register(modelsRoutes);
app.register(resultsRoutes);
app.register(workersRoutes);
// The Serve page: load a model on a machine, usage from the agents using it.
app.register(daemonRoutes);
app.register(aiRoutes);
app.register(queueRoutes);
app.register(statsRoutes);
// AMD ROCm GPU-support list -- public, see routes/rocm-support.ts.
app.register(rocmSupportRoutes);
// The short /install.ps1 + /install.sh entry points a fresh worker machine
// is told to run -- redirects to the bootstrap scripts in the public repo.
app.register(installRoutes);
// Public double opt-in email subscription endpoints (landing page form).
app.register(subscribeRoutes);
// Registered unconditionally (not gated on AUTH_ENABLED) -- GET
// /api/auth/status is the SPA's own boot check and needs to answer even when
// auth is off (MULTIUSER_PLAN.md §2.3's independent-deploy split), and the
// /auth/:provider* routes are harmless without it (nothing requires being
// logged in yet, so completing a login just creates an unused session).
app.register(authRoutes);
// Same reasoning as authRoutes above -- POST /api/device/start|token are
// device-initiated and harmless without AUTH_ENABLED (a Stage-1-only
// deployment's workers never call these at all, they use the old
// WORKER_SHARED_TOKEN path instead; see routes/device.ts's own header comment).
app.register(deviceRoutes);
// Multi-user Stage 5 (MULTIUSER_PLAN.md §5.1): also registered
// unconditionally -- adminRoutes is entirely self-gated (its own onRequest
// hook checks ADMIN_HOSTNAME + isSuperadmin via resolveAuthUser directly,
// never assuming the AUTH_ENABLED-gated authMiddleware below has run) and
// 404s everything if ADMIN_PUBLIC_URL isn't configured, same "harmless
// without AUTH_ENABLED" posture as authRoutes/deviceRoutes above.
app.register(adminRoutes);

// Multi-user Stage 2 (MULTIUSER_PLAN.md §2.3): registered only when
// AUTH_ENABLED=true, so Stage 1 (still shared-secret worker auth, no user
// auth at all) and Stage 2 can be deployed independently -- flipping this on
// without a configured OAuth provider/PUBLIC_URL would lock every route
// behind a login flow nothing can complete yet.
if (authConfig.enabled) {
  app.addHook("preHandler", authMiddleware);
  // sessionRoutes (GET/DELETE /api/sessions, POST /api/sessions/revoke-all)
  // and deviceApprovalRoutes (GET /api/device/status, POST /api/device/approve)
  // all read req.user, which only authMiddleware ever populates -- registering
  // them with auth off would crash on the first request.
  app.register(sessionRoutes);
  app.register(deviceApprovalRoutes);
  app.log.info("AUTH_ENABLED=true -- user auth middleware active");
  if (repo.appSettingsRepo.get().registrationAllowlistOnly) {
    if (!process.env.SUPERADMIN_IDENTITIES?.trim() && allowlistRepo.list().length === 0) {
      app.log.warn("closed-beta allowlist is on and empty, and SUPERADMIN_IDENTITIES is unset -- nobody can sign in. Add accounts with `npm run allowlist -- add <login>`, or set ALLOWLIST_ONLY=false for open sign-in");
    }
  } else {
    app.log.warn("closed-beta allowlist is off -- any GitHub account can sign in");
  }
} else if (authConfig.offByOmission) {
  // No login was configured, which is fine locally. A request with a proxy's
  // headers means the app is behind nginx after all, so it is refused.
  app.addHook("onRequest", async (req) => {
    if (req.headers["x-forwarded-for"] !== undefined || req.headers["x-real-ip"] !== undefined) {
      throw new UnauthorizedError("AUTH_ENABLED is not set on this server");
    }
  });
}

// GET /api/runs/:id and the tick leg of POST /api/runs/:id/items/:idx are
// polled every ~1-2s by every open Tests/TestDetail tab and by the worker
// itself while a run is active -- both routes set logLevel: "silent" (see
// routes/tests.ts) so they no longer emit Fastify's default per-request log
// pair. This hook counts them instead and flushes one summary line per
// minute, so the *volume* of polling traffic is still visible without
// drowning out every other log line during a run.
// Each route is registered under both its current path and the legacy
// /api/runs/... one it replaces (see routes/tests.ts) -- both patterns are
// listed here so polling volume is suppressed/counted the same either way
// during the rollout. Drop the /api/runs/... entries once every worker and
// browser tab is confirmed off the legacy path.
const POLLING_ROUTES = [
  { method: "GET", url: "/api/tests/:id" },
  { method: "GET", url: "/api/runs/:id" },
  { method: "POST", url: "/api/tests/:id/items/:idx" },
  { method: "POST", url: "/api/runs/:id/items/:idx" },
] as const;

const pollingCounts = new Map<string, number>();

app.addHook("onResponse", async (request, reply) => {
  const { method, url } = request.routeOptions;
  const isPolling = POLLING_ROUTES.some((r) => r.method === method && r.url === url);
  if (!isPolling) return;
  const key = `${method} ${url} -> ${reply.statusCode}`;
  pollingCounts.set(key, (pollingCounts.get(key) ?? 0) + 1);
});

const pollingSummaryInterval = setInterval(() => {
  if (pollingCounts.size === 0) return;
  const total = [...pollingCounts.values()].reduce((sum, n) => sum + n, 0);
  app.log.info(
    { counts: Object.fromEntries(pollingCounts), total },
    "polling requests (last 60s)"
  );
  pollingCounts.clear();
}, 60_000);
pollingSummaryInterval.unref();

app.addHook("onClose", async () => {
  clearInterval(pollingSummaryInterval);
});

// Listing a directory of log files is real I/O, so this runs hourly and apart
// from the 15-second sweep. Never fatal: a bare interval's throw would crash
// the server.
function pruneRunLogsSafely(): void {
  try {
    const prunedLogs = pruneRunLogs();
    if (prunedLogs) app.log.info({ prunedLogs }, "removed run logs past their retention");
  } catch (err) {
    app.log.error({ err }, "run log prune failed");
  }
}

const reapInterval = setInterval(() => runMaintenanceSweep(app.log), REAP_INTERVAL_MS);
reapInterval.unref();
const runLogPruneInterval = setInterval(pruneRunLogsSafely, 3600_000);
runLogPruneInterval.unref();
pruneRunLogsSafely();

// Hugging Face GGUF index service -- see server/src/hf-index.ts for the
// full indexing flow. Started after the server is listening so a slow
// initial scan doesn't delay the first request; stopped on shutdown
// alongside the other background intervals.
startHfIndexService();
// Reads catalog files' GGUF headers from Hugging Face in the background --
// see server/src/hf-header.ts.
startHfHeaderService();
// Re-reads AMD's ROCm support tables once a day -- see server/src/rocm-support.ts.
startRocmSupportService();

app.addHook("onClose", async () => {
  clearInterval(reapInterval);
  clearInterval(runLogPruneInterval);
  stopHfIndexService();
  stopHfHeaderService();
  stopRocmSupportService();
});

// Public (MULTIUSER_PLAN.md §6.2): a bare {ok, db} only -- this used to also
// echo err.message straight into the response, which is a real information
// leak once the app is Internet-facing (raw DB error text, e.g. a file path,
// visible to anyone). The detail still needs to reach someone -- it's logged
// server-side instead.
app.get("/health", async (_req, reply) => {
  try {
    getDb().prepare("SELECT 1").get();
    return { ok: true, db: true };
  } catch (err) {
    app.log.error({ err }, "/health: DB check failed");
    reply.code(500);
    return { ok: false, db: false };
  }
});

// The SPA (client/) owns all client-side routing (/, /models, /runs/:id, ...)
// -- any GET that isn't a static asset or an /api/* route falls through here
// and gets the same index.html, so the router can take over path matching in
// the browser. Non-GET or /api/* misses still get a real JSON 404.
//
// index.html is re-read from disk on every fallback request rather than
// cached at startup: a client-only deploy (new client/dist/ copied in without
// restarting this process) would otherwise leave this route serving an
// index.html whose hashed asset filenames no longer exist on disk, which
// breaks every path except "/" (served fresh by fastifyStatic) -- the app
// would 200-and-serve-HTML for the missing JS/CSS instead of loading them.
const indexHtmlPath = join(clientDist, "index.html");
// Multi-user Stage 5 (MULTIUSER_PLAN.md §5.1): the admin SPA's own
// client-side routes (a stats page, the runs table, ...) need the exact same
// index.html fallback treatment, just from admin/dist instead.
const adminIndexHtmlPath = join(adminDist, "index.html");

app.get("/sitemap.xml", (request, reply) => {
  if (isAdminHost(request)) {
    reply.code(404);
    return { error: "not found" };
  }
  return reply.type("application/xml").send(sitemapXml());
});

app.get("/robots.txt", (request, reply) => {
  if (isAdminHost(request)) {
    reply.code(404);
    return { error: "not found" };
  }
  return reply.type("text/plain; charset=utf-8").send(robotsTxt());
});

// Backward-compatible redirect for workers/docs still pointing at /device.
app.get("/device", (request, reply) => {
  if (isAdminHost(request)) {
    reply.code(404);
    return { error: "not found" };
  }
  const qIdx = request.url.indexOf("?");
  const qs = qIdx >= 0 ? request.url.slice(qIdx) : "";
  return reply.redirect(`/app/device${qs}`, 302);
});

// Bare /app (no trailing slash) serves the app SPA shell directly.
app.get("/app", (request, reply) => {
  if (isAdminHost(request)) {
    reply.code(404);
    return { error: "not found" };
  }
  try {
    return reply.type("text/html; charset=utf-8").send(readFileSync(indexHtmlPath, "utf8"));
  } catch {
    app.log.warn(`${indexHtmlPath} not found -- run "npm run build" to build the frontend before serving it`);
    reply.code(404);
    return { error: "not found" };
  }
});

app.setNotFoundHandler((request, reply) => {
  if (request.method === "GET" && !request.url.startsWith("/api/")) {
    const onAdminHost = isAdminHost(request);
    if (onAdminHost) {
      try {
        return reply.type("text/html; charset=utf-8").send(readFileSync(adminIndexHtmlPath, "utf8"));
      } catch {
        app.log.warn(`${adminIndexHtmlPath} not found -- run "npm run build:admin" to build the admin frontend`);
      }
    } else if (request.url === "/app" || request.url.startsWith("/app/") || request.url.startsWith("/app?")) {
      try {
        const indexHtml = readFileSync(indexHtmlPath, "utf8");
        if (!isKnownSpaPath(request.url)) reply.code(404);
        return reply.type("text/html; charset=utf-8").send(indexHtml);
      } catch {
        app.log.warn(`${indexHtmlPath} not found -- run "npm run build" to build the frontend before serving it`);
      }
    }
  }
  reply.code(404);
  return { error: "not found" };
});

app.setErrorHandler(appErrorHandler);

async function start(): Promise<void> {
  try {
    await app.listen({ port: PORT, host: HOST });
    app.log.info(`VPS bound to ${HOST}:${PORT}`);
  } catch (err) {
    app.log.error(err);
    process.exit(1);
  }
}

const db = process.env.DB_PATH;
if (db) app.log.info(`Using DB at ${db}`);

// Audit 2026-09-27 M7. A stray throw or rejection anywhere would already kill
// the process (Node's default); these make sure the reason reaches the log
// first. pm2 (autorestart) and systemd (Restart=on-failure) then restart it.
process.on("uncaughtException", (err) => {
  app.log.fatal({ err }, "uncaught exception -- exiting");
  process.exit(1);
});
process.on("unhandledRejection", (reason) => {
  app.log.fatal({ err: reason }, "unhandled rejection -- exiting");
  process.exit(1);
});

// Stop on SIGTERM (systemd) / SIGINT (pm2): finish what's in flight, then
// close the DB cleanly. Waiting worker long-polls are answered at once (see
// routes/queue.ts's preClose hook); the deadline stays under pm2's default
// 1.6 s kill_timeout so the DB close isn't cut short by SIGKILL.
let shuttingDown = false;
async function shutdown(signal: NodeJS.Signals): Promise<void> {
  if (shuttingDown) return;
  shuttingDown = true;
  app.log.info({ signal }, "shutting down");
  const deadline = setTimeout(() => {
    app.log.warn("shutdown took too long -- exiting without waiting further");
    process.exit(0);
  }, 1_000);
  deadline.unref();
  try {
    await app.close();
  } catch (err) {
    app.log.error({ err }, "error while closing the server");
  }
  closeDb();
  process.exit(0);
}
process.once("SIGTERM", (s) => void shutdown(s));
process.once("SIGINT", (s) => void shutdown(s));

start();
