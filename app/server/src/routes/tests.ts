import type { FastifyInstance } from "fastify";
import { sessionScope, userOrIpKeyGenerator } from "../auth-middleware.js";
import { pauseTestHandler, resumeTestHandler, stopTestHandler } from "./tests/control.js";
import { MAX_LOG_BYTES, postTestLogHandler } from "./tests/pushLog.js";
import { getBatchMembersHandler, getTestByIdHandler, getTestLogHandler, listTestsHandler } from "./tests/readTests.js";
import { createPostTestItemHandler } from "./tests/reportItem.js";
import { triggerTestHandler } from "./tests/trigger.js";

export { getBatchMembersHandler, getTestByIdHandler, getTestLogHandler };

export async function testsRoutes(app: FastifyInstance): Promise<void> {
  // Raw gzip bytes, not JSON -- Fastify has no built-in parser for this
  // content type. Scoped to this plugin's own routes only (Fastify's
  // content-type parsers are subject to the same encapsulation as routes).
  app.addContentTypeParser("application/octet-stream", { parseAs: "buffer" }, (_req, body, done) => {
    done(null, body);
  });

  app.get("/api/tests", listTestsHandler);
  app.get("/api/runs", listTestsHandler);

  // Registered under both the current path and the legacy /api/runs/... one
  // it replaces -- an already-deployed worker binary or open browser tab may
  // still be calling the old path during the rollout. Drop the legacy
  // registration once every worker is confirmed updated.
  app.get("/api/tests/:id", { logLevel: "silent" }, getTestByIdHandler(sessionScope));
  app.get("/api/runs/:id", { logLevel: "silent" }, getTestByIdHandler(sessionScope));

  app.get("/api/tests/:id/log", getTestLogHandler(sessionScope));
  app.get("/api/runs/:id/log", getTestLogHandler(sessionScope));

  app.get("/api/tests/:id/batch-members", getBatchMembersHandler(sessionScope));
  app.get("/api/runs/:id/batch-members", getBatchMembersHandler(sessionScope));

  app.post("/api/tests/:id/log", { bodyLimit: MAX_LOG_BYTES }, postTestLogHandler);
  app.post("/api/runs/:id/log", { bodyLimit: MAX_LOG_BYTES }, postTestLogHandler);

  // 30/hour, keyed on user (falls back to IP when AUTH_ENABLED is off /
  // caller has no session -- there's no user to attribute it to yet).
  const triggerTestRouteOpts = {
    config: { rateLimit: { max: 30, timeWindow: "1 hour", keyGenerator: userOrIpKeyGenerator } },
  };
  app.post("/api/tests/trigger", triggerTestRouteOpts, triggerTestHandler);
  app.post("/api/runs/trigger", triggerTestRouteOpts, triggerTestHandler);

  const postTestItemHandler = createPostTestItemHandler(app.log);
  app.post("/api/tests/:id/items/:idx", { logLevel: "silent" }, postTestItemHandler);
  app.post("/api/runs/:id/items/:idx", { logLevel: "silent" }, postTestItemHandler);

  app.post("/api/tests/:id/stop", stopTestHandler);
  app.post("/api/runs/:id/stop", stopTestHandler);

  app.post("/api/tests/:id/pause", pauseTestHandler);
  app.post("/api/runs/:id/pause", pauseTestHandler);

  app.post("/api/tests/:id/resume", resumeTestHandler);
  app.post("/api/runs/:id/resume", resumeTestHandler);
}
