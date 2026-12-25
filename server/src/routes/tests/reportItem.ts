// The worker's report about one test item.
import type { FastifyBaseLogger, FastifyReply, FastifyRequest } from "fastify";
import { repo } from "../../db/repo.js";
import { ForbiddenError, UnauthorizedError } from "../../errors.js";
import { bodyBytes, chargeIngest } from "../../ingest-budget.js";
import { safeEqual } from "../../session.js";
import { assertSharedTokenMayActAs, findWorkerSession } from "../../worker-auth.js";
import { isTerminalTestItemInput } from "../../../../shared/types.js";
import type { TestItemUpdateInput } from "../../../../shared/types.js";
import { recheckComparisonMember } from "../comparisons.js";
import { capItemText, validateRunItemUpdate } from "./itemPayload.js";

// Replaces the old whole-run /ingest: the worker now reports one sweep
// combination at a time (see shared/sweep.ts's expandSweep), so a crash on
// one item doesn't lose the rest. Two tiers share this route -- a
// best-effort progress tick (loading/processing/generating/benchmarking)
// and a terminal outcome (done/failed/failed_oom) -- discriminated by
// `status`, matching shared/types.ts's TestItemTickInput/TestItemTerminalInput.
//
// Multi-user Stage 4 fix (MULTIUSER_PLAN.md §4.3): this route had NO worker
// authentication at all before this -- not /api/worker/*-prefixed, not in
// PUBLIC_PATHS, not in WORKER_AUTHENTICATED_ROUTES, so any caller (or, once
// AUTH_ENABLED ships, any logged-in user) could report fabricated results
// against any run. Dual-mode like the log push (pushLog.ts): a Stage 3 session
// resolves a specific worker.id directly; the Stage 1 shared-secret
// fallback trusts the RUN's own worker_id instead of requiring a
// machine_id in this route's tick/terminal payload (TestItemUpdateInput has
// no such field, and never did) -- the same "the shared secret means SOME
// worker" trust model Stage 1 already had everywhere else, just now
// actually checked here too.
// Same rationale as GET /api/tests/:id (readTests.ts) -- the worker ticks this
// every couple seconds for progress. logLevel: "silent" only suppresses
// Fastify's automatic per-request pair; the explicit log calls below
// (validation rejection, terminal outcome, comparison drift) must go through
// `log`, the top-level logger: this route's own request.log prints nothing.
export const createPostTestItemHandler =
  (log: FastifyBaseLogger) =>
  async (
    request: FastifyRequest<{ Params: { id: string; idx: string }; Body: TestItemUpdateInput }>,
    reply: FastifyReply
  ) => {
      const { id } = request.params;
      const idx = Number(request.params.idx);
      if (!Number.isInteger(idx) || idx < 0) {
        return reply.code(400).send({ error: "idx must be a non-negative integer" });
      }

      const auth = request.headers.authorization;
      const token = auth?.startsWith("Bearer ") ? auth.slice("Bearer ".length) : undefined;
      if (!token) throw new UnauthorizedError("missing worker token");

      // The token first: an unknown caller must not learn which runs exist.
      const session = findWorkerSession(token);
      if (!session) {
        const expected = process.env.WORKER_SHARED_TOKEN;
        if (!expected || !safeEqual(token, expected)) throw new UnauthorizedError("invalid worker token");
      }

      const run = repo.getTest(undefined, id);
      if (!run) return reply.code(404).send({ error: "run not found" });

      let authorizedAsWorkerId: string | null | undefined;
      if (session) {
        authorizedAsWorkerId = session.workerId;
      } else {
        authorizedAsWorkerId = run.worker_id;
        if (run.worker_id) assertSharedTokenMayActAs(run.worker_id);
      }
      if (!run.worker_id || authorizedAsWorkerId !== run.worker_id) {
        throw new ForbiddenError("this machine did not execute this run");
      }

      // Every run's items are created at trigger time, so an idx without a row
      // is a bad report -- it used to update nothing yet still insert results.
      if (!repo.hasTestItem(id, idx)) return reply.code(404).send({ error: "no such item in this run" });

      const validationError = validateRunItemUpdate(request.body);
      if (validationError) {
        log.warn(
          { run_id: id, idx, error: validationError },
          "item update rejected: invalid payload"
        );
        return reply.code(400).send({ error: validationError });
      }
      // Free text only ever shown back to the user: what a report may leave in
      // the database is bounded here, whatever its total size (audit D1).
      const body = capItemText(request.body);
      // Any valid item report is progress -- keeps the reaper's stall rule off
      // a run that's working through a long item (llama-bench ticks per repeat).
      repo.queueRepo.touchRunProgress(id);

      if (isTerminalTestItemInput(body)) {
        chargeIngest(repo.catalogBudgetScopeForWorker(run.worker_id), bodyBytes(request.headers, body));
        log[body.status === "done" ? "info" : "error"](
          { run_id: id, idx, status: body.status, error: body.error },
          "item terminal update received"
        );
        const wasTerminal = run.status !== "running" && run.status !== "scheduled";
        const updatedRun = repo.recordTestItemTerminal(id, idx, body);
        if (!updatedRun) return reply.code(404).send({ error: "run not found" });
        const nowTerminal = updatedRun.status !== "running" && updatedRun.status !== "scheduled";
        if (!wasTerminal && nowTerminal) {
          // N3 -- re-checked PER MEMBER at the moment its own results land,
          // not only when someone happens to open the comparison view: a
          // build swapped mid-group is exactly the silent confound this
          // exists to catch, and it can only be seen once the member has
          // actually run. recheckComparisonMember logs comparison_member_failed
          // itself on any violation.
          if (updatedRun.comparison_id) {
            recheckComparisonMember(updatedRun.comparison_id, updatedRun, log);
          }
        }
        // No dispatchScheduledRun anymore -- there's no "next queued run" to
        // hand off explicitly. The worker's own pull loop just goes back to
        // long-polling for its next job once this one's execution finishes
        // (MULTIUSER_PLAN.md §1.9); the queue itself is what serializes it.
        return reply.code(200).send({ ok: true, run_status: updatedRun.status });
      }

      // A late tick for a run that already finished changes nothing. 200, not
      // an error, so the worker doesn't log or retry it.
      if (run.status === "running" || run.status === "scheduled") repo.updateTestItemTick(id, idx, body);
      return reply.code(200).send({ ok: true });
  };
