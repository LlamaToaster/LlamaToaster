import type { FastifyInstance, FastifyRequest } from "fastify";
import { createPublicKey, randomBytes, verify } from "node:crypto";
import { repo } from "../db/repo.js";
import type { WorkerEnrolment } from "../db/repo.js";
import { generateEnrolmentCode, generateUserCode, hashToken } from "../session.js";
import {
  parseDeviceStart,
  parseDeviceToken,
  parseDeviceChallenge,
  parseRegisterKey,
} from "../validate-worker-state.js";
import { resolveWorkerSession } from "../worker-auth.js";
import type { DeviceStartInput } from "../validate-worker-state.js";
import {
  NotFoundError,
  ConflictError,
  BadRequestError,
  ForbiddenError,
  HttpError,
  UnauthorizedError,
} from "../errors.js";
import { reenrolMessage } from "../../../../shared/machineKey.js";
import type { AuthenticatedRequest } from "../auth-middleware.js";
import { userOrIpKeyGenerator, assertOwnsWorker, assertOwnerPassesAllowlist } from "../auth-middleware.js";
import { authEnabled } from "../auth-config.js";
import type {
  DeviceStartResponse,
  DeviceTokenSuccess,
  DeviceTokenError,
  DeviceStatusResponse,
  DeviceApproveResponse,
  DeviceChallengeResponse,
} from "../../../../shared/types.js";

const ENROLMENT_TTL_MS = 15 * 60 * 1000;
const CHALLENGE_TTL_MS = 60 * 1000;
export const MAX_PENDING_ENROLMENTS = 2_000;

// user_codes are looked up across first enrolments and re-enrolments alike,
// so a fresh one must be free in both tables. Collisions are ~1 in 10^12;
// the loop is only there so one can never silently alias another code.
function freshUserCode(): string {
  for (let i = 0; i < 5; i++) {
    const code = generateUserCode();
    if (!repo.workerRepo.isUserCodeTaken(code)) return code;
  }
  throw new ConflictError("could not allocate an enrolment code -- try again");
}

// True only when the request carries a signature, over a nonce this server
// issued for this machine_id, that verifies against the key already on file
// for the machine. The nonce is consumed whether or not the signature
// verifies, so each nonce buys exactly one try.
function provesMachineKey(enrolment: WorkerEnrolment, input: DeviceStartInput): boolean {
  if (!enrolment.publicKey || !input.nonce || !input.signature) return false;
  if (!repo.workerRepo.consumeChallenge(input.machine_id, input.nonce)) return false;
  try {
    return verify(
      null,
      reenrolMessage(input.nonce, input.machine_id),
      createPublicKey(enrolment.publicKey),
      Buffer.from(input.signature, "base64")
    );
  } catch {
    return false;
  }
}

function gpuFromHardwareJson(json: string | null): string | null {
  if (!json) return null;
  try {
    return (JSON.parse(json) as { gpu?: { model?: string }[] }).gpu?.[0]?.model ?? null;
  } catch {
    return null;
  }
}

// Public (device-initiated, before any human/session is involved): the worker
// asks for a code, signs a challenge, and redeems the code once a human has
// approved it in the dashboard (deviceApprovalRoutes below).
export async function deviceRoutes(app: FastifyInstance): Promise<void> {
  // Doubles as re-enrolment. Three cases, by what
  // getByMachineId finds: nothing (a brand-new machine -> a pending row), an
  // unowned row (a retried first enrolment, or a machine recorded before
  // device enrolment existed -> reissue on that row), or an OWNED machine
  // (-> a separate re-enrolment attempt, see the comment on that branch below).
  app.post(
    "/api/device/start",
    // Carries a HardwareInfo blob (cpu flags, gpu list, per-core topology), same
    // shape/validator as the heartbeat path. Sized for the validator's own
    // ceiling of 1,024 cores, far below that route's 1MB WORKER_BODY_LIMIT.
    { bodyLimit: 128 * 1024, config: { rateLimit: { max: 30, timeWindow: "1 minute" } } },
    async (req): Promise<DeviceStartResponse> => {
      const input = parseDeviceStart(req.body);
      const { machine_id, hostname, platform, arch, hardware, public_key: publicKey } = input;
      const deviceCode = generateEnrolmentCode();
      const userCode = freshUserCode();
      const expiresAt = Date.now() + ENROLMENT_TTL_MS;
      let approved = false;

      const existing = repo.workerRepo.getByMachineId(machine_id);
      const enrolment = existing ? repo.workerRepo.getEnrolmentById(existing.id) : undefined;
      if (!enrolment) {
        // A bound on what this public route can hold at once, whatever the
        // per-IP limit lets through across many addresses.
        if (repo.workerRepo.countPendingEnrolments() >= MAX_PENDING_ENROLMENTS) {
          throw new HttpError("too many machines are waiting for approval -- try again in a few minutes", 429);
        }
        repo.workerRepo.createPending({
          machineId: machine_id,
          hostname,
          platform,
          arch,
          deviceCode,
          userCode,
          expiresAt,
          hardware,
          publicKey,
        });
      } else if (!enrolment.userId) {
        // Nobody owns it yet (a retried first enrolment, or a machine
        // recorded before device enrolment existed) -- still needs a human's
        // approval.
        repo.workerRepo.reissueEnrolment(enrolment.id, {
          hostname,
          platform,
          arch,
          deviceCode,
          userCode,
          expiresAt,
          hardware,
          publicKey,
        });
      } else {
        // An OWNED machine reconnecting. This used to
        // reuse the approved row, so knowing a machine_id was enough to mint
        // a session for its owner. Now the attempt goes into its own row and
        // the live machine is untouched -- its sessions keep working until
        // the attempt is actually redeemed. It is approved right away only
        // if the caller proves it holds the machine's key; otherwise the
        // owner has to approve it like a new machine.
        approved = provesMachineKey(enrolment, input);
        repo.workerRepo.createReenrolment({
          workerId: enrolment.id,
          ownerId: enrolment.userId,
          publicKey,
          hostname,
          platform,
          arch,
          hardware,
          deviceCode,
          userCode,
          expiresAt,
          signed: approved,
        });
      }
      return {
        device_code: deviceCode,
        user_code: userCode,
        verification_uri: "/app/device",
        interval: 5,
        expires_in: 900,
        ...(approved ? { approved: true } : {}),
      };
    }
  );

  // A one-time nonce for the worker to sign with its
  // machine key before POST /api/device/start. Answers the same for a
  // machine_id the server has never seen, so it can't be used to probe
  // which machines exist. Several nonces can be live per machine, so one
  // caller asking for nonces never invalidates another's.
  app.post(
    "/api/device/challenge",
    { bodyLimit: 1_024, config: { rateLimit: { max: 30, timeWindow: "1 minute" } } },
    async (req): Promise<DeviceChallengeResponse> => {
      const { machine_id } = parseDeviceChallenge(req.body);
      const nonce = randomBytes(32).toString("base64url");
      repo.workerRepo.createChallenge(machine_id, nonce, Date.now() + CHALLENGE_TTL_MS);
      return { nonce, expires_in: CHALLENGE_TTL_MS / 1000 };
    }
  );

  // Trust-on-first-use for a machine enrolled before machine keys existed:
  // its worker registers its public key once, over its own worker session.
  // Never replaces a key already on file (409) -- from then on only the
  // owner's approval can. /api/worker/* is exempt from the user-session
  // middleware; this handler checks the worker session itself.
  app.post("/api/worker/register-key", { bodyLimit: 2_048 }, async (req, reply) => {
    const worker = resolveWorkerSession(req);
    if (!worker) throw new UnauthorizedError("this route requires an enrolled worker session");
    const { public_key } = parseRegisterKey(req.body);
    if (repo.workerRepo.registerKey(worker.id, public_key)) return { ok: true, registered: true };
    const current = repo.workerRepo.getEnrolmentById(worker.id);
    if (current?.publicKey === public_key) return { ok: true, registered: false };
    reply.code(409);
    return { ok: false, error: "a different key is already on file for this machine" };
  });

  // The worker polls POST /api/device/token with device_code every 5s and
  // gets 400 {error: authorization_pending} until approved, following RFC 8628's own device-flow
  // semantics: pending/expired/success are the only three outcomes, and a
  // successful poll is the ONE-SHOT redemption point (see
  // clearEnrolmentCode's own doc comment in repo.ts for why that -- not
  // approve() -- is where the code actually gets consumed).
  app.post(
    "/api/device/token",
    { bodyLimit: 1_024, config: { rateLimit: { max: 60, timeWindow: "1 minute" } } },
    async (req, reply): Promise<DeviceTokenSuccess | DeviceTokenError> => {
      const { device_code } = parseDeviceToken(req.body);
      const codeHash = hashToken(device_code);
      const worker = repo.workerRepo.getByEnrolmentCodeHash(codeHash);
      if (!worker) {
        // Not a first enrolment -- maybe a reconnect of an owned machine.
        const attempt = repo.workerRepo.getReenrolmentByCodeHash(codeHash);
        if (!attempt || attempt.expiresAt < Date.now()) {
          reply.code(400);
          return { error: "expired_token" };
        }
        if (!attempt.approvedAt) {
          reply.code(400);
          return { error: "authorization_pending" };
        }
        const target = repo.workerRepo.getEnrolmentById(attempt.workerId);
        if (target?.userId) assertOwnerPassesAllowlist(target.userId);
        // redeemReenrolment is the single-use point: it ends the machine's
        // old sessions and consumes the attempt in one transaction.
        if (!target?.userId || !repo.workerRepo.redeemReenrolment(attempt.id)) {
          reply.code(400);
          return { error: "expired_token" };
        }
        const { token, refresh } = repo.sessionRepo.create(target.userId, {
          isWorker: true,
          workerId: target.id,
          label: target.displayName,
        });
        return { session_token: token, refresh_token: refresh! };
      }
      if (worker.enrolmentExpiresAt == null || worker.enrolmentExpiresAt < Date.now()) {
        reply.code(400);
        return { error: "expired_token" };
      }
      if (!worker.approvedAt) {
        reply.code(400);
        return { error: "authorization_pending" };
      }
      // worker.userId is guaranteed set once approvedAt is (both written
      // together by workerRepo.approve).
      assertOwnerPassesAllowlist(worker.userId!);
      const { token, refresh } = repo.sessionRepo.create(worker.userId!, {
        isWorker: true,
        workerId: worker.id,
        label: worker.displayName,
      });
      repo.workerRepo.clearEnrolmentCode(worker.id);
      return { session_token: token, refresh_token: refresh! };
    }
  );
}

// Who is approving, as the two routes below need it. With logins on, the
// signed-in user (the auth middleware has already refused a request without
// one): their machines are the only ones they may see or reconnect, and a new
// machine becomes theirs. Without logins, whoever uses the dashboard -- the
// same trust as every other route in that mode: no owner check (scope
// undefined, as sessionScope gives), and a new machine goes to the server's
// local owner (LOCAL_OWNER_ID in db/repo/users.ts), created on first use.
interface Approver {
  scope: string | undefined;
  ownerId: () => string;
}

function approver(req: FastifyRequest): Approver {
  const user = (req as AuthenticatedRequest).user;
  if (user) return { scope: user.id, ownerId: () => user.id };
  if (authEnabled()) throw new UnauthorizedError("no session");
  return { scope: undefined, ownerId: () => repo.userRepo.ensureLocalOwner() };
}

// The browser half of enrolment: look up a code, approve it. Registered
// whatever AUTH_ENABLED says (see approver above for what changes).
export async function deviceApprovalRoutes(app: FastifyInstance): Promise<void> {
  // 60/min covers the client's 2s poll of one code with headroom; status answers "is this a live code, and whose
  // machine is it" for any guess, so leaving it unthrottled would let an
  // attacker find a valid code at full speed and spend one approve on it.
  app.get<{ Querystring: { user_code?: string } }>(
    "/api/device/status",
    { config: { rateLimit: { max: 60, timeWindow: "1 minute", keyGenerator: userOrIpKeyGenerator } } },
    async (req): Promise<DeviceStatusResponse> => {
      const { scope } = approver(req);
      const userCode = req.query.user_code ?? "";
      const worker = repo.workerRepo.getByUserCode(userCode);
      if (!worker) {
        // A reconnect of an owned machine. Only its owner sees it at all.
        const attempt = repo.workerRepo.getReenrolmentByUserCode(userCode);
        const target = attempt ? repo.workerRepo.getEnrolmentById(attempt.workerId) : undefined;
        if (!attempt || !target || (scope !== undefined && target.userId !== scope)) {
          return { state: "not_found" as const };
        }
        if (attempt.approvedAt) return { state: "approved" as const };
        if (attempt.expiresAt < Date.now()) return { state: "not_found" as const };
        return {
          state: "pending" as const,
          machine: {
            hostname: attempt.hostname,
            platform: attempt.platform,
            arch: attempt.arch,
            gpu: gpuFromHardwareJson(attempt.hardwareJson),
          },
          possibleDuplicate: null,
          reconnectOf: { id: target.id, displayName: target.displayName },
        };
      }
      // Checked BEFORE expiry deliberately -- an approved code that's since
      // aged past its original 15-minute TTL (the worker hasn't redeemed it
      // yet, e.g. it's briefly offline) is still meaningfully "approved" to
      // the browser waiting on this status, not "not found". Expiry only
      // matters for a code that's STILL pending.
      if (worker.approvedAt) return { state: "approved" as const };
      if (worker.enrolmentExpiresAt == null || worker.enrolmentExpiresAt < Date.now()) {
        return { state: "not_found" as const };
      }
      // Surfaced here (not just at approve time) so the approval card can show
      // the "looks like a machine you already have" warning up front, before
      // the human even reaches for the Approve button -- see
      // workerRepo.findPossibleDuplicate's own doc comment for why this exists.
      const possibleDuplicate = repo.workerRepo.findPossibleDuplicate(scope, worker.id) ?? null;
      return {
        state: "pending" as const,
        machine: { hostname: worker.hostname, platform: worker.platform, arch: worker.arch, gpu: worker.gpuModel },
        possibleDuplicate,
      };
    }
  );

  app.post<{ Body: { user_code?: string; confirm_duplicate?: boolean; merge_into?: string } }>(
    "/api/device/approve",
    { config: { rateLimit: { max: 20, timeWindow: "1 minute", keyGenerator: userOrIpKeyGenerator } } },
    async (req): Promise<DeviceApproveResponse> => {
      const { scope, ownerId } = approver(req);
      if (!req.body || typeof req.body !== "object") throw new BadRequestError("user_code is required");
      const userCode = typeof req.body.user_code === "string" ? req.body.user_code : "";
      const worker = repo.workerRepo.getByUserCode(userCode);
      if (!worker) {
        const attempt = repo.workerRepo.getReenrolmentByUserCode(userCode);
        const target = attempt ? repo.workerRepo.getEnrolmentById(attempt.workerId) : undefined;
        // A reconnect attempt is only ever made for an owned machine (POST
        // /api/device/start).
        if (!attempt || !target?.userId) throw new NotFoundError("invalid or expired code");
        // Enforced here, not left to the UI: a reconnect can only ever be
        // approved by the machine's existing owner.
        if (scope !== undefined && target.userId !== scope) {
          throw new ForbiddenError("only this machine's owner can approve reconnecting it");
        }
        if (attempt.approvedAt) throw new ConflictError("already approved");
        if (attempt.expiresAt < Date.now()) throw new NotFoundError("invalid or expired code");
        if (!repo.workerRepo.approveReenrolment(attempt.id, target.userId)) throw new ConflictError("already approved");
        return { ok: true, machine: { hostname: attempt.hostname } };
      }
      // Same ordering fix as GET /api/device/status above, for the same
      // reason -- "already approved" is the more accurate and useful error
      // than "expired" for a code whose TTL has technically elapsed but
      // that was in fact successfully approved already.
      if (worker.approvedAt) throw new ConflictError("already approved");
      if (worker.enrolmentExpiresAt == null || worker.enrolmentExpiresAt < Date.now()) {
        throw new NotFoundError("invalid or expired code");
      }
      // Merge takes priority over confirm_duplicate/plain-approve when both
      // are somehow present -- the client only ever sends one. Re-checked
      // here (not just trusted from a prior GET /status or the human's
      // earlier click) since that's a separate, unauthoritative poll: a
      // stale/mismatched merge target is refused rather than trusted blindly.
      if (req.body.merge_into) {
        const duplicateOf = repo.workerRepo.findPossibleDuplicate(scope, worker.id);
        if (!duplicateOf || duplicateOf.id !== req.body.merge_into) {
          throw new BadRequestError("that machine is no longer a suggested match -- refresh and try again");
        }
        assertOwnsWorker(scope, req.body.merge_into);
        // Same reasoning /api/device/start already applies when a known
        // machine_id re-enrols (above): a merge re-issues this worker's
        // identity, so a session from whichever install is being merged away
        // from shouldn't silently stay valid alongside the new one.
        repo.workerRepo.revokeTrust(req.body.merge_into);
        const merged = repo.workerRepo.mergeEnrolment(worker.id, req.body.merge_into);
        return { ok: true, machine: { hostname: merged.hostname }, merged: true };
      }
      // A caller that already got the human's explicit "add it anyway"
      // (confirm_duplicate) skips straight to approving as a new, separate
      // worker.
      if (!req.body.confirm_duplicate) {
        const duplicateOf = repo.workerRepo.findPossibleDuplicate(scope, worker.id);
        if (duplicateOf) {
          return { ok: false, needsConfirmation: true, duplicateOf };
        }
      }
      repo.workerRepo.approve(worker.id, ownerId());
      return { ok: true, machine: { hostname: worker.hostname } };
    }
  );
}
