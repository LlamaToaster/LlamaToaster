// This worker's credential: enrolling the machine, keeping its session alive, and calling the server with it.

import { hostname as osHostname } from "node:os";
import type { HardwareInfo } from "../../../shared/types.js";
import { sleep } from "../jobs/services.js";
import { ansi, colorsEnabled, log, paint } from "../log.js";
import { signReenrol } from "../machine-key.js";
import {
  HttpError,
  pollDeviceToken,
  refreshWorkerSession,
  registerMachineKey,
  requestDeviceChallenge,
  startDeviceEnrolment,
} from "../vps-client.js";
import type { PersistConfig, WorkerConfig } from "./config.js";

export type WorkerAuth = ReturnType<typeof createWorkerAuth>;

export function createWorkerAuth({
  config,
  persistConfig,
  detectedHardware,
}: {
  config: WorkerConfig;
  persistConfig: PersistConfig;
  detectedHardware: HardwareInfo;
}) {
  // Resolved once by ensureAuthCredential (called by index.ts, after
  // hardware detection) and mutated in place by refreshAuth on a
  // 401 -- every outbound authenticated call reads these fresh via withAuth
  // rather than capturing a value, so a mid-process refresh takes effect on
  // the very next call without restarting anything.
  let authToken!: string;
  let refreshToken: string | undefined;
  // True once this worker is authenticating via a per-worker session (Stage
  // 3) rather than the legacy shared secret (Stage 1) -- only a session can be
  // refreshed; a 401 under the shared-secret path just means static
  // misconfiguration (wrong/rotated WORKER_SHARED_TOKEN), nothing to retry.
  let sessionAuth = false;

  // Device-code enrolment (MULTIUSER_PLAN.md §3.1 step 2-3, §3.5) -- called
  // only when this worker holds neither a session nor the legacy shared
  // secret, i.e. a genuinely fresh install. Blocks until a human approves the
  // printed code (or it expires), since there is nothing useful this worker
  // can do before it has a credential.
  // Starts a device enrolment, signing a fresh server challenge with this
  // machine's key so an owned machine is approved without a human (security
  // finding C1). A machine the server doesn't know yet, or whose key the owner
  // revoked, simply gets a normal code to approve. A challenge failure (e.g. an
  // older server without the route) falls back to an unsigned start.
  async function startSignedEnrolment() {
    let proof: { nonce: string; signature: string } | undefined;
    try {
      const { nonce } = await requestDeviceChallenge(config.url, config.machine_id!);
      proof = { nonce, signature: signReenrol(config.machine_private_key!, nonce, config.machine_id!) };
    } catch (err) {
      log.warn(`[worker ${config.worker_name}] could not get a reconnect challenge (${err instanceof Error ? err.message : String(err)}) -- asking for approval instead`);
    }
    return startDeviceEnrolment(config.url, {
      machine_id: config.machine_id!,
      hostname: osHostname(),
      platform: detectedHardware.platform,
      arch: detectedHardware.arch,
      hardware: detectedHardware,
      public_key: config.machine_public_key,
      ...proof,
    });
  }

  function adoptSession(sessionToken: string, refresh: string): void {
    persistConfig({ session_token: sessionToken, refresh_token: refresh });
    authToken = sessionToken;
    refreshToken = refresh;
    sessionAuth = true;
  }

  // Called when the refresh token itself is dead (long offline, or revoked).
  // Reconnects with the machine key when the server still trusts it, so a
  // machine that sat offline past its refresh window comes back on its own.
  // When it doesn't (the owner revoked the machine), this shows THAT attempt's
  // code and waits for the owner, exactly like a first enrolment -- rather than
  // returning and letting the heartbeat/queue loops retry every 10s, which
  // would mint a fresh, never-shown code each time. Both loops await the same
  // refreshInFlight promise, so they pause together while it waits.
  async function reconnectAfterLostSession(): Promise<void> {
    const start = await startSignedEnrolment();
    if (start.approved) {
      const poll = await pollDeviceToken(config.url, start.device_code);
      if (poll.state === "approved") {
        adoptSession(poll.session_token, poll.refresh_token);
        log.info(`[worker ${config.worker_name}] reconnected with this machine's key`);
        return;
      }
    }
    log.warn(`[worker ${config.worker_name}] this machine's session was revoked -- its owner has to approve it again`);
    await awaitHumanApproval(start);
  }

  // Registers this machine's key with the server once, for a machine enrolled
  // before keys existed (trust on first use). Harmless to repeat: the server
  // keeps the first key it gets and reports anything else as a conflict.
  async function ensureMachineKeyRegistered(): Promise<void> {
    if (!sessionAuth || !config.machine_public_key) return;
    try {
      const result = await withAuth((token) => registerMachineKey(config.url, token, config.machine_public_key!));
      if (result === "registered") log.info(`[worker ${config.worker_name}] machine key registered with the server`);
      if (result === "conflict") {
        log.warn(
          `[worker ${config.worker_name}] the server has a different key on file for this machine -- ` +
            `if it ever needs to reconnect, its owner will be asked to approve it`
        );
      }
    } catch (err) {
      // An older server (404) or a transient failure -- retried next start.
      log.warn(`[worker ${config.worker_name}] could not register machine key: ${err instanceof Error ? err.message : String(err)}`);
    }
  }

  async function enrolDevice(): Promise<void> {
    log.info(`[worker ${config.worker_name}] no credential configured -- starting device enrolment`);
    const start = await startSignedEnrolment();
    if (start.approved) {
      const poll = await pollDeviceToken(config.url, start.device_code);
      if (poll.state === "approved") {
        adoptSession(poll.session_token, poll.refresh_token);
        log.info(`[worker ${config.worker_name}] reconnected with this machine's key -- no approval needed`);
        return;
      }
    }
    await awaitHumanApproval(start);
  }

  // Shows the code from an enrolment start and polls until a human approves it
  // (or it expires).
  async function awaitHumanApproval(start: Awaited<ReturnType<typeof startDeviceEnrolment>>): Promise<void> {
    log.info(
      `[worker ${config.worker_name}] to connect this machine, open the LlamaToaster site -> Workers page -> "Add a machine" (${config.url}${start.verification_uri})`
    );
    // A one-time credential buried in a stream of INFO lines is easy to miss
    // -- boxed banner so it's unmissable in both the console and the daily log
    // file, plus the instruction of where the code actually goes. On an
    // interactive terminal the critical pieces are highlighted (bold-yellow
    // header, bold-bright-green code); log files and piped output get the same
    // text with the escape sequences stripped out by worker/src/log.ts.
    const color = colorsEnabled();
    const border = "=".repeat(66);
    const codeBanner = [
      "",
      paint(color, `${ansi.cyan}${ansi.bold}`, border),
      paint(color, `${ansi.bold}${ansi.yellow}`, "  ACTION REQUIRED -- CONNECT THIS MACHINE TO LLAMATOASTER"),
      "",
      '  Enter this code on the Workers page ("Add a machine"):',
      "",
      `            ${paint(color, `${ansi.bold}\x1b[92m`, start.user_code)}`,
      "",
      paint(color, ansi.dim, `  (opens at: ${config.url}${start.verification_uri})`),
      paint(color, ansi.dim, `  (expires in ${Math.round(start.expires_in / 60)} minutes)`),
      paint(color, `${ansi.cyan}${ansi.bold}`, border),
    ].join("\n");
    log.info(`[worker ${config.worker_name}]${codeBanner}`);

    const deadline = Date.now() + start.expires_in * 1000;
    while (Date.now() < deadline) {
      await sleep(start.interval * 1000);
      const poll = await pollDeviceToken(config.url, start.device_code);
      if (poll.state === "approved") {
        adoptSession(poll.session_token, poll.refresh_token);
        log.info(`[worker ${config.worker_name}] device approved -- connected`);
        return;
      }
      if (poll.state === "expired") {
        throw new Error("device enrolment code expired before it was approved -- restart the worker to try again");
      }
      // pending -- a human hasn't approved it yet, keep polling.
    }
    throw new Error("device enrolment timed out waiting for approval -- restart the worker to try again");
  }

  // Resolves which credential this worker authenticates with, preferring an
  // existing per-worker session, falling back to the legacy shared secret for
  // an already-deployed Stage 1 worker, and only running the interactive
  // enrolment flow above when neither is configured at all (a fresh install).
  async function ensureAuthCredential(): Promise<void> {
    if (config.session_token) {
      authToken = config.session_token;
      refreshToken = config.refresh_token;
      sessionAuth = true;
      return;
    }
    if (config.worker_shared_token) {
      authToken = config.worker_shared_token;
      sessionAuth = false;
      log.info(
        `[worker ${config.worker_name}] using legacy worker_shared_token auth -- remove it from config.json and restart to switch to per-worker device enrolment`
      );
      return;
    }
    await enrolDevice();
  }

  // Shared by every concurrent refreshAuth call (see below) so the heartbeat
  // loop and the queue loop -- which run concurrently and can both
  // hit a 401 around the same moment, e.g. right after a session is revoked
  // from Settings -- never each present the refresh token independently. A
  // refresh token is single-use (server/src/db/repo.ts's sessionRepo.rotate);
  // the second caller to present an already-rotated-away one would trip the
  // server's replay detection and get the WHOLE session revoked (server/src/
  // routes/sessions.ts) -- worse than either caller just waiting for the
  // other's in-flight refresh to finish.
  let refreshInFlight: Promise<void> | null = null;

  // Rotates this worker's session and swaps authToken/refreshToken in place --
  // called reactively on a 401 from any session-authenticated call (see
  // withAuth below), never on a timer (see refreshWorkerSession's own doc
  // comment for why a fixed schedule isn't needed). Persists the rotated pair
  // immediately: the server's refresh-replay detection revokes the whole
  // session if a stale refresh token is ever presented again (server/src/
  // routes/sessions.ts), so a crash between rotating here and persisting would
  // strand this worker on a refresh token the server no longer accepts.
  async function refreshAuth(): Promise<void> {
    if (!sessionAuth || !refreshToken) throw new Error("session expired and no refresh token is available");
    if (refreshInFlight) return refreshInFlight;
    refreshInFlight = (async () => {
      let rotated;
      try {
        rotated = await refreshWorkerSession(config.url, refreshToken!);
      } catch (err) {
        // The refresh token itself is dead (expired after a long time offline,
        // or revoked): reconnect with the machine key, or -- if the owner
        // revoked this machine -- show a code and wait for their approval.
        if (err instanceof HttpError && err.status === 401) return reconnectAfterLostSession();
        throw err;
      }
      persistConfig({ session_token: rotated.session_token, refresh_token: rotated.refresh_token });
      authToken = rotated.session_token;
      refreshToken = rotated.refresh_token;
      log.info(`[worker ${config.worker_name}] session refreshed`);
    })();
    try {
      await refreshInFlight;
    } finally {
      refreshInFlight = null;
    }
  }

  // Wraps every session-authenticated outbound call with a single transparent
  // retry after refreshing on a 401 -- so a session that went stale while this
  // process was asleep/offline (past its sliding-expiry window, see
  // refreshWorkerSession's doc comment) self-heals on the very next call
  // instead of failing forever. A no-op passthrough under the Stage 1
  // shared-token path (sessionAuth false), where a 401 has nothing to refresh.
  async function withAuth<T>(fn: (token: string) => Promise<T>): Promise<T> {
    try {
      return await fn(authToken);
    } catch (err) {
      if (sessionAuth && err instanceof HttpError && err.status === 401) {
        await refreshAuth();
        return await fn(authToken);
      }
      throw err;
    }
  }

  return { withAuth, ensureAuthCredential, ensureMachineKeyRegistered, authToken: () => authToken };
}
