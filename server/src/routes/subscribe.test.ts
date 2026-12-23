import { afterAll, beforeAll, beforeEach, describe, expect, it } from "vitest";
import { mkdtempSync, existsSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import Fastify, { type FastifyInstance } from "fastify";
import type { MailMessage } from "../mailer.js";

const tmpDir = mkdtempSync(join(tmpdir(), "llamatoaster-subscribe-test-"));
process.env.DB_PATH = join(tmpDir, "test.db");
process.env.PUBLIC_URL = "https://llamatoaster.com";

let app: FastifyInstance;
let baseUrl: string;
let subscriberRepo: typeof import("../db/betaRepo.js")["subscriberRepo"];
let setMailSenderForTest: typeof import("../mailer.js")["setMailSenderForTest"];
let setBrevoSyncForTest: typeof import("../mailer.js")["setBrevoSyncForTest"];
const sent: MailMessage[] = [];
const brevoEvents: Array<{ action: "subscribe" | "unsubscribe"; email: string }> = [];
let brevoShouldThrow = false;
let mailShouldThrow = false;

beforeAll(async () => {
  ({ subscriberRepo } = await import("../db/betaRepo.js"));
  ({ setMailSenderForTest, setBrevoSyncForTest } = await import("../mailer.js"));
  const { subscribeRoutes } = await import("./subscribe.js");

  setMailSenderForTest(async (msg) => {
    if (mailShouldThrow) throw new Error("simulated mail outage");
    sent.push(msg);
    return { delivered: true, transport: "custom" };
  });
  setBrevoSyncForTest(async (action, email) => {
    if (brevoShouldThrow) throw new Error("simulated Brevo outage");
    brevoEvents.push({ action, email });
  });

  app = Fastify({ logger: false });
  await app.register(subscribeRoutes);
  await app.listen({ port: 0, host: "127.0.0.1" });
  const addr = app.server.address();
  if (!addr || typeof addr === "string") throw new Error("expected TCP address");
  baseUrl = `http://127.0.0.1:${addr.port}`;
});

beforeEach(() => {
  sent.length = 0;
  brevoEvents.length = 0;
  brevoShouldThrow = false;
  mailShouldThrow = false;
});

afterAll(async () => {
  setMailSenderForTest(null);
  setBrevoSyncForTest(null);
  await app.close();
  try {
    if (existsSync(tmpDir)) rmSync(tmpDir, { recursive: true, force: true });
  } catch {
    /* ignore */
  }
});

describe("double opt-in email subscription", () => {
  it("validates email syntax and ignores honeypot submissions", async () => {
    const bad = await fetch(`${baseUrl}/api/subscribe`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ email: "not-an-email" }),
    });
    expect(bad.status).toBe(400);
    expect(sent).toHaveLength(0);

    const bot = await fetch(`${baseUrl}/api/subscribe`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ email: "bot@example.com", company: "SpamCorp" }),
    });
    expect(bot.status).toBe(200);
    expect(sent).toHaveLength(0);
    expect(subscriberRepo.list()).toHaveLength(0);
  });

  it("completes subscribe -> confirm -> unsubscribe lifecycle and throttles repeat sends", async () => {
    const sub = await fetch(`${baseUrl}/api/subscribe`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ email: "Alice@Example.COM", source: "landing_family" }),
    });
    expect(sub.status).toBe(200);
    expect(sent).toHaveLength(1);
    expect(sent[0]!.to).toBe("alice@example.com");

    // Immediate repeat should be throttled (no second email).
    const repeat = await fetch(`${baseUrl}/api/subscribe`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ email: "alice@example.com" }),
    });
    expect(repeat.status).toBe(200);
    expect(sent).toHaveLength(1);

    const confirmMatch = sent[0]!.text.match(/https:\/\/llamatoaster\.com(\/api\/subscribe\/confirm\?token=[^\s]+)/);
    const unsubMatch = sent[0]!.text.match(/https:\/\/llamatoaster\.com(\/api\/subscribe\/unsubscribe\?token=[^\s]+)/);
    expect(confirmMatch).toBeTruthy();
    expect(unsubMatch).toBeTruthy();

    expect(subscriberRepo.counts()).toEqual({ confirmed: 0, pending: 1, unsubscribed: 0 });
    expect(brevoEvents).toEqual([]); // never synced before double opt-in confirm

    const confirmed = await fetch(`${baseUrl}${confirmMatch![1]}`);
    expect(confirmed.status).toBe(200);
    expect(await confirmed.text()).toContain("alice@example.com");
    expect(subscriberRepo.counts()).toEqual({ confirmed: 1, pending: 0, unsubscribed: 0 });
    expect(subscriberRepo.listConfirmedEmails()).toEqual(["alice@example.com"]);
    expect(brevoEvents).toEqual([{ action: "subscribe", email: "alice@example.com" }]);

    // Submitting an already-confirmed email sends nothing and keeps the same response shape.
    const again = await fetch(`${baseUrl}/api/subscribe`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ email: "alice@example.com" }),
    });
    expect(again.status).toBe(200);
    expect(sent).toHaveLength(1);

    // Unsubscribe works, updates counts, and syncs unsubscribe to Brevo.
    const unsub = await fetch(`${baseUrl}${unsubMatch![1]}`);
    expect(unsub.status).toBe(200);
    expect(subscriberRepo.counts()).toEqual({ confirmed: 0, pending: 0, unsubscribed: 1 });
    expect(brevoEvents).toEqual([
      { action: "subscribe", email: "alice@example.com" },
      { action: "unsubscribe", email: "alice@example.com" },
    ]);
  });

  it("sends again right away after a failed send", async () => {
    const subscribe = () =>
      fetch(`${baseUrl}/api/subscribe`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ email: "carol@example.com" }),
      });

    mailShouldThrow = true;
    expect((await subscribe()).status).toBe(503);
    expect((await subscribe()).status).toBe(503);

    mailShouldThrow = false;
    expect((await subscribe()).status).toBe(200);
    expect(sent).toHaveLength(1);

    // The cooldown applies again once an email has gone out.
    expect((await subscribe()).status).toBe(200);
    expect(sent).toHaveLength(1);
  });

  it("still confirms and unsubscribes in SQLite even if Brevo API sync fails transiently", async () => {
    brevoShouldThrow = true;
    const sub = await fetch(`${baseUrl}/api/subscribe`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ email: "bob@example.com" }),
    });
    expect(sub.status).toBe(200);
    const confirmPath = sent[0]!.text.match(/https:\/\/llamatoaster\.com(\/api\/subscribe\/confirm\?token=[^\s]+)/)![1]!;
    const unsubPath = sent[0]!.text.match(/https:\/\/llamatoaster\.com(\/api\/subscribe\/unsubscribe\?token=[^\s]+)/)![1]!;

    const confirmed = await fetch(`${baseUrl}${confirmPath}`);
    expect(confirmed.status).toBe(200);
    expect(subscriberRepo.listConfirmedEmails()).toContain("bob@example.com");

    const unsub = await fetch(`${baseUrl}${unsubPath}`);
    expect(unsub.status).toBe(200);
    expect(subscriberRepo.listConfirmedEmails()).not.toContain("bob@example.com");
  });
});
