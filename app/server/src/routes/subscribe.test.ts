import { afterAll, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import { mkdtempSync, existsSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import Fastify, { type FastifyInstance } from "fastify";
import type { MailMessage } from "../mailer.js";
import { DailyCounter, EMAILS_PER_ADDRESS, SIGNUPS_PER_NETWORK, networkKey } from "../signup-limits.js";

const tmpDir = mkdtempSync(join(tmpdir(), "llamatoaster-subscribe-test-"));
process.env.DB_PATH = join(tmpDir, "test.db");
process.env.PUBLIC_URL = "https://llamatoaster.com";

let app: FastifyInstance;
let baseUrl: string;
let subscriberRepo: (typeof import("../db/betaRepo.js"))["subscriberRepo"];
let setMailSenderForTest: (typeof import("../mailer.js"))["setMailSenderForTest"];
let setBrevoSyncForTest: (typeof import("../mailer.js"))["setBrevoSyncForTest"];
const HEADERS = { "content-type": "application/json", origin: "https://llamatoaster.com" };
const sent: MailMessage[] = [];
const brevoEvents: Array<{ action: "subscribe" | "unsubscribe"; email: string }> = [];
let brevoShouldThrow = false;
let mailShouldThrow = false;

const FORM = { "content-type": "application/x-www-form-urlencoded" };

// What a person's browser does: open the emailed link, then press the page's button.
async function pressButton(path: string): Promise<Response> {
  const page = await (await fetch(`${baseUrl}${path}`)).text();
  const action = page.match(/<form method="post" action="([^"]+)"/)![1]!.replace(/&amp;/g, "&");
  const token = page.match(/name="token" value="([^"]+)"/)![1]!;
  return fetch(`${baseUrl}${action}`, {
    method: "POST",
    headers: FORM,
    body: new URLSearchParams({ token }).toString(),
  });
}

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

  // As behind nginx: each test can come from its own address.
  app = Fastify({ logger: false, trustProxy: ["127.0.0.1", "::1"] });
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
      headers: HEADERS,
      body: JSON.stringify({ email: "not-an-email" }),
    });
    expect(bad.status).toBe(400);
    expect(sent).toHaveLength(0);

    const bot = await fetch(`${baseUrl}/api/subscribe`, {
      method: "POST",
      headers: HEADERS,
      body: JSON.stringify({ email: "bot@example.com", company: "SpamCorp" }),
    });
    expect(bot.status).toBe(200);
    expect(sent).toHaveLength(0);
    expect(subscriberRepo.list()).toHaveLength(0);
  });

  it("completes subscribe -> confirm -> unsubscribe lifecycle and throttles repeat sends", async () => {
    const sub = await fetch(`${baseUrl}/api/subscribe`, {
      method: "POST",
      headers: HEADERS,
      body: JSON.stringify({ email: "Alice@Example.COM", source: "landing_family" }),
    });
    expect(sub.status).toBe(200);
    expect(sent).toHaveLength(1);
    expect(sent[0]!.to).toBe("alice@example.com");

    // Immediate repeat should be throttled (no second email).
    const repeat = await fetch(`${baseUrl}/api/subscribe`, {
      method: "POST",
      headers: HEADERS,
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

    const confirmed = await pressButton(confirmMatch![1]!);
    expect(confirmed.status).toBe(200);
    expect(await confirmed.text()).toContain("alice@example.com");
    expect(subscriberRepo.counts()).toEqual({ confirmed: 1, pending: 0, unsubscribed: 0 });
    expect(subscriberRepo.listConfirmedEmails()).toEqual(["alice@example.com"]);
    expect(brevoEvents).toEqual([{ action: "subscribe", email: "alice@example.com" }]);

    // Submitting an already-confirmed email sends nothing and keeps the same response shape.
    const again = await fetch(`${baseUrl}/api/subscribe`, {
      method: "POST",
      headers: HEADERS,
      body: JSON.stringify({ email: "alice@example.com" }),
    });
    expect(again.status).toBe(200);
    expect(sent).toHaveLength(1);

    // Unsubscribe works, updates counts, and syncs unsubscribe to Brevo.
    const unsub = await pressButton(unsubMatch![1]!);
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
        headers: HEADERS,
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
      headers: HEADERS,
      body: JSON.stringify({ email: "bob@example.com" }),
    });
    expect(sub.status).toBe(200);
    const confirmPath = sent[0]!.text.match(
      /https:\/\/llamatoaster\.com(\/api\/subscribe\/confirm\?token=[^\s]+)/
    )![1]!;
    const unsubPath = sent[0]!.text.match(
      /https:\/\/llamatoaster\.com(\/api\/subscribe\/unsubscribe\?token=[^\s]+)/
    )![1]!;

    const confirmed = await pressButton(confirmPath);
    expect(confirmed.status).toBe(200);
    expect(subscriberRepo.listConfirmedEmails()).toContain("bob@example.com");

    const unsub = await pressButton(unsubPath);
    expect(unsub.status).toBe(200);
    expect(subscriberRepo.listConfirmedEmails()).not.toContain("bob@example.com");
  });

  const post = (email: string, ip: string, headers: Record<string, string> = HEADERS) =>
    fetch(`${baseUrl}/api/subscribe`, {
      method: "POST",
      headers: { ...headers, "x-forwarded-for": ip },
      body: JSON.stringify({ email }),
    });

  it("turns away requests that don't come from the site's own page", async () => {
    const json = { "content-type": "application/json" };
    expect((await post("dave@example.com", "203.0.113.1", json)).status).toBe(403);
    expect((await post("dave@example.com", "203.0.113.1", { ...json, origin: "https://evil.example" })).status).toBe(
      403
    );
    expect((await post("dave@example.com", "203.0.113.1", { ...json, origin: "null" })).status).toBe(403);
    expect(sent).toHaveLength(0);
  });

  it("limits signups per network, and leaves other networks alone", async () => {
    for (let i = 0; i < SIGNUPS_PER_NETWORK; i++) {
      expect((await post(`net${i}@example.com`, `2001:db8:1:2::${i + 1}`)).status).toBe(200);
    }
    expect((await post("net-over@example.com", "2001:db8:1:2:ffff::1")).status).toBe(429);
    expect(sent).toHaveLength(SIGNUPS_PER_NETWORK);
    expect((await post("net-other@example.com", "2001:db8:1:3::1")).status).toBe(200);
  });

  it("limits emails to one address, and keeps the last link working", async () => {
    const { getDb } = await import("../db/migrate.js");
    for (let i = 0; i < EMAILS_PER_ADDRESS + 2; i++) {
      expect((await post("victim@example.com", `198.51.100.${i + 1}`)).status).toBe(200);
      getDb().prepare("UPDATE email_subscribers SET last_sent_at = 0 WHERE email = 'victim@example.com'").run();
    }
    expect(sent).toHaveLength(EMAILS_PER_ADDRESS);
    const path = sent.at(-1)!.text.match(/https:\/\/llamatoaster\.com(\/api\/subscribe\/confirm\?token=[^\s]+)/)![1]!;
    expect((await fetch(`${baseUrl}${path}`)).status).toBe(200);
  });

  it("stops sending at the daily total", async () => {
    process.env.SUBSCRIBE_DAILY_MAX = "1";
    try {
      expect((await post("late@example.com", "192.0.2.50")).status).toBe(503);
      expect(sent).toHaveLength(0);
    } finally {
      delete process.env.SUBSCRIBE_DAILY_MAX;
    }
  });
});

describe("signup limits", () => {
  it("groups IPv6 by /64 and keeps IPv4 whole", () => {
    expect(networkKey("203.0.113.7")).toBe("203.0.113.7");
    expect(networkKey("::ffff:203.0.113.7")).toBe("203.0.113.7");
    expect(networkKey("2001:db8::1")).toBe("2001:db8:0:0::/64");
    expect(networkKey("2001:0db8:0:0:1:2:3:4")).toBe("2001:db8:0:0::/64");
    expect(networkKey("::1")).toBe("0:0:0:0::/64");
  });

  it("starts over after a day", () => {
    const counter = new DailyCounter();
    counter.add("a", 1_000);
    expect(counter.add("a", 2_000)).toBe(2);
    expect(counter.get("a", 1_000 + 24 * 60 * 60 * 1000)).toBe(0);
  });
});

describe("confirm and unsubscribe links survive mail scanners", () => {
  let ip = 0;

  async function signup(email: string): Promise<{ confirmPath: string; unsubPath: string }> {
    ip += 1; // each signup from its own network, clear of the per-network limit
    const res = await fetch(`${baseUrl}/api/subscribe`, {
      method: "POST",
      headers: { ...HEADERS, "x-forwarded-for": `198.51.100.${ip}` },
      body: JSON.stringify({ email }),
    });
    expect(res.status).toBe(200);
    const text = sent.at(-1)!.text;
    return {
      confirmPath: text.match(/https:\/\/llamatoaster\.com(\/api\/subscribe\/confirm\?token=[^\s]+)/)![1]!,
      unsubPath: text.match(/https:\/\/llamatoaster\.com(\/api\/subscribe\/unsubscribe\?token=[^\s]+)/)![1]!,
    };
  }

  it("opening the confirm link changes nothing; the page's button confirms", async () => {
    const { confirmPath } = await signup("scan-confirm@example.com");
    const opened = await fetch(`${baseUrl}${confirmPath}`);
    expect(opened.status).toBe(200);
    expect(subscriberRepo.listConfirmedEmails()).not.toContain("scan-confirm@example.com");
    // A second scanner visit still leaves the link usable.
    await fetch(`${baseUrl}${confirmPath}`);

    const pressed = await pressButton(confirmPath);
    expect(pressed.status).toBe(200);
    expect(await pressed.text()).toContain("scan-confirm@example.com");
    expect(subscriberRepo.listConfirmedEmails()).toContain("scan-confirm@example.com");
  });

  it("opening the unsubscribe link changes nothing; the page's button unsubscribes", async () => {
    const { confirmPath, unsubPath } = await signup("scan-unsub@example.com");
    await pressButton(confirmPath);
    await fetch(`${baseUrl}${unsubPath}`);
    expect(subscriberRepo.listConfirmedEmails()).toContain("scan-unsub@example.com");

    expect((await pressButton(unsubPath)).status).toBe(200);
    expect(subscriberRepo.listConfirmedEmails()).not.toContain("scan-unsub@example.com");
  });

  it("takes the RFC 8058 one-click POST a mail client sends", async () => {
    const { confirmPath, unsubPath } = await signup("one-click@example.com");
    await pressButton(confirmPath);
    const res = await fetch(`${baseUrl}${unsubPath}`, {
      method: "POST",
      headers: FORM,
      body: "List-Unsubscribe=One-Click",
    });
    expect(res.status).toBe(200);
    expect(subscriberRepo.listConfirmedEmails()).not.toContain("one-click@example.com");
  });
});

describe("what the signup flow logs", () => {
  async function logsOfOneSignup(
    email: string,
    sender: () => Promise<{ delivered: boolean; transport: string }>
  ): Promise<string> {
    const lines: string[] = [];
    const logged = Fastify({ logger: { level: "info", stream: { write: (l: string) => void lines.push(l) } } });
    await logged.register((await import("./subscribe.js")).subscribeRoutes);
    setMailSenderForTest(sender as never);
    try {
      const res = await logged.inject({
        method: "POST",
        url: "/api/subscribe",
        headers: { ...HEADERS, origin: process.env.PUBLIC_URL!, "x-forwarded-for": "192.0.2.77" },
        payload: { email },
      });
      expect([200, 503]).toContain(res.statusCode);
    } finally {
      await logged.close();
      setMailSenderForTest(async (msg) => {
        sent.push(msg);
        return { delivered: true, transport: "custom" };
      });
    }
    return lines.join("");
  }

  // PUBLIC_URL is https://llamatoaster.com in this file, as in production.
  it("on a public site, logs neither the address nor a working confirm link when no mailer is set", async () => {
    const log = await logsOfOneSignup("private-person@example.org", async () => ({
      delivered: false,
      transport: "none",
    }));
    expect(log).toContain("mailer not configured");
    expect(log).not.toContain("private-person");
    expect(log).not.toContain("token=");
    expect(log).toContain("example.org");
  });

  it("on a local site, logs the confirm link so a developer can confirm without a mailer", async () => {
    vi.stubEnv("PUBLIC_URL", "http://localhost:8787");
    try {
      const log = await logsOfOneSignup("dev-person@example.org", async () => ({
        delivered: false,
        transport: "none",
      }));
      expect(log).toContain("http://localhost:8787/api/subscribe/confirm?token=");
      expect(log).not.toContain("dev-person");
    } finally {
      vi.unstubAllEnvs();
    }
  });

  it("logs a failed send by domain, not by address", async () => {
    const log = await logsOfOneSignup("failing-person@example.net", async () => {
      throw new Error("relay down");
    });
    expect(log).toContain("failed to send subscription confirmation email");
    expect(log).not.toContain("failing-person");
  });
});
