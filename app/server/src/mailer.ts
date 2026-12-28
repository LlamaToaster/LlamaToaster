import * as net from "node:net";
import * as tls from "node:tls";

export interface MailMessage {
  to: string;
  subject: string;
  text: string;
  html?: string;
  headers?: Record<string, string>;
}

export type MailSendResult =
  { delivered: true; transport: "brevo" | "resend" | "smtp" | "custom" } | { delivered: false; transport: "log" };

export type MailSender = (msg: MailMessage) => Promise<MailSendResult>;

export type BrevoSyncHook = (action: "subscribe" | "unsubscribe", email: string) => Promise<void>;

let customSender: MailSender | null = null;
let customBrevoSync: BrevoSyncHook | null = null;

export function setMailSenderForTest(sender: MailSender | null): void {
  customSender = sender;
}

export function setBrevoSyncForTest(hook: BrevoSyncHook | null): void {
  customBrevoSync = hook;
}

const DEFAULT_MAIL_FROM = "LlamaToaster <toast@llamatoaster.com>";

// The pm2 config keeps quotes from orchestrator.env as part of the value, so
// drop a pair that wraps the whole of it. An empty value means the default.
export function resolveMailFrom(raw = process.env.MAIL_FROM): string {
  const value = (raw ?? "")
    .trim()
    .replace(/^(["'])(.*)\1$/, "$2")
    .trim();
  return value || DEFAULT_MAIL_FROM;
}

function parseFromHeader(from: string): { name?: string; email: string } {
  const m = from.match(/^\s*"?([^"<]+?)"?\s*<([^>]+)>\s*$/);
  if (m) return { name: sanitizeHeader(m[1]!), email: sanitizeHeader(m[2]!) };
  return { email: sanitizeHeader(from) };
}

function sanitizeHeader(v: string): string {
  return v.replace(/[\r\n]+/g, " ").trim();
}

function extractAddress(from: string): string {
  const m = from.match(/<([^>]+)>/);
  return (m ? m[1] : from).trim();
}

function encodeBase64Lines(str: string): string {
  const b64 = Buffer.from(str, "utf8").toString("base64");
  return b64.replace(/.{1,76}/g, "$&\r\n").trimEnd();
}

function buildMimeMessage(from: string, msg: MailMessage): string {
  const boundary = `lt_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 10)}`;
  const lines: string[] = [
    `From: ${sanitizeHeader(from)}`,
    `To: ${sanitizeHeader(msg.to)}`,
    `Subject: =?UTF-8?B?${Buffer.from(sanitizeHeader(msg.subject), "utf8").toString("base64")}?=`,
    `Date: ${new Date().toUTCString()}`,
    `MIME-Version: 1.0`,
  ];
  if (msg.headers) {
    for (const [k, v] of Object.entries(msg.headers)) {
      lines.push(`${sanitizeHeader(k)}: ${sanitizeHeader(v)}`);
    }
  }
  if (msg.html) {
    lines.push(`Content-Type: multipart/alternative; boundary="${boundary}"`, "");
    lines.push(
      `--${boundary}`,
      `Content-Type: text/plain; charset=UTF-8`,
      `Content-Transfer-Encoding: base64`,
      "",
      encodeBase64Lines(msg.text),
      `--${boundary}`,
      `Content-Type: text/html; charset=UTF-8`,
      `Content-Transfer-Encoding: base64`,
      "",
      encodeBase64Lines(msg.html),
      `--${boundary}--`
    );
  } else {
    lines.push(
      `Content-Type: text/plain; charset=UTF-8`,
      `Content-Transfer-Encoding: base64`,
      "",
      encodeBase64Lines(msg.text)
    );
  }
  return lines.join("\r\n") + "\r\n";
}

function createLineReader(socket: net.Socket | tls.TLSSocket) {
  let buffer = "";
  const lines: string[] = [];
  let waiter: (() => void) | null = null;
  let closed = false;
  let error: Error | null = null;

  const wake = () => {
    const w = waiter;
    waiter = null;
    w?.();
  };

  const onData = (chunk: Buffer) => {
    buffer += chunk.toString("utf8");
    let idx: number;
    while ((idx = buffer.indexOf("\n")) !== -1) {
      const line = buffer.slice(0, idx).replace(/\r$/, "");
      buffer = buffer.slice(idx + 1);
      lines.push(line);
    }
    if (lines.length > 0) wake();
  };
  const onErr = (err: Error) => {
    error = err;
    closed = true;
    wake();
  };
  const onClose = () => {
    closed = true;
    wake();
  };

  socket.on("data", onData);
  socket.on("error", onErr);
  socket.on("close", onClose);

  async function readLine(timeoutMs: number): Promise<string> {
    while (lines.length === 0) {
      if (error) throw error;
      if (closed) throw new Error("SMTP connection closed unexpectedly");
      await new Promise<void>((resolve, reject) => {
        const t = setTimeout(() => {
          waiter = null;
          reject(new Error("SMTP response timed out"));
        }, timeoutMs);
        waiter = () => {
          clearTimeout(t);
          resolve();
        };
      });
    }
    return lines.shift()!;
  }

  async function readResponse(timeoutMs = 15_000): Promise<{ code: number; text: string }> {
    const collected: string[] = [];
    while (true) {
      const line = await readLine(timeoutMs);
      collected.push(line);
      if (/^\d{3} /.test(line) || /^\d{3}$/.test(line)) {
        return { code: Number(line.slice(0, 3)), text: collected.join("\n") };
      }
    }
  }

  function detach(): void {
    socket.off("data", onData);
    socket.off("error", onErr);
    socket.off("close", onClose);
  }

  return { readResponse, detach };
}

function expectCode(res: { code: number; text: string }, allowed: number[], step: string): void {
  if (!allowed.includes(res.code)) {
    throw new Error(`SMTP ${step} failed (${res.code}): ${res.text}`);
  }
}

function writeCmd(socket: net.Socket | tls.TLSSocket, line: string): Promise<void> {
  return new Promise((resolve, reject) => {
    socket.write(line + "\r\n", (err) => (err ? reject(err) : resolve()));
  });
}

// Connect and TLS-handshake limit; a server that accepts TCP but never
// answers would otherwise hold the request open forever.
function smtpTimeoutMs(): number {
  const raw = Number(process.env.SMTP_TIMEOUT_MS);
  return Number.isFinite(raw) && raw > 0 ? raw : 15_000;
}

// Waits for `event` on a socket, rejecting on error or after timeoutMs
// (the socket is destroyed then).
function waitForSocket(
  socket: net.Socket | tls.TLSSocket,
  event: "connect" | "secureConnect",
  timeoutMs: number,
  step: string
): Promise<void> {
  return new Promise<void>((resolve, reject) => {
    const done = (err?: Error) => {
      clearTimeout(timer);
      socket.off("error", onErr);
      socket.off(event, onReady);
      if (err) {
        socket.destroy();
        reject(err);
      } else resolve();
    };
    const onErr = (err: Error) => done(err);
    const onReady = () => done();
    const timer = setTimeout(() => done(new Error(`SMTP ${step} timed out after ${timeoutMs} ms`)), timeoutMs);
    socket.once("error", onErr);
    socket.once(event, onReady);
  });
}

async function sendViaSmtp(from: string, msg: MailMessage): Promise<void> {
  const host = process.env.SMTP_HOST!;
  const port = Number(process.env.SMTP_PORT ?? 587);
  const implicitTls = process.env.SMTP_SECURE === "true" || (process.env.SMTP_SECURE !== "false" && port === 465);
  const user = process.env.SMTP_USER ?? "";
  const pass = process.env.SMTP_PASS ?? "";
  const ehloHost = process.env.SMTP_EHLO_HOST ?? "llamatoaster.com";

  const timeoutMs = smtpTimeoutMs();

  let socket: net.Socket | tls.TLSSocket = implicitTls
    ? tls.connect({ host, port, servername: host })
    : net.connect({ host, port });
  // True once the connection is TLS: credentials are never sent before.
  let secure = implicitTls;

  await waitForSocket(socket, implicitTls ? "secureConnect" : "connect", timeoutMs, "connect");

  let reader = createLineReader(socket);
  try {
    expectCode(await reader.readResponse(), [220], "greeting");
    await writeCmd(socket, `EHLO ${ehloHost}`);
    let ehlo = await reader.readResponse();
    expectCode(ehlo, [250], "EHLO");

    if (!implicitTls && /\bSTARTTLS\b/i.test(ehlo.text)) {
      await writeCmd(socket, "STARTTLS");
      expectCode(await reader.readResponse(), [220], "STARTTLS");
      reader.detach();
      socket = tls.connect({ socket, servername: host });
      await waitForSocket(socket, "secureConnect", timeoutMs, "STARTTLS handshake");
      secure = true;
      reader = createLineReader(socket);
      await writeCmd(socket, `EHLO ${ehloHost}`);
      ehlo = await reader.readResponse();
      expectCode(ehlo, [250], "EHLO after STARTTLS");
    }

    if (user || pass) {
      // A server that does not offer STARTTLS (or a man in the middle that
      // stripped the line) would otherwise get the password in clear text.
      if (!secure)
        throw new Error("SMTP server did not offer STARTTLS; refusing to send credentials over a plain connection");
      if (/\bAUTH\b[^\n]*\bPLAIN\b/i.test(ehlo.text)) {
        const creds = Buffer.from(`\u0000${user}\u0000${pass}`, "utf8").toString("base64");
        await writeCmd(socket, `AUTH PLAIN ${creds}`);
        expectCode(await reader.readResponse(), [235], "AUTH PLAIN");
      } else {
        await writeCmd(socket, "AUTH LOGIN");
        expectCode(await reader.readResponse(), [334], "AUTH LOGIN");
        await writeCmd(socket, Buffer.from(user, "utf8").toString("base64"));
        expectCode(await reader.readResponse(), [334], "AUTH LOGIN user");
        await writeCmd(socket, Buffer.from(pass, "utf8").toString("base64"));
        expectCode(await reader.readResponse(), [235], "AUTH LOGIN pass");
      }
    }

    await writeCmd(socket, `MAIL FROM:<${extractAddress(from)}>`);
    expectCode(await reader.readResponse(), [250], "MAIL FROM");
    await writeCmd(socket, `RCPT TO:<${extractAddress(msg.to)}>`);
    expectCode(await reader.readResponse(), [250, 251], "RCPT TO");
    await writeCmd(socket, "DATA");
    expectCode(await reader.readResponse(), [354], "DATA");

    // RFC 5321 §4.5.2 dot-stuffing.
    const mime = buildMimeMessage(from, msg).replace(/^\./gm, "..");
    await new Promise<void>((resolve, reject) => {
      socket.write(mime + ".\r\n", (err) => (err ? reject(err) : resolve()));
    });
    expectCode(await reader.readResponse(), [250], "DATA end");

    await writeCmd(socket, "QUIT");
    await reader.readResponse().catch(() => {});
  } finally {
    reader.detach();
    socket.destroy();
  }
}

async function sendViaBrevo(from: string, msg: MailMessage): Promise<void> {
  const sender = parseFromHeader(from);
  const res = await fetch("https://api.brevo.com/v3/smtp/email", {
    method: "POST",
    signal: AbortSignal.timeout(15_000),
    headers: {
      "api-key": process.env.BREVO_API_KEY!,
      "content-type": "application/json",
      accept: "application/json",
    },
    body: JSON.stringify({
      sender,
      to: [{ email: msg.to }],
      subject: sanitizeHeader(msg.subject),
      textContent: msg.text,
      htmlContent: msg.html,
      headers: msg.headers,
    }),
  });
  if (!res.ok) {
    const body = await res.text().catch(() => "");
    throw new Error(`Brevo API error (${res.status}): ${body.slice(0, 200)}`);
  }
}

async function sendViaResend(from: string, msg: MailMessage): Promise<void> {
  const res = await fetch("https://api.resend.com/emails", {
    method: "POST",
    signal: AbortSignal.timeout(15_000),
    headers: {
      authorization: `Bearer ${process.env.RESEND_API_KEY}`,
      "content-type": "application/json",
    },
    body: JSON.stringify({
      from,
      to: [msg.to],
      subject: msg.subject,
      text: msg.text,
      html: msg.html,
      headers: msg.headers,
    }),
  });
  if (!res.ok) {
    const body = await res.text().catch(() => "");
    throw new Error(`Resend API error (${res.status}): ${body.slice(0, 200)}`);
  }
}

export function isMailerConfigured(): boolean {
  return Boolean(customSender || process.env.BREVO_API_KEY || process.env.RESEND_API_KEY || process.env.SMTP_HOST);
}

export async function sendMail(msg: MailMessage): Promise<MailSendResult> {
  if (customSender) return customSender(msg);

  const from = resolveMailFrom();
  if (process.env.BREVO_API_KEY) {
    await sendViaBrevo(from, msg);
    return { delivered: true, transport: "brevo" };
  }
  if (process.env.RESEND_API_KEY) {
    await sendViaResend(from, msg);
    return { delivered: true, transport: "resend" };
  }
  if (process.env.SMTP_HOST) {
    await sendViaSmtp(from, msg);
    return { delivered: true, transport: "smtp" };
  }
  return { delivered: false, transport: "log" };
}

function parsedBrevoListId(): number | null {
  const raw = process.env.BREVO_LIST_ID?.trim();
  if (!raw) return null;
  const id = Number.parseInt(raw, 10);
  return Number.isInteger(id) && id > 0 ? id : null;
}

// Syncs confirmed / unsubscribed contacts with a Brevo list when BREVO_API_KEY
// and BREVO_LIST_ID are configured. No-op otherwise (SQLite remains authoritative).
export async function syncBrevoSubscribe(email: string): Promise<void> {
  if (customBrevoSync) {
    await customBrevoSync("subscribe", email);
    return;
  }
  const apiKey = process.env.BREVO_API_KEY?.trim();
  const listId = parsedBrevoListId();
  if (!apiKey || !listId) return;

  const res = await fetch("https://api.brevo.com/v3/contacts", {
    method: "POST",
    signal: AbortSignal.timeout(10_000),
    headers: {
      "api-key": apiKey,
      "content-type": "application/json",
      accept: "application/json",
    },
    body: JSON.stringify({
      email,
      listIds: [listId],
      updateEnabled: true,
      emailBlacklisted: false,
    }),
  });
  if (!res.ok) {
    const body = await res.text().catch(() => "");
    throw new Error(`Brevo contact upsert failed (${res.status}): ${body.slice(0, 200)}`);
  }
}

export async function syncBrevoUnsubscribe(email: string): Promise<void> {
  if (customBrevoSync) {
    await customBrevoSync("unsubscribe", email);
    return;
  }
  const apiKey = process.env.BREVO_API_KEY?.trim();
  const listId = parsedBrevoListId();
  if (!apiKey || !listId) return;

  const res = await fetch(`https://api.brevo.com/v3/contacts/${encodeURIComponent(email)}`, {
    method: "PUT",
    signal: AbortSignal.timeout(10_000),
    headers: {
      "api-key": apiKey,
      "content-type": "application/json",
      accept: "application/json",
    },
    body: JSON.stringify({
      emailBlacklisted: true,
      unlinkListIds: [listId],
    }),
  });
  // 404 means the contact was never synced to Brevo (e.g. unsubscribed before confirming).
  if (!res.ok && res.status !== 404) {
    const body = await res.text().catch(() => "");
    throw new Error(`Brevo contact unsubscribe failed (${res.status}): ${body.slice(0, 200)}`);
  }
}
