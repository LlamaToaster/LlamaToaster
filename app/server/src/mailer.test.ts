import { createServer, type AddressInfo, type Socket } from "node:net";
import { afterEach, describe, expect, it, vi } from "vitest";
import { resolveMailFrom, sendMail, syncBrevoSubscribe, syncBrevoUnsubscribe } from "./mailer.js";

const DEFAULT = "LlamaToaster <toast@llamatoaster.com>";

afterEach(() => {
  vi.unstubAllEnvs();
  vi.unstubAllGlobals();
});

describe("resolveMailFrom", () => {
  it("drops quotes around the whole value only", () => {
    expect(resolveMailFrom('"Toast <a@example.com>"')).toBe("Toast <a@example.com>");
    expect(resolveMailFrom("'a@example.com'")).toBe("a@example.com");
    expect(resolveMailFrom('"Toast" <a@example.com>')).toBe('"Toast" <a@example.com>');
  });

  it("falls back to the default when empty", () => {
    expect(resolveMailFrom("")).toBe(DEFAULT);
    expect(resolveMailFrom('""')).toBe(DEFAULT);
  });

  it("gives Brevo a valid sender for a quoted MAIL_FROM", async () => {
    const fetchMock = vi.fn(async (_url: string, _init: RequestInit) => new Response("{}", { status: 201 }));
    vi.stubGlobal("fetch", fetchMock);
    vi.stubEnv("BREVO_API_KEY", "test");
    vi.stubEnv("MAIL_FROM", `"${DEFAULT}"`);

    await sendMail({ to: "a@example.com", subject: "s", text: "t" });

    const body = JSON.parse(String(fetchMock.mock.calls[0]![1].body));
    expect(body.sender).toEqual({ name: "LlamaToaster", email: "toast@llamatoaster.com" });
  });
});

// A plain-TCP SMTP server that never offers STARTTLS (as one with the line
// stripped by a man in the middle looks), recording every command it gets.
async function plainSmtpServer(
  opts: { silent?: boolean; rejectRcpt?: boolean } = {}
): Promise<{ port: number; commands: string[]; close: () => Promise<void> }> {
  const commands: string[] = [];
  const sockets = new Set<Socket>();
  const server = createServer((socket) => {
    sockets.add(socket);
    if (opts.silent) return; // accepts the connection, never answers
    socket.write("220 fake ESMTP\r\n");
    let buf = "";
    socket.on("data", (d) => {
      buf += d.toString("utf8");
      let i: number;
      while ((i = buf.indexOf("\r\n")) !== -1) {
        const line = buf.slice(0, i);
        buf = buf.slice(i + 2);
        commands.push(line);
        if (/^EHLO/i.test(line)) socket.write("250-fake\r\n250 AUTH PLAIN LOGIN\r\n");
        else if (/^AUTH/i.test(line)) socket.write("235 ok\r\n");
        else if (/^DATA/i.test(line)) socket.write("354 go\r\n");
        else if (line === ".") socket.write("250 queued\r\n");
        else if (/^QUIT/i.test(line)) socket.end("221 bye\r\n");
        else if (opts.rejectRcpt && /^RCPT/i.test(line)) socket.write("550 no such user\r\n");
        else if (/^(MAIL|RCPT)/i.test(line)) socket.write("250 ok\r\n");
      }
    });
    socket.on("error", () => undefined);
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const port = (server.address() as AddressInfo).port;
  return {
    port,
    commands,
    close: () =>
      new Promise<void>((resolve) => {
        for (const s of sockets) s.destroy();
        server.close(() => resolve());
      }),
  };
}

describe("SMTP transport", () => {
  it("refuses to send credentials over a connection that never became TLS", async () => {
    const smtp = await plainSmtpServer();
    try {
      vi.stubEnv("SMTP_HOST", "127.0.0.1");
      vi.stubEnv("SMTP_PORT", String(smtp.port));
      vi.stubEnv("SMTP_SECURE", "false");
      vi.stubEnv("SMTP_USER", "user");
      vi.stubEnv("SMTP_PASS", "secret");
      await expect(sendMail({ to: "a@example.com", subject: "s", text: "t" })).rejects.toThrow(/STARTTLS/);
      expect(smtp.commands.some((c) => /^AUTH/i.test(c))).toBe(false);
    } finally {
      await smtp.close();
    }
  });

  it("still sends without credentials on a plain connection (a local relay)", async () => {
    const smtp = await plainSmtpServer();
    try {
      vi.stubEnv("SMTP_HOST", "127.0.0.1");
      vi.stubEnv("SMTP_PORT", String(smtp.port));
      vi.stubEnv("SMTP_SECURE", "false");
      await expect(sendMail({ to: "a@example.com", subject: "s", text: "t" })).resolves.toEqual({
        delivered: true,
        transport: "smtp",
      });
      expect(smtp.commands).toContain("RCPT TO:<a@example.com>");
    } finally {
      await smtp.close();
    }
  });

  it("sends text and HTML as one multipart message, with line breaks in headers flattened", async () => {
    const smtp = await plainSmtpServer();
    try {
      vi.stubEnv("SMTP_HOST", "127.0.0.1");
      vi.stubEnv("SMTP_PORT", String(smtp.port));
      vi.stubEnv("SMTP_SECURE", "false");
      vi.stubEnv("MAIL_FROM", "Toast <toast@example.com>");
      await sendMail({
        to: "a@example.com",
        subject: "Hello\r\nBcc: evil@example.com",
        text: "plain body",
        html: "<p>html body</p>",
        headers: { "List-Unsubscribe": "<https://example.com/u>\r\nBcc: evil@example.com" },
      });
      expect(smtp.commands).toContain("MAIL FROM:<toast@example.com>");
      const data = smtp.commands.slice(smtp.commands.indexOf("DATA") + 1, smtp.commands.lastIndexOf("."));
      expect(data.some((l) => /^Bcc:/i.test(l))).toBe(false);
      expect(data).toContain("List-Unsubscribe: <https://example.com/u> Bcc: evil@example.com");
      const subject = /^Subject: =\?UTF-8\?B\?(.+)\?=$/.exec(data.find((l) => l.startsWith("Subject:"))!)![1]!;
      expect(Buffer.from(subject, "base64").toString("utf8")).toBe("Hello Bcc: evil@example.com");
      expect(data.some((l) => l.startsWith("Content-Type: multipart/alternative"))).toBe(true);
      const parts = data
        .filter((l) => /^[A-Za-z0-9+/=]+$/.test(l) && l.length > 8)
        .map((l) => Buffer.from(l, "base64").toString("utf8"));
      expect(parts).toEqual(["plain body", "<p>html body</p>"]);
    } finally {
      await smtp.close();
    }
  });

  it("fails the send when the server refuses the recipient", async () => {
    const smtp = await plainSmtpServer({ rejectRcpt: true });
    try {
      vi.stubEnv("SMTP_HOST", "127.0.0.1");
      vi.stubEnv("SMTP_PORT", String(smtp.port));
      vi.stubEnv("SMTP_SECURE", "false");
      await expect(sendMail({ to: "a@example.com", subject: "s", text: "t" })).rejects.toThrow(
        /RCPT TO failed \(550\)/
      );
      expect(smtp.commands).not.toContain("DATA");
    } finally {
      await smtp.close();
    }
  });

  it("gives up on a TLS handshake that never completes", async () => {
    const smtp = await plainSmtpServer({ silent: true });
    try {
      vi.stubEnv("SMTP_HOST", "127.0.0.1");
      vi.stubEnv("SMTP_PORT", String(smtp.port));
      vi.stubEnv("SMTP_SECURE", "true");
      vi.stubEnv("SMTP_TIMEOUT_MS", "300");
      await expect(sendMail({ to: "a@example.com", subject: "s", text: "t" })).rejects.toThrow(/timed out/);
    } finally {
      await smtp.close();
    }
  }, 5_000);
});

describe("HTTP mail APIs", () => {
  function noTransport() {
    vi.stubEnv("BREVO_API_KEY", "");
    vi.stubEnv("RESEND_API_KEY", "");
    vi.stubEnv("SMTP_HOST", "");
  }

  it("sends through Resend when that is the key configured", async () => {
    noTransport();
    vi.stubEnv("RESEND_API_KEY", "re_test");
    const fetchMock = vi.fn(async (_url: string, _init: RequestInit) => new Response("{}", { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);

    await expect(sendMail({ to: "a@example.com", subject: "s", text: "t", html: "<p>t</p>" })).resolves.toEqual({
      delivered: true,
      transport: "resend",
    });
    const [url, init] = fetchMock.mock.calls[0]!;
    expect(url).toBe("https://api.resend.com/emails");
    expect((init.headers as Record<string, string>).authorization).toBe("Bearer re_test");
    expect(JSON.parse(String(init.body))).toMatchObject({ to: ["a@example.com"], subject: "s", html: "<p>t</p>" });
  });

  it("turns an API error into a failed send, for Resend and Brevo alike", async () => {
    noTransport();
    vi.stubGlobal("fetch", async () => new Response("bad sender", { status: 422 }));
    vi.stubEnv("RESEND_API_KEY", "re_test");
    await expect(sendMail({ to: "a@example.com", subject: "s", text: "t" })).rejects.toThrow(
      "Resend API error (422): bad sender"
    );
    vi.stubEnv("BREVO_API_KEY", "brevo_test");
    await expect(sendMail({ to: "a@example.com", subject: "s", text: "t" })).rejects.toThrow(
      "Brevo API error (422): bad sender"
    );
  });

  it("with nothing configured, delivers nothing and says the message went to the log", async () => {
    noTransport();
    const fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);
    await expect(sendMail({ to: "a@example.com", subject: "s", text: "t" })).resolves.toEqual({
      delivered: false,
      transport: "log",
    });
    expect(fetchMock).not.toHaveBeenCalled();
  });
});

describe("Brevo contact list sync", () => {
  it("adds a confirmed address to the list and takes an unsubscribed one off it", async () => {
    vi.stubEnv("BREVO_API_KEY", "brevo_test");
    vi.stubEnv("BREVO_LIST_ID", "7");
    const fetchMock = vi.fn(async (_url: string, _init: RequestInit) => new Response("{}", { status: 201 }));
    vi.stubGlobal("fetch", fetchMock);

    await syncBrevoSubscribe("a@example.com");
    await syncBrevoUnsubscribe("a@example.com");

    const [subUrl, subInit] = fetchMock.mock.calls[0]!;
    expect(subUrl).toBe("https://api.brevo.com/v3/contacts");
    expect(subInit.method).toBe("POST");
    expect(JSON.parse(String(subInit.body))).toMatchObject({ email: "a@example.com", listIds: [7] });
    const [unsubUrl, unsubInit] = fetchMock.mock.calls[1]!;
    expect(unsubUrl).toBe("https://api.brevo.com/v3/contacts/a%40example.com");
    expect(unsubInit.method).toBe("PUT");
    expect(JSON.parse(String(unsubInit.body))).toEqual({ emailBlacklisted: true, unlinkListIds: [7] });
  });

  it("treats an address Brevo never had as already unsubscribed, and reports other errors", async () => {
    vi.stubEnv("BREVO_API_KEY", "brevo_test");
    vi.stubEnv("BREVO_LIST_ID", "7");
    vi.stubGlobal("fetch", async () => new Response("not found", { status: 404 }));
    await expect(syncBrevoUnsubscribe("a@example.com")).resolves.toBeUndefined();
    vi.stubGlobal("fetch", async () => new Response("down", { status: 503 }));
    await expect(syncBrevoUnsubscribe("a@example.com")).rejects.toThrow("Brevo contact unsubscribe failed (503)");
    await expect(syncBrevoSubscribe("a@example.com")).rejects.toThrow("Brevo contact upsert failed (503)");
  });

  it("does nothing without a key or with a list id that isn't a positive number", async () => {
    const fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);
    vi.stubEnv("BREVO_API_KEY", "brevo_test");
    for (const listId of ["", "abc", "0", "-3"]) {
      vi.stubEnv("BREVO_LIST_ID", listId);
      await syncBrevoSubscribe("a@example.com");
      await syncBrevoUnsubscribe("a@example.com");
    }
    vi.stubEnv("BREVO_API_KEY", "");
    vi.stubEnv("BREVO_LIST_ID", "7");
    await syncBrevoSubscribe("a@example.com");
    expect(fetchMock).not.toHaveBeenCalled();
  });
});
