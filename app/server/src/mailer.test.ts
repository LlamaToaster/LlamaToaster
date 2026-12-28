import { createServer, type AddressInfo, type Socket } from "node:net";
import { afterEach, describe, expect, it, vi } from "vitest";
import { resolveMailFrom, sendMail } from "./mailer.js";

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
  opts: { silent?: boolean } = {}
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
