import { randomBytes } from "node:crypto";
import type { FastifyInstance } from "fastify";
import { subscriberRepo } from "../db/betaRepo.js";
import { hashToken } from "../session.js";
import { sendMail, syncBrevoSubscribe, syncBrevoUnsubscribe } from "../mailer.js";

const CONFIRM_TTL_MS = 24 * 60 * 60 * 1000;
const EMAIL_RE = /^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/;

function publicOrigin(): string {
  return (process.env.PUBLIC_URL ?? "https://llamatoaster.com").replace(/\/+$/, "");
}

function escapeHtml(s: string): string {
  return s
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// Standalone confirmation/unsubscribe landing view, styled in LlamaToaster's
// Toast dark palette with zero external assets (strict CSP compatible).
function renderStatusPage(title: string, heading: string, body: string, ctaHref = "/", ctaLabel = "Back to llamatoaster.com"): string {
  return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex, nofollow">
<title>${escapeHtml(title)} — LlamaToaster</title>
<style>
  body { margin: 0; min-height: 100vh; display: grid; place-items: center; padding: 24px;
    background: #13100c; color: #f2ece3; font: 16px/1.6 system-ui, -apple-system, sans-serif; }
  main { max-width: 460px; width: 100%; background: #1c1813; border: 1px solid #352e24;
    border-radius: 12px; padding: 28px 26px; }
  h1 { margin: 0 0 10px; font-size: 22px; line-height: 1.25; color: #f2ece3; }
  p { margin: 0 0 18px; color: #c7bdb0; }
  a { display: inline-block; padding: 10px 16px; border-radius: 8px; background: #e89b3c;
    color: #13100c; font-weight: 600; text-decoration: none; font-size: 14px; }
  a:hover { opacity: .92; }
</style>
</head>
<body>
  <main>
    <h1>${escapeHtml(heading)}</h1>
    <p>${escapeHtml(body)}</p>
    <a href="${escapeHtml(ctaHref)}">${escapeHtml(ctaLabel)}</a>
  </main>
</body>
</html>`;
}

export async function subscribeRoutes(app: FastifyInstance): Promise<void> {
  // Public double opt-in signup endpoint called by the landing page form.
  app.post<{ Body: { email?: unknown; company?: unknown; source?: unknown } }>(
    "/api/subscribe",
    {
      bodyLimit: 2_048,
      config: { rateLimit: { max: 5, timeWindow: "1 minute" } },
    },
    async (req, reply) => {
      const body = (req.body ?? {}) as { email?: unknown; company?: unknown; source?: unknown };

      // Honeypot field: bots fill hidden inputs; silently accept without touching DB or mail.
      if (typeof body.company === "string" && body.company.trim().length > 0) {
        return { ok: true, message: "Check your inbox to confirm your email address." };
      }

      const rawEmail = typeof body.email === "string" ? body.email.trim().toLowerCase() : "";
      if (!rawEmail || rawEmail.length > 254 || !EMAIL_RE.test(rawEmail)) {
        return reply.code(400).send({ ok: false, error: "Please enter a valid email address." });
      }

      const source =
        typeof body.source === "string" && body.source.trim().length > 0
          ? body.source.trim().slice(0, 64)
          : "landing";

      const confirmToken = randomBytes(32).toString("base64url");
      const unsubscribeToken = randomBytes(32).toString("base64url");
      const outcome = subscriberRepo.upsertPending({
        email: rawEmail,
        source,
        confirmTokenHash: hashToken(confirmToken),
        confirmExpiresAt: Date.now() + CONFIRM_TTL_MS,
        unsubscribeTokenHash: hashToken(unsubscribeToken),
      });

      // Return the exact same user-facing response for new, pending, and already-confirmed
      // addresses so this endpoint cannot be used to enumerate subscribers.
      if (outcome.action === "send") {
        const origin = publicOrigin();
        const confirmUrl = `${origin}/api/subscribe/confirm?token=${encodeURIComponent(confirmToken)}`;
        const unsubUrl = `${origin}/api/subscribe/unsubscribe?token=${encodeURIComponent(unsubscribeToken)}`;
        try {
          const result = await sendMail({
            to: rawEmail,
            subject: "Confirm your LlamaToaster updates",
            text:
              `Confirm your email address to receive LlamaToaster release updates and closed-beta invites:\n\n` +
              `${confirmUrl}\n\n` +
              `This link expires in 24 hours. If you didn't request this, you can safely ignore this email.\n\n` +
              `Unsubscribe anytime: ${unsubUrl}\n`,
            html:
              `<p>Confirm your email address to receive LlamaToaster release updates and closed-beta invites:</p>` +
              `<p><a href="${escapeHtml(confirmUrl)}">Confirm email address</a></p>` +
              `<p style="color:#666;font-size:13px">This link expires in 24 hours. If you didn't request this, you can ignore this email.</p>` +
              `<p style="color:#666;font-size:12px"><a href="${escapeHtml(unsubUrl)}">Unsubscribe</a></p>`,
            headers: {
              "List-Unsubscribe": `<${unsubUrl}>`,
              "List-Unsubscribe-Post": "List-Unsubscribe=One-Click",
            },
          });
          if (!result.delivered) {
            req.log.warn(
              { email: rawEmail, confirmUrl },
              "mailer not configured (set SMTP_HOST or RESEND_API_KEY) -- confirmation URL logged only"
            );
          }
        } catch (err) {
          subscriberRepo.markSendFailed(hashToken(confirmToken));
          req.log.error(
            { email: rawEmail, error: err instanceof Error ? err.message : String(err) },
            "failed to send subscription confirmation email"
          );
          return reply.code(503).send({
            ok: false,
            error: "Couldn't send the confirmation email right now. Please try again in a moment.",
          });
        }
      }

      return { ok: true, message: "Check your inbox to confirm your email address." };
    }
  );

  app.get<{ Querystring: { token?: string } }>(
    "/api/subscribe/confirm",
    { config: { rateLimit: { max: 20, timeWindow: "1 minute" } } },
    async (req, reply) => {
      const token = typeof req.query.token === "string" ? req.query.token.trim() : "";
      if (!token) {
        reply.code(400);
        return reply
          .type("text/html; charset=utf-8")
          .send(renderStatusPage("Invalid link", "Missing confirmation link", "This confirmation link is incomplete. Please submit your email again on the home page.", "/#family"));
      }
      const res = subscriberRepo.confirmByTokenHash(hashToken(token));
      if (!res.ok) {
        reply.code(res.reason === "expired" ? 410 : 400);
        const heading = res.reason === "expired" ? "Confirmation link expired" : "Link already used or invalid";
        const body =
          res.reason === "expired"
            ? "This link expired after 24 hours. Enter your email again on llamatoaster.com to receive a fresh confirmation link."
            : "This confirmation link is no longer valid — you may already be confirmed. You can always re-enter your email on the home page.";
        return reply
          .type("text/html; charset=utf-8")
          .send(renderStatusPage(heading, heading, body, "/#family"));
      }
      // Best-effort sync to Brevo Contacts list: SQLite is already confirmed, so a
      // transient Brevo API outage must not fail the user's confirmation page.
      try {
        await syncBrevoSubscribe(res.email);
      } catch (err) {
        req.log.warn(
          { email: res.email, error: err instanceof Error ? err.message : String(err) },
          "Brevo subscribe list sync failed (subscriber still confirmed in SQLite)"
        );
      }
      return reply
        .type("text/html; charset=utf-8")
        .send(
          renderStatusPage(
            "Email confirmed",
            "You’re on the list",
            `Confirmed ${res.email}. We’ll only email you for LlamaToaster release updates and closed-beta invites.`
          )
        );
    }
  );

  const handleUnsubscribe = async (
    req: import("fastify").FastifyRequest,
    tokenRaw: unknown,
    reply: import("fastify").FastifyReply
  ) => {
    const token = typeof tokenRaw === "string" ? tokenRaw.trim() : "";
    if (token) {
      const unsub = subscriberRepo.unsubscribeByTokenHash(hashToken(token));
      if (unsub.ok) {
        try {
          await syncBrevoUnsubscribe(unsub.email);
        } catch (err) {
          req.log.warn(
            { email: unsub.email, error: err instanceof Error ? err.message : String(err) },
            "Brevo unsubscribe sync failed (subscriber still unsubscribed in SQLite)"
          );
        }
      }
    }
    return reply
      .type("text/html; charset=utf-8")
      .send(
        renderStatusPage(
          "Unsubscribed",
          "You’re unsubscribed",
          "You won’t receive any more update emails from LlamaToaster."
        )
      );
  };

  app.get<{ Querystring: { token?: string } }>(
    "/api/subscribe/unsubscribe",
    { config: { rateLimit: { max: 20, timeWindow: "1 minute" } } },
    async (req, reply) => handleUnsubscribe(req, req.query.token, reply)
  );

  // RFC 8058 one-click unsubscribe POST (mail clients send this directly).
  app.post<{ Querystring: { token?: string } }>(
    "/api/subscribe/unsubscribe",
    { config: { rateLimit: { max: 20, timeWindow: "1 minute" } } },
    async (req, reply) => handleUnsubscribe(req, req.query.token, reply)
  );
}
