import { randomBytes } from "node:crypto";
import type { FastifyInstance, FastifyReply, FastifyRequest } from "fastify";
import { subscriberRepo } from "../db/betaRepo.js";
import { hashToken } from "../session.js";
import { confirmEmail } from "../confirmEmail.js";
import { escapeHtml } from "../escapeHtml.js";
import {
  DailyCounter,
  EMAILS_PER_ADDRESS,
  SIGNUPS_PER_NETWORK,
  emailsTotal,
  isOwnOrigin,
  networkKey,
} from "../signup-limits.js";
import { sendMail, syncBrevoSubscribe, syncBrevoUnsubscribe } from "../mailer.js";

const CONFIRM_TTL_MS = 24 * 60 * 60 * 1000;
const SENT_MESSAGE = "Check your inbox to confirm your email address. Nothing there? Look in spam.";
const EMAIL_RE = /^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/;

// Logs name a subscriber by domain only: enough to spot a provider that
// bounces, without writing the list of addresses into the server's logs.
function emailDomain(email: string): string {
  return email.slice(email.lastIndexOf("@") + 1).toLowerCase();
}

function isLocalOrigin(origin: string): boolean {
  try {
    const host = new URL(origin).hostname;
    return (
      host === "localhost" ||
      host === "127.0.0.1" ||
      host === "[::1]" ||
      host.endsWith(".localhost") ||
      host.endsWith(".test")
    );
  } catch {
    return false;
  }
}

function publicOrigin(): string {
  return (process.env.PUBLIC_URL ?? "https://llamatoaster.com").replace(/\/+$/, "");
}

// Standalone confirmation/unsubscribe landing view, styled in LlamaToaster's
// Toast dark palette with zero external assets (strict CSP compatible).
// With `button`, the page carries a form that POSTs the token instead of the
// home link: the state change happens only when a person presses it.
function renderStatusPage(
  title: string,
  heading: string,
  body: string,
  ctaHref = "/",
  ctaLabel = "Back to llamatoaster.com",
  button?: { action: string; token: string; label: string }
): string {
  const cta = button
    ? `<form method="post" action="${escapeHtml(button.action)}">
      <input type="hidden" name="token" value="${escapeHtml(button.token)}">
      <button type="submit">${escapeHtml(button.label)}</button>
    </form>`
    : `<a href="${escapeHtml(ctaHref)}">${escapeHtml(ctaLabel)}</a>`;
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
  a, button { display: inline-block; padding: 10px 16px; border: 0; border-radius: 8px; background: #e89b3c;
    color: #13100c; font: 600 14px/1.6 system-ui, -apple-system, sans-serif; text-decoration: none; cursor: pointer; }
  a:hover, button:hover { opacity: .92; }
  form { margin: 0; }
</style>
</head>
<body>
  <main>
    <h1>${escapeHtml(heading)}</h1>
    <p>${escapeHtml(body)}</p>
    ${cta}
  </main>
</body>
</html>`;
}

// The token of a confirm/unsubscribe POST: the page's form sends it in the
// body, an RFC 8058 one-click POST in the List-Unsubscribe URL's query.
function postedToken(req: FastifyRequest<{ Querystring: { token?: string } }>): string {
  const body = req.body as { token?: unknown } | undefined;
  const raw = typeof body?.token === "string" ? body.token : req.query.token;
  return typeof raw === "string" ? raw.trim() : "";
}

export async function subscribeRoutes(app: FastifyInstance): Promise<void> {
  // Form posts: the confirm/unsubscribe buttons and RFC 8058 one-click
  // unsubscribe (a mail client sends "List-Unsubscribe=One-Click"). Registered
  // inside this plugin only, so no other route takes a form body.
  app.addContentTypeParser(
    "application/x-www-form-urlencoded",
    { parseAs: "string", bodyLimit: 4096 },
    (_req, body, done) => {
      done(null, Object.fromEntries(new URLSearchParams(body as string)));
    }
  );

  const byNetwork = new DailyCounter();
  const byAddress = new DailyCounter();
  const total = new DailyCounter();

  // Public double opt-in signup endpoint called by the landing page form.
  app.post<{ Body: { email?: unknown; company?: unknown; source?: unknown } }>(
    "/api/subscribe",
    {
      bodyLimit: 2_048,
      config: { rateLimit: { max: 5, timeWindow: "1 minute", keyGenerator: (req) => networkKey(req.ip) } },
    },
    async (req, reply) => {
      const body = (req.body ?? {}) as { email?: unknown; company?: unknown; source?: unknown };

      if (!isOwnOrigin(req.headers.origin, req.headers.host, publicOrigin())) {
        return reply.code(403).send({ ok: false, error: "Please sign up on llamatoaster.com." });
      }

      // Honeypot field: bots fill hidden inputs; silently accept without touching DB or mail.
      if (typeof body.company === "string" && body.company.trim().length > 0) {
        return { ok: true, message: SENT_MESSAGE };
      }

      const rawEmail = typeof body.email === "string" ? body.email.trim().toLowerCase() : "";
      if (!rawEmail || rawEmail.length > 254 || !EMAIL_RE.test(rawEmail)) {
        return reply.code(400).send({ ok: false, error: "Please enter a valid email address." });
      }

      // Checked before the address is looked up, so that a limit tells nothing about it.
      if (byNetwork.add(networkKey(req.ip)) > SIGNUPS_PER_NETWORK) {
        return reply
          .code(429)
          .send({ ok: false, error: "Too many signups from your network today. Please try again tomorrow." });
      }
      if (total.get("all") >= emailsTotal()) {
        req.log.warn({ limit: emailsTotal() }, "daily signup email limit reached (SUBSCRIBE_DAILY_MAX)");
        return reply.code(503).send({ ok: false, error: "Too many signups today. Please try again tomorrow." });
      }
      // Before the upsert: that would replace the token in the email already sent.
      if (byAddress.get(rawEmail) >= EMAILS_PER_ADDRESS) {
        return { ok: true, message: SENT_MESSAGE };
      }

      const source =
        typeof body.source === "string" && body.source.trim().length > 0 ? body.source.trim().slice(0, 64) : "landing";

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
        total.add("all");
        try {
          const result = await sendMail(confirmEmail(rawEmail, confirmUrl, unsubUrl));
          byAddress.add(rawEmail);
          if (!result.delivered) {
            // The URL holds a live token: logged only when the site runs on
            // a local address, where it is how a developer confirms without
            // a mailer. Production never sets NODE_ENV, so that is no guide.
            const local = isLocalOrigin(origin);
            req.log.warn(
              local ? { email_domain: emailDomain(rawEmail), confirmUrl } : { email_domain: emailDomain(rawEmail) },
              local
                ? "mailer not configured (set SMTP_HOST, BREVO_API_KEY or RESEND_API_KEY) -- confirmation URL logged only"
                : "mailer not configured (set SMTP_HOST, BREVO_API_KEY or RESEND_API_KEY) -- confirmation email not sent"
            );
          }
        } catch (err) {
          subscriberRepo.markSendFailed(hashToken(confirmToken));
          req.log.error(
            { email_domain: emailDomain(rawEmail), error: err instanceof Error ? err.message : String(err) },
            "failed to send subscription confirmation email"
          );
          return reply.code(503).send({
            ok: false,
            error: "Couldn't send the confirmation email right now. Please try again in a moment.",
          });
        }
      }

      return { ok: true, message: SENT_MESSAGE };
    }
  );

  // Opening the emailed link changes nothing: mail security scanners open
  // every link in a message, and would confirm an address nobody confirmed.
  // The page's button POSTs the token.
  app.get<{ Querystring: { token?: string } }>(
    "/api/subscribe/confirm",
    { config: { rateLimit: { max: 20, timeWindow: "1 minute" } } },
    async (req, reply) => {
      const token = typeof req.query.token === "string" ? req.query.token.trim() : "";
      if (!token) return missingConfirmToken(reply);
      return reply.type("text/html; charset=utf-8").send(
        renderStatusPage(
          "Confirm your email",
          "Confirm your email",
          "Press the button to confirm your email address for LlamaToaster release updates.",
          "/",
          "",
          {
            action: "/api/subscribe/confirm",
            token,
            label: "Confirm my email",
          }
        )
      );
    }
  );

  const missingConfirmToken = (reply: FastifyReply) => {
    reply.code(400);
    return reply
      .type("text/html; charset=utf-8")
      .send(
        renderStatusPage(
          "Invalid link",
          "Missing confirmation link",
          "This confirmation link is incomplete. Please submit your email again on the home page.",
          "/#family"
        )
      );
  };

  app.post<{ Querystring: { token?: string } }>(
    "/api/subscribe/confirm",
    { config: { rateLimit: { max: 20, timeWindow: "1 minute" } } },
    async (req, reply) => {
      const token = postedToken(req);
      if (!token) {
        reply.code(400);
        return reply
          .type("text/html; charset=utf-8")
          .send(
            renderStatusPage(
              "Invalid link",
              "Missing confirmation link",
              "This confirmation link is incomplete. Please submit your email again on the home page.",
              "/#family"
            )
          );
      }
      const res = subscriberRepo.confirmByTokenHash(hashToken(token));
      if (!res.ok) {
        reply.code(res.reason === "expired" ? 410 : 400);
        const heading = res.reason === "expired" ? "Confirmation link expired" : "Link already used or invalid";
        const body =
          res.reason === "expired"
            ? "This link expired after 24 hours. Enter your email again on llamatoaster.com to receive a fresh confirmation link."
            : "This confirmation link is no longer valid — you may already be confirmed. You can always re-enter your email on the home page.";
        return reply.type("text/html; charset=utf-8").send(renderStatusPage(heading, heading, body, "/#family"));
      }
      // Best-effort sync to Brevo Contacts list: SQLite is already confirmed, so a
      // transient Brevo API outage must not fail the user's confirmation page.
      try {
        await syncBrevoSubscribe(res.email);
      } catch (err) {
        req.log.warn(
          { email_domain: emailDomain(res.email), error: err instanceof Error ? err.message : String(err) },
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

  const handleUnsubscribe = async (req: FastifyRequest, token: string, reply: FastifyReply) => {
    if (token) {
      const unsub = subscriberRepo.unsubscribeByTokenHash(hashToken(token));
      if (unsub.ok) {
        try {
          await syncBrevoUnsubscribe(unsub.email);
        } catch (err) {
          req.log.warn(
            { email_domain: emailDomain(unsub.email), error: err instanceof Error ? err.message : String(err) },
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

  // As with confirm, opening the link only shows a button, so a scanner
  // cannot unsubscribe a reader.
  app.get<{ Querystring: { token?: string } }>(
    "/api/subscribe/unsubscribe",
    { config: { rateLimit: { max: 20, timeWindow: "1 minute" } } },
    async (req, reply) => {
      const token = typeof req.query.token === "string" ? req.query.token.trim() : "";
      return reply.type("text/html; charset=utf-8").send(
        renderStatusPage(
          "Unsubscribe",
          "Unsubscribe from LlamaToaster emails?",
          "Press the button and we won’t send you any more update emails.",
          "/",
          "",
          {
            action: "/api/subscribe/unsubscribe",
            token,
            label: "Unsubscribe",
          }
        )
      );
    }
  );

  // The page's button, and the RFC 8058 one-click POST mail clients send.
  app.post<{ Querystring: { token?: string } }>(
    "/api/subscribe/unsubscribe",
    { config: { rateLimit: { max: 20, timeWindow: "1 minute" } } },
    async (req, reply) => handleUnsubscribe(req, postedToken(req), reply)
  );
}
