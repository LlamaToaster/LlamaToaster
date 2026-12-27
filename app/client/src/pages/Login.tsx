import { useEffect, useState, type FormEvent } from "react";
import { useSearchParams } from "react-router-dom";
import { api } from "../api/client";
import { BrandLogo } from "../components/BrandLogo";

// sign-up and log-in are the same flow -- there is
// no separate registration screen. One button per configured provider (just
// GitHub today); clicking it is a full-page navigation, not a fetch, since
// the server needs to set the oauth_state cookie and redirect to the
// provider's own consent screen.
const PROVIDERS: { id: string; label: string }[] = [{ id: "github", label: "Continue with GitHub" }];

const EMAIL_RE = /^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/;

const ERROR_COPY: Record<string, { title: string; body: string }> = {
  closed_beta: {
    title: "Closed beta",
    body: "That GitHub account isn’t approved yet — we’ve logged your access request. Leave your email below if you’d like us to notify you when your spot opens.",
  },
  not_authorized: {
    title: "Not authorized",
    body: "That account doesn’t have access to the admin console.",
  },
  oauth_state: {
    title: "Sign-in expired",
    body: "Your sign-in session expired or couldn’t be verified. Please try again.",
  },
  oauth_exchange: {
    title: "Sign-in failed",
    body: "Couldn’t finish talking to GitHub. Please try again.",
  },
  oauth_profile: {
    title: "Profile unavailable",
    body: "Couldn’t read your GitHub profile. Please try again.",
  },
};

function GitHubMark({ className = "h-4 w-4" }: { className?: string }) {
  return (
    <svg viewBox="0 0 16 16" aria-hidden="true" className={className}>
      <path
        fill="currentColor"
        d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"
      />
    </svg>
  );
}

export function Login() {
  const [searchParams] = useSearchParams();
  const errorKey = searchParams.get("error") ?? "";
  const errorInfo = errorKey ? ERROR_COPY[errorKey] ?? { title: "Sign-in failed", body: "Please try again." } : null;
  const base = import.meta.env.BASE_URL;

  const [email, setEmail] = useState("");
  const [company, setCompany] = useState("");
  const [invalid, setInvalid] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [subStatus, setSubStatus] = useState<{ kind: "ok" | "err"; text: string } | null>(null);
  // Sharing is on by default for a new account, so this page says so before sign-in.
  // Only where the operator runs the community database at all.
  const [sharingOn, setSharingOn] = useState(false);

  useEffect(() => {
    api
      .getAuthStatus()
      .then((s) => setSharingOn(s.appSettings.communitySharingAllowed))
      .catch(() => {});
  }, []);

  function markInvalid() {
    setInvalid(true);
    setSubStatus({ kind: "err", text: "Error: enter an email address like you@example.com." });
  }

  // Wrong only once the visitor is done typing; right again as soon as it is fixed.
  function handleEmailChange(value: string) {
    setEmail(value);
    if (invalid && EMAIL_RE.test(value.trim())) {
      setInvalid(false);
      setSubStatus(null);
    }
  }

  async function handleSubscribe(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    if (submitting) return;
    const trimmed = email.trim();
    if (!trimmed || !EMAIL_RE.test(trimmed)) {
      markInvalid();
      e.currentTarget.querySelector<HTMLInputElement>("#login-sub-email")?.focus();
      return;
    }
    setInvalid(false);
    setSubmitting(true);
    setSubStatus(null);
    try {
      const res = await fetch("/api/subscribe", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          email: trimmed,
          company,
          source: errorKey === "closed_beta" ? "app_closed_beta" : "app_login",
        }),
      });
      const data = (await res.json().catch(() => null)) as { ok?: boolean; message?: string; error?: string } | null;
      if (res.ok && data?.ok) {
        setEmail("");
        setSubStatus({ kind: "ok", text: data.message ?? "Check your inbox to confirm your email address." });
      } else {
        setSubStatus({
          kind: "err",
          text: data?.error ?? "Couldn’t subscribe right now. Please try again in a moment.",
        });
      }
    } catch {
      setSubStatus({ kind: "err", text: "Couldn’t reach the server. Please try again in a moment." });
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="lt-toast-backdrop flex min-h-screen flex-col bg-bg text-fg">
      {/* Header matching llamatoaster.com's sticky Toast bar */}
      <header className="sticky top-0 z-20 border-b border-[#3d3329] bg-bg/90 backdrop-blur-md">
        <div className="mx-auto flex min-h-16 w-full max-w-[76rem] items-center justify-between gap-4 px-[clamp(1.25rem,4vw,3rem)]">
          <a href="/" aria-label="LlamaToaster home" className="inline-flex items-center">
            <BrandLogo size="compact" />
          </a>
          <div className="flex items-center gap-4">
            <a
              href="/"
              className="text-sm font-medium text-fg-2 transition-colors hover:text-accent"
            >
              ← Back to site
            </a>
            <a
              href="https://github.com/LlamaToaster/LlamaToaster"
              target="_blank"
              rel="noopener noreferrer"
              aria-label="Source code on GitHub"
              className="grid h-9 w-9 place-items-center text-fg-2 transition-colors hover:text-fg"
            >
              <GitHubMark className="h-[18px] w-[18px]" />
            </a>
          </div>
        </div>
      </header>

      {/* Main centered Toast panel */}
      <main className="mx-auto flex w-full max-w-[76rem] flex-1 items-center justify-center px-[clamp(1.25rem,4vw,3rem)] py-12">
        <div className="w-full max-w-[34rem]">
          {/* Sign-in block */}
          <section className="border border-[#3d3329] bg-surface p-7 sm:p-9">
            <p className="inline-flex items-center gap-2 font-mono text-xs uppercase tracking-[0.08em] text-accent">
              <span className="inline-block h-1.5 w-1.5 rounded-full bg-accent" aria-hidden="true" />
              Closed beta
            </p>
            <h1 className="mt-3 font-display text-[clamp(2.25rem,5vw,3rem)] font-semibold leading-[0.94] tracking-[-0.01em] text-fg">
              Optimize &amp; Run
            </h1>
            <p className="mt-3 text-[0.96875rem] leading-relaxed text-fg-2">
              Measure real <code className="font-mono text-[0.88em] text-fg">llama.cpp</code> speed on your own hardware, find the fastest launch settings, and serve models locally.
            </p>

            {errorInfo && (
              <div
                role="alert"
                className="mt-5 border-l-2 border-danger bg-danger-bg px-4 py-3 text-left text-sm"
              >
                <p className="font-semibold text-danger">{errorInfo.title}</p>
                <p className="mt-1 text-fg-2">{errorInfo.body}</p>
              </div>
            )}

            <div className="mt-6 flex flex-col gap-2.5">
              {PROVIDERS.map((p) => (
                <a key={p.id} href={`/auth/${p.id}`} className="lt-plate-btn w-full">
                  <GitHubMark className="h-4 w-4" />
                  <span>{p.label}</span>
                </a>
              ))}
            </div>

            {sharingOn && (
              <p className="mt-4 text-[0.875rem] leading-relaxed text-fg-2">
                Tests you run also count towards shared community benchmarks: your GPU model, platform,
                the model tested and its results, without your name or account. You can turn this off at any
                time in Settings.{" "}
                <a
                  href="https://github.com/LlamaToaster/LlamaToaster/blob/main/app/README.md#what-is-collected-and-what-isnt"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="underline underline-offset-2 hover:text-accent"
                >
                  What is collected
                </a>
              </p>
            )}

            <p className="mt-4 text-[0.875rem] leading-relaxed text-muted">
              Only approved GitHub accounts can sign in during closed beta. No passwords, no extra profile data.
            </p>
          </section>

          {/* Connected beta updates panel (warm-highlighted so it doesn't recede into the page) */}
          <section
            className={`-mt-px border p-7 sm:px-9 sm:py-7 ${
              errorKey === "closed_beta"
                ? "border-accent/60 border-t-2 border-t-accent bg-[linear-gradient(180deg,rgba(245,166,35,0.11),rgba(27,22,17,0.98))] shadow-[0_18px_44px_-24px_rgba(255,110,20,0.5)]"
                : "border-[#3d3329] border-t-2 border-t-accent/75 bg-[linear-gradient(180deg,rgba(245,166,35,0.07),rgba(27,22,17,0.98))] shadow-[0_14px_36px_-24px_rgba(255,110,20,0.35)]"
            }`}
          >
            <p className="text-[0.9375rem] leading-relaxed text-fg-2">
              <strong className="font-semibold text-fg">Not on the access list yet?</strong>{" "}
              Leave your email for release updates and closed-beta invites.
            </p>

            <form
              onSubmit={(e) => void handleSubscribe(e)}
              className={`lt-slot mt-4 ${errorKey === "closed_beta" ? "" : "lt-slot--quiet"}`}
              noValidate
            >
              <label htmlFor="login-sub-email" className="sr-only">
                Email address
              </label>
              <input
                id="login-sub-email"
                type="email"
                inputMode="email"
                autoComplete="email"
                required
                value={email}
                autoCapitalize="none"
                spellCheck={false}
                onChange={(e) => handleEmailChange(e.target.value)}
                onBlur={() => {
                  if (email.trim() && !EMAIL_RE.test(email.trim())) markInvalid();
                }}
                placeholder="you@example.com"
                aria-invalid={invalid}
                aria-describedby="login-sub-msg"
              />
              <input
                type="text"
                name="company"
                tabIndex={-1}
                autoComplete="off"
                aria-hidden="true"
                value={company}
                onChange={(e) => setCompany(e.target.value)}
                className="pointer-events-none absolute h-px w-px opacity-0"
              />
              <button
                type="submit"
                aria-disabled={submitting || undefined}
                className="lt-plate-btn"
              >
                {submitting ? "Sending…" : "Get updates"}
              </button>
            </form>

            <p
              id="login-sub-msg"
              role="status"
              aria-live="polite"
              className={`mt-3 min-h-[3.25em] text-[0.875rem] leading-relaxed ${
                subStatus?.kind === "ok"
                  ? "text-[#8fcf8a]"
                  : subStatus?.kind === "err"
                    ? "text-danger"
                    : "text-muted"
              }`}
            >
              {subStatus?.text ??
                "Confirmed by email (double opt-in). Release updates and beta invites only. Unsubscribe in one click."}
            </p>
          </section>
        </div>
      </main>

      {/* Footer matching llamatoaster.com */}
      <footer className="border-t border-[#3d3329]">
        <div className="mx-auto flex w-full max-w-[76rem] flex-wrap items-center justify-between gap-4 px-[clamp(1.25rem,4vw,3rem)] py-6 text-sm text-muted">
          <p className="flex items-center gap-2.5">
            <img src={`${base}logo-llama-44.png`} width={24} height={24} alt="" className="rounded-full" />
            <span>LlamaToaster. MIT license.</span>
          </p>
          <nav className="flex flex-wrap gap-5" aria-label="Footer">
            <a href="/" className="hover:text-fg">Home</a>
            <a
              href="https://github.com/LlamaToaster/LlamaToaster"
              target="_blank"
              rel="noopener noreferrer"
              className="hover:text-fg"
            >
              GitHub
            </a>
            <a
              href="https://github.com/LlamaToaster/LlamaToaster/blob/main/extension/store/PRIVACY_POLICY.md"
              target="_blank"
              rel="noopener noreferrer"
              className="hover:text-fg"
            >
              Privacy
            </a>
          </nav>
        </div>
      </footer>
    </div>
  );
}
