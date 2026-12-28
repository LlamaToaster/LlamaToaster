// The two switches that decide who gets in, read in one place. Both fail
// CLOSED: a typo or a lost env var must never quietly open the app.

type Env = Record<string, string | undefined>;

function parseFlag(name: string, raw: string | undefined): boolean | undefined {
  const value = raw?.trim().toLowerCase();
  if (!value) return undefined;
  if (value === "true" || value === "1") return true;
  if (value === "false" || value === "0") return false;
  throw new Error(`${name}="${raw}" is not valid -- use true or false`);
}

export function authEnabled(env: Env = process.env): boolean {
  return parseFlag("AUTH_ENABLED", env.AUTH_ENABLED) ?? false;
}

// The closed-beta gate's default while the operator hasn't set it in supervise
// or the CLI: on, unless ALLOWLIST_ONLY=false says otherwise.
export function allowlistOnlyDefault(env: Env = process.env): boolean {
  return parseFlag("ALLOWLIST_ONLY", env.ALLOWLIST_ONLY) ?? true;
}

function isLoopbackHost(host: string): boolean {
  const h = host.replace(/^\[|\]$/g, "").toLowerCase();
  return h === "localhost" || h.endsWith(".localhost") || h === "::1" || /^127\.\d+\.\d+\.\d+$/.test(h);
}

function isLoopbackUrl(url: string): boolean {
  try {
    return isLoopbackHost(new URL(url).hostname);
  } catch {
    return false;
  }
}

export interface AuthConfig {
  enabled: boolean;
  // Auth is off only because nobody said anything. Fine on one's own machine;
  // index.ts then refuses anything that arrives through a reverse proxy, which
  // is what a public deployment that lost its env file looks like.
  offByOmission: boolean;
}

// Called once at startup. Throws rather than serving an open app publicly.
export function checkAuthConfig(env: Env = process.env): AuthConfig {
  const flag = parseFlag("AUTH_ENABLED", env.AUTH_ENABLED);
  allowlistOnlyDefault(env); // a typo here should stop the start too
  if (flag === true) return { enabled: true, offByOmission: false };

  for (const name of ["PUBLIC_URL", "ADMIN_PUBLIC_URL"]) {
    const url = env[name]?.trim();
    if (url && !isLoopbackUrl(url)) {
      throw new Error(
        `${name} is ${url}, but AUTH_ENABLED is not true: the app would be open to everyone. Set AUTH_ENABLED=true`
      );
    }
  }
  const bind = env.BIND_HOST?.trim();
  if (flag === undefined && bind && !isLoopbackHost(bind)) {
    throw new Error(
      `BIND_HOST=${bind} is reachable from other machines and AUTH_ENABLED is not set. ` +
        `Set AUTH_ENABLED=true, or AUTH_ENABLED=false if everyone on that network may use the app`
    );
  }
  return { enabled: false, offByOmission: flag === undefined };
}
