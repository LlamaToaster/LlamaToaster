// Limits for the public signup form, which sends email to whatever address it is
// given. Cookies would not help: a script just drops them. The counts live in
// memory, so no visitor's IP address is written to the database.

const DAY_MS = 24 * 60 * 60 * 1000;

export const SIGNUPS_PER_NETWORK = 10;
export const EMAILS_PER_ADDRESS = 3;
const DEFAULT_EMAILS_TOTAL = 200;

// All addresses together: keeps a botnet from using up the mail provider's daily
// quota and the domain's reputation.
export function emailsTotal(): number {
  const n = Number(process.env.SUBSCRIBE_DAILY_MAX);
  return Number.isInteger(n) && n > 0 ? n : DEFAULT_EMAILS_TOTAL;
}

// Counts per key, all cleared together once a day.
export class DailyCounter {
  private counts = new Map<string, number>();
  private resetAt = 0;

  get(key: string, now = Date.now()): number {
    if (now >= this.resetAt) {
      this.counts.clear();
      this.resetAt = now + DAY_MS;
    }
    return this.counts.get(key) ?? 0;
  }

  add(key: string, now = Date.now()): number {
    const next = this.get(key, now) + 1;
    this.counts.set(key, next);
    return next;
  }
}

// One visitor usually holds a whole IPv6 /64, so counting single IPv6 addresses
// would limit nothing.
export function networkKey(ip: string): string {
  if (!ip.includes(":")) return ip;
  const mapped = ip.match(/^::ffff:(\d+\.\d+\.\d+\.\d+)$/i);
  if (mapped) return mapped[1]!;
  const [head = "", tail] = ip.toLowerCase().split("%")[0]!.split("::");
  const left = head ? head.split(":") : [];
  const right = tail ? tail.split(":") : [];
  const zeros = tail === undefined ? 0 : Math.max(0, 8 - left.length - right.length);
  const groups = [...left, ...Array<string>(zeros).fill("0"), ...right];
  return `${groups
    .slice(0, 4)
    .map((g) => g.replace(/^0+(?=.)/, ""))
    .join(":")}::/64`;
}

// A browser always sends Origin with the form's POST. This only stops other
// sites and the simplest scripts: a script can send any header.
export function isOwnOrigin(origin: string | undefined, host: string | undefined, publicOrigin: string): boolean {
  if (!origin) return false;
  try {
    const url = new URL(origin);
    return url.origin === new URL(publicOrigin).origin || url.host === host;
  } catch {
    return false;
  }
}
