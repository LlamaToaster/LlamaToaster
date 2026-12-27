// Tokens, memory, dates and curves as the questionnaire prints them.

export function formatTokens(tokens: number): string {
  if (tokens >= 1000) return `${Math.round(tokens / 1000)} k`;
  return String(tokens);
}

export function formatMib(mib: number): string {
  if (mib >= 1024) return `${(mib / 1024).toFixed(1)} GiB`;
  return `${Math.round(mib)} MiB`;
}

// Two ends of a measured curve, e.g. "40 layers @ 16k → 26 @ 256k". The span
// IS the finding: one number cannot say that context costs layers here.
export function describeCurve(curve: { ctx: number; ngl: number }[]): string {
  const short = (v: number) => (v >= 1024 && v % 1024 === 0 ? `${v / 1024}k` : v.toLocaleString());
  const first = curve[0];
  const last = curve[curve.length - 1];
  if (curve.length === 1 || first.ngl === last.ngl) return `${first.ngl} layers @ ${short(first.ctx)}–${short(last.ctx)}`;
  return `${first.ngl} layers @ ${short(first.ctx)} → ${last.ngl} @ ${short(last.ctx)}`;
}

export function formatMibShort(mib: number | null | undefined): string {
  if (mib == null) return "—";
  return mib >= 1024 ? `${(mib / 1024).toFixed(1)} GiB` : `${Math.round(mib)} MiB`;
}

// Compact enough to sit on the same line as the run link: "08/30 14:07",
// never a relative "2h ago" that would go stale while the card sits there.
export function formatTestedAt(ms: number): string {
  const d = new Date(ms);
  const mm = String(d.getMonth() + 1).padStart(2, "0");
  const dd = String(d.getDate()).padStart(2, "0");
  const hh = String(d.getHours()).padStart(2, "0");
  const min = String(d.getMinutes()).padStart(2, "0");
  return `${mm}/${dd} ${hh}:${min}`;
}
