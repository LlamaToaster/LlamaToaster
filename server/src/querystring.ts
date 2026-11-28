import { parse } from "node:querystring";

// One value per query parameter: the first, when a key repeats. Fastify's
// default parser turns `?tests=a&tests=b` into an array, while every route here
// reads its parameters as strings -- `.split` and `.toLowerCase` on one threw, and
// an array bound to a single SQL placeholder failed, both as a 500 for what is a
// malformed request (audit 2026-11-15 G5).
//
// Decodes the way the default (fast-querystring) does: "+" as a space, and a
// malformed escape kept as written rather than turned into U+FFFD. The result
// has no prototype, like the default's. node:querystring stops at 1,000 keys.
function decode(value: string): string {
  try {
    return decodeURIComponent(value);
  } catch {
    return value;
  }
}

export function firstValueQuerystring(query: string): Record<string, string> {
  const out: Record<string, string> = Object.create(null);
  for (const [key, value] of Object.entries(parse(query, "&", "=", { decodeURIComponent: decode }))) {
    out[key] = Array.isArray(value) ? (value[0] ?? "") : (value ?? "");
  }
  return out;
}
