// app/worker/chrome-host/ is a copy of the extension's helper (worker
// installs check out only app/worker and shared). `npm run sync-chrome-host`
// refreshes it; this fails while the two differ, so a helper change can't
// ship to the extension's installer and not to workers.
import { readdirSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

const here = dirname(fileURLToPath(import.meta.url));
const helper = join(here, "..", "..", "extension", "helper");
const copy = join(here, "chrome-host");
// Only the standalone installer's own files and the README are not copied.
const copied = readdirSync(helper).filter((f) => !/^install\.|^README/.test(f));
const read = (p: string) => readFileSync(p, "utf8").replace(/\r\n/g, "\n");

describe("app/worker/chrome-host", () => {
  it("has the helper's files", () => {
    expect(copied.length).toBeGreaterThan(0);
  });
  it.each(copied)("%s matches extension/helper (run: npm run sync-chrome-host)", (name) => {
    expect(read(join(copy, name))).toBe(read(join(helper, name)));
  });
});
