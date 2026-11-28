import { describe, expect, it } from "vitest";
import { isKnownSpaPath, sitemapXml } from "./seo.js";

describe("seo", () => {
  it("recognises client routes", () => {
    for (const p of ["/", "/models", "/models/", "/tests/abc", "/serve?x=1", "/login"]) {
      expect(isKnownSpaPath(p)).toBe(true);
    }
  });
  it("rejects unknown paths", () => {
    for (const p of ["/nonexistent", "/tests/a/b", "/wp-login.php", "/models/x"]) {
      expect(isKnownSpaPath(p)).toBe(false);
    }
  });
  it("lists the landing page in the sitemap", () => {
    expect(sitemapXml()).toContain("<loc>https://llamatoaster.com/</loc>");
  });
});
