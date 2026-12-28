import { describe, expect, it } from "vitest";
import { isKnownSpaPath, robotsTxt, sitemapXml } from "./seo.js";

describe("seo", () => {
  it("recognises client routes under /app", () => {
    for (const p of [
      "/app",
      "/app/",
      "/app/models",
      "/app/models/",
      "/app/tests/abc",
      "/app/serve?x=1",
      "/app/login",
    ]) {
      expect(isKnownSpaPath(p)).toBe(true);
    }
  });
  it("rejects unknown paths and bare root", () => {
    for (const p of ["/", "/models", "/nonexistent", "/app/tests/a/b", "/wp-login.php", "/app/models/x"]) {
      expect(isKnownSpaPath(p)).toBe(false);
    }
  });
  it("lists the landing page in the sitemap", () => {
    expect(sitemapXml()).toContain("<loc>https://llamatoaster.com/</loc>");
  });
  it("disallows /app/ and /api/ in robots.txt", () => {
    const robots = robotsTxt();
    expect(robots).toContain("Disallow: /app/");
    expect(robots).toContain("Disallow: /api/");
    expect(robots).toContain("Sitemap: https://llamatoaster.com/sitemap.xml");
  });
});
