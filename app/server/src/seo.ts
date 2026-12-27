// Search-engine plumbing for the SPA: which paths are real client routes (so
// unknown ones get a true 404 status instead of a soft-404 200) and the
// sitemap / robots.txt. Keep SPA_ROUTES in step with app/client/src/App.tsx
// (mounted under /app).

export const SITE_URL = (process.env.SITE_URL ?? "https://llamatoaster.com").replace(/\/+$/, "");
export const APP_BASE_PATH = "/app";

const SPA_ROUTES = new Set([
  "/app",
  "/app/login",
  "/app/models",
  "/app/benchmark",
  "/app/new",
  "/app/custom-test",
  "/app/tests",
  "/app/compare",
  "/app/serve",
  "/app/workers",
  "/app/device",
  "/app/settings",
]);

export function isKnownSpaPath(url: string): boolean {
  let path = url.split(/[?#]/, 1)[0] ?? "/";
  if (path.length > 1) path = path.replace(/\/+$/, "");
  if (SPA_ROUTES.has(path)) return true;
  return /^\/app\/tests\/[^/]+$/.test(path);
}

// Only the landing page is public: every /app route sits behind the login
// wall, so listing it would just point crawlers at the sign-in screen.
export function sitemapXml(): string {
  return (
    `<?xml version="1.0" encoding="UTF-8"?>\n` +
    `<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n` +
    `  <url><loc>${SITE_URL}/</loc></url>\n` +
    `</urlset>\n`
  );
}

export function robotsTxt(): string {
  return (
    `User-agent: *\n` +
    `Allow: /\n` +
    `Disallow: /app/\n` +
    `Disallow: /api/\n` +
    `Disallow: /auth/\n` +
    `Sitemap: ${SITE_URL}/sitemap.xml\n`
  );
}
