// Search-engine plumbing for the SPA: which paths are real client routes (so
// unknown ones get a true 404 status instead of a soft-404 200) and the
// sitemap. Keep SPA_ROUTES in step with client/src/App.tsx.

export const SITE_URL = (process.env.SITE_URL ?? "https://llamatoaster.com").replace(/\/+$/, "");

const SPA_ROUTES = new Set([
  "/",
  "/login",
  "/models",
  "/benchmark",
  "/new",
  "/custom-test",
  "/tests",
  "/compare",
  "/serve",
  "/workers",
  "/device",
  "/settings",
]);

export function isKnownSpaPath(url: string): boolean {
  let path = url.split(/[?#]/, 1)[0] ?? "/";
  if (path.length > 1) path = path.replace(/\/+$/, "");
  if (SPA_ROUTES.has(path)) return true;
  return /^\/tests\/[^/]+$/.test(path);
}

// Only the landing page is public: every other route sits behind the login
// wall, so listing it would just point crawlers at the sign-in screen.
export function sitemapXml(): string {
  return (
    `<?xml version="1.0" encoding="UTF-8"?>\n` +
    `<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n` +
    `  <url><loc>${SITE_URL}/</loc></url>\n` +
    `</urlset>\n`
  );
}
