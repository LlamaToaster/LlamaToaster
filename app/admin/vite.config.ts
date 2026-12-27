import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// Dev-only: the Fastify server (`npm run server`) runs separately and isn't
// started by Vite -- same pattern as app/client/vite.config.ts. A distinct
// default port (5174, not client's 5173) so both dev servers can run at
// once without colliding.
const apiProxyTarget = process.env.VITE_API_PROXY_TARGET ?? "http://127.0.0.1:3000";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    // The console renders the main site's own TestDetail page, so it bundles
    // source from ../client/src. Node-style resolution would then find a
    // SECOND copy of each of these under client/node_modules for those files
    // -- two Reacts is "Invalid hook call", two routers means <Link> can't see
    // this app's <BrowserRouter>. Dedupe pins every import, from either
    // package, to this package's copy.
    dedupe: ["react", "react-dom", "react-router-dom", "chart.js"],
  },
  server: {
    port: 5174,
    // Vite serves files only from the project root by default; the shared
    // client source lives one level up (../client) and shared/ two (../../shared).
    fs: { allow: ["../.."] },
    proxy: {
      "/api": apiProxyTarget,
      "/health": apiProxyTarget,
      // The admin origin's own OAuth round trip --
      // same reasoning as app/client/vite.config.ts's own /auth proxy entry.
      "/auth": apiProxyTarget,
    },
  },
  build: {
    outDir: "dist",
    emptyOutDir: true,
  },
});
