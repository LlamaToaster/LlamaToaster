import { defineConfig } from "vitest/config";

// Without its own config, vitest here would pick up the repository root's
// (the app's suite). The extension's tests are its own sources'; shared/'s
// tests run with the app's suite at the root.
export default defineConfig({
  test: {
    include: ["src/**/*.test.ts", "web/**/*.test.ts", "scripts/**/*.test.ts"],
  },
});
