import { defineConfig, configDefaults } from "vitest/config";

const exclude = [
  ...configDefaults.exclude,
  // Claude Code checks worktrees out under .claude/worktrees/ when more
  // than one session is working in this folder. Those are full copies of
  // the tree, so without this every test file in the repo runs twice (or
  // more) and unrelated in-progress work in another worktree shows up as
  // a failure here.
  "**/.claude/**",
  "app/client/dist/**",
  "app/admin/dist/**",
  // The extension has its own vitest (extension/package.json), run from there.
  "extension/**",
];

// Two projects rather than one suite, because the two halves of this repo
// need different environments: server/, worker/ and shared/ are Node code and
// must keep running under the Node environment (several of them branch on
// `typeof window === "undefined"` or touch the filesystem), while client/
// needs a DOM. Splitting them also keeps the 65 existing Node test files free
// of jsdom's startup cost.
//
// `npm test` at the repo root runs both. To run one: `npm test -- --project node`
// or `--project client`.

// The Windows CI runner is far slower at file-backed SQLite than a dev box:
// v8-migrate.test.ts cases that take about 0.2 s locally hit vitest's 5 s
// default there (2026-12-10, 12-13 and 12-27; a rerun passed each time).
// Linux CI keeps the default, so a test that really got slow still fails.
const windowsCi = Boolean(process.env.CI) && process.platform === "win32";

export default defineConfig({
  test: {
    // `npm run test:coverage` (CI runs it on Linux). A report for the whole
    // tree, and a floor for shared/: the fit logic the app and the extension
    // both ship. The floor sits a little under where shared/ was when it was
    // set (2026-12-27: 94.8% lines, 83.9% branches), so it catches a drop
    // rather than every new line.
    coverage: {
      provider: "v8",
      include: ["app/server/src/**/*.ts", "app/worker/src/**/*.ts", "shared/**/*.ts", "app/client/src/**/*.{ts,tsx}"],
      exclude: ["**/*.test.*", "**/test-*.ts", "**/*.d.ts"],
      reporter: ["text-summary", "json-summary"],
      reportsDirectory: "coverage",
      thresholds: {
        "shared/**": { lines: 92, statements: 90, functions: 92, branches: 80 },
      },
    },
    projects: [
      {
        test: {
          name: "node",
          environment: "node",
          // The gate is on by default; tests that are about it switch it on.
          env: { ALLOWLIST_ONLY: "false" },
          globalSetup: ["./vitest.global-setup.ts"],
          ...(windowsCi ? { testTimeout: 20_000 } : {}),
          // Explicit roots rather than a bare default, so a stray test file
          // added outside these three packages fails loudly (unmatched) rather
          // than silently inheriting the wrong environment.
          include: ["app/server/**/*.test.ts", "app/worker/**/*.test.ts", "shared/**/*.test.ts"],
          exclude,
        },
      },
      // Loads app/client/vitest.config.ts, whose root is app/client/ so React,
      // jsdom and @testing-library resolve from app/client/node_modules.
      "./app/client",
    ],
  },
});
