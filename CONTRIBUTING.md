# Contributing to LlamaToaster

This is a solo-maintained project — response times vary, but contributions
are welcome. This doc covers the mechanics; for what the app actually does
and why, see [README.md](README.md), [app/README.md](app/README.md),
[extension/README.md](extension/README.md) and
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Project layout

```
app/server/   Fastify API + SQLite (better-sqlite3), serves app/client/dist and app/admin/dist
app/client/   React + Vite + Tailwind SPA (the main dashboard)
app/admin/    React + Vite + Tailwind SPA (superadmin-only, separate origin)
app/worker/   runs on each benchmark box: long-polls the server, spawns llama-bench/llama-server
extension/    the browser extension, its local helper and its demo page (own package.json)
shared/       fit logic and types shared by the server, worker, client and extension
```

## Setup

Requires Node.js 22.22.2+ (jsdom 30, used by the client tests, needs it).

```bash
npm install          # root deps; postinstall also installs app/client/ and app/admin/
npm run build        # builds app/client/dist
npm run build:admin  # builds app/admin/dist
```

Run the server:

```bash
PORT=3000 npm run server
```

For frontend work, run the Vite dev server(s) alongside the server above
instead of rebuilding on every change:

```bash
npm run dev:client   # port 5173
npm run dev:admin    # port 5174, needs ADMIN_PUBLIC_URL/AUTH_ENABLED to be useful
```

Run a worker against a local server: see "Running a worker" in the README.

## Before opening a PR

```bash
npm test                              # vitest — app/server/worker/shared tests
npx tsc --noEmit                      # typecheck app/server/worker/shared
npm run lint                          # oxlint, all packages (.oxlintrc.json)
npm run typecheck --prefix app/client # typecheck client
npm run typecheck --prefix app/admin  # typecheck admin
```

For the extension, or any change to `shared/` (the extension builds from it too):

```bash
cd extension
npm ci
npm run typecheck && npm test && npm run package
```

CI runs on every push and PR to `main` and must pass before merge:
`.github/workflows/test.yml` for the app (typecheck, lint, tests, builds, on
Linux and Windows) and `.github/workflows/extension.yml` for the extension.

Tests live next to the code they cover (`app/server/src/*.test.ts`, etc.). Add
or update tests for behavior you change, especially anything touching auth,
multi-tenancy (`AUTH_ENABLED`), or the worker job protocol — these are the
areas most likely to silently break.

## Making changes

- Keep PRs scoped to one thing. Unrelated reformatting or drive-by
  refactors in the same diff make review slower, not faster.
- Match the existing code style in the file you're editing — no linter is
  enforced yet, so consistency is by convention.
- Commit messages: short, imperative, explain the *why* over the *what*
  where it's not obvious (`git log` has plenty of examples).
- If your change affects deployment, env vars, or the worker protocol,
  update the relevant section of `README.md` / `docs/ARCHITECTURE.md` in
  the same PR.

## Reporting bugs / requesting features

Open a GitHub issue. For anything security-sensitive, see
[SECURITY.md](SECURITY.md) instead — don't file it as a public issue.

## License

By contributing, you agree your contribution is licensed under this
project's [MIT license](LICENSE). No CLA is required.
