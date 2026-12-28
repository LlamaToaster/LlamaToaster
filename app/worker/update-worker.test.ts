// Runs the real update-worker.sh against a local "GitHub": a bare repository
// whose history has the worker in worker/, then in app/worker/, with
// worker-v* tags on both. Checks that an install follows releases, and that
// its local files (config, builds, logs) move with the code both ways.
import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { afterEach, describe, expect, it } from "vitest";

const HERE = dirname(fileURLToPath(import.meta.url));
const UPDATE_SH = readFileSync(join(HERE, "update-worker.sh"), "utf8");
const UPDATE_PS1 = readFileSync(join(HERE, "update-worker.ps1"), "utf8");

// Git's own bash on Windows (System32's bash.exe is WSL, a different machine).
function findBash(): string | null {
  if (process.platform !== "win32") return "bash";
  try {
    const execPath = execFileSync("git", ["--exec-path"], { encoding: "utf8" }).trim();
    for (const rel of ["../../../bin/bash.exe", "../../../usr/bin/bash.exe"]) {
      const candidate = resolve(execPath, rel);
      if (existsSync(candidate)) return candidate;
    }
  } catch {
    // no git
  }
  return null;
}
const BASH = findBash();

const dirs: string[] = [];
afterEach(() => {
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true });
});

function git(cwd: string, ...args: string[]): string {
  return execFileSync(
    "git",
    [
      "-c",
      "user.name=t",
      "-c",
      "user.email=t@t",
      "-c",
      "commit.gpgsign=false",
      "-c",
      "tag.gpgsign=false",
      "-c",
      "core.autocrlf=false",
      ...args,
    ],
    { cwd, encoding: "utf8", stdio: ["ignore", "pipe", "pipe"] }
  ).trim();
}

function write(path: string, text: string): void {
  mkdirSync(dirname(path), { recursive: true });
  // Shell scripts executable, as in the real repository (bootstrap.sh execs
  // setup-worker.sh).
  writeFileSync(path, text, { mode: path.endsWith(".sh") ? 0o755 : 0o644 });
}

function writeWorker(root: string, rel: string): void {
  write(join(root, rel, "package.json"), JSON.stringify({ name: "w", version: "1.0.0", private: true }));
  write(join(root, rel, "update-worker.sh"), UPDATE_SH);
  write(join(root, rel, "update-worker.ps1"), UPDATE_PS1);
  write(join(root, rel, "chrome-host", "register.sh"), "exit 0\n");
  write(join(root, rel, "chrome-host", "register.ps1"), "# stub\n");
  // Stand-ins the installer ends by running: they only say where they ran.
  // (Their own folder, not \`rel\`: git mv carries the file to app/worker.)
  write(join(root, rel, "setup-worker.sh"), `#!/usr/bin/env bash\ncd "$(dirname "$0")" && pwd -P > "$SETUP_MARKER"\n`);
  write(join(root, rel, "setup-worker.ps1"), `Set-Content -Path $env:SETUP_MARKER -Value $PSScriptRoot\n`);
}

// A remote with: worker-v2026.12.20 (worker/), worker-v2026.12.27 (app/worker/),
// and one more commit on main past the last release.
function makeRemote(opts: { tags: boolean }): string {
  const base = mkdtempSync(join(tmpdir(), "lt-update-"));
  dirs.push(base);
  const src = join(base, "src");
  mkdirSync(src);
  git(src, "init", "-q", "-b", "main");
  writeWorker(src, "worker");
  write(join(src, "package.json"), JSON.stringify({ name: "root", private: true }));
  write(join(src, "shared", "fit.ts"), "export {};\n");
  write(join(src, "server", "index.ts"), "export {};\n");
  git(src, "add", ".");
  git(src, "commit", "-q", "-m", "old layout");
  if (opts.tags) git(src, "tag", "-a", "-m", "r", "worker-v2026.12.20");
  git(src, "mv", "worker", "app-worker-tmp");
  mkdirSync(join(src, "app"));
  git(src, "mv", "app-worker-tmp", "app/worker");
  git(src, "mv", "server", "app/server");
  git(src, "commit", "-q", "-m", "move into app/");
  if (opts.tags) git(src, "tag", "-a", "-m", "r", "worker-v2026.12.27");
  write(join(src, "shared", "later.ts"), "export {};\n");
  git(src, "add", ".");
  git(src, "commit", "-q", "-m", "after the release");
  const remote = join(base, "remote.git");
  git(base, "clone", "-q", "--bare", src, remote);
  return remote;
}

// An install the way bootstrap.sh made one before app/ existed: sparse
// worker + shared, at the old release (or main's first commit), with local
// files git doesn't track.
function makeInstall(remote: string, ref: string, back = 0): string {
  const dir = join(dirname(remote), "install");
  mkdirSync(dir);
  git(dir, "init", "-q");
  git(dir, "remote", "add", "origin", remote);
  git(dir, "fetch", "-q", "origin", ref);
  git(dir, "sparse-checkout", "init", "--cone");
  git(dir, "sparse-checkout", "set", "worker", "shared");
  git(dir, "checkout", "-q", "-B", "main", `FETCH_HEAD~${back}`);
  write(join(dir, "worker", "config.json"), '{"machine_id":"m1"}');
  write(join(dir, "worker", "llama-builds", "b1", "llama-server"), "bin");
  write(join(dir, "worker", "logs", "2026-12-27.log"), "log");
  write(join(dir, "worker", "chrome-host", "com.llamatoaster.vram.json"), "{}");
  write(join(dir, "worker", "node_modules", "dep", "index.js"), "");
  return dir;
}

type Shell = "bash" | "powershell";

// -Tag/-Branch for PowerShell, --tag/--branch for bash.
function update(shell: Shell, install: string, ...args: string[]): string {
  return updateWith({}, shell, install, ...args);
}

function updateWith(extraEnv: Record<string, string>, shell: Shell, install: string, ...args: string[]): string {
  const workerDir = existsSync(join(install, "app", "worker", "package.json"))
    ? join(install, "app", "worker")
    : join(install, "worker");
  const [exe, argv] =
    shell === "bash"
      ? [BASH!, [join(workerDir, "update-worker.sh"), ...args]]
      : [
          "powershell.exe",
          [
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            join(workerDir, "update-worker.ps1"),
            ...args.map((a) => (a.startsWith("--") ? "-" + a[2].toUpperCase() + a.slice(3) : a)),
          ],
        ];
  return execFileSync(exe, argv, {
    cwd: install,
    encoding: "utf8",
    env: {
      ...process.env,
      npm_config_audit: "false",
      npm_config_fund: "false",
      npm_config_update_notifier: "false",
      ...extraEnv,
    },
    stdio: ["ignore", "pipe", "pipe"],
  });
}

// GitHub's release list as the updaters read it, for a remote that is not on
// GitHub (the test remotes are local folders).
function releasesFile(...tags: string[]): string {
  const dir = mkdtempSync(join(tmpdir(), "lt-releases-"));
  dirs.push(dir);
  const file = join(dir, "releases.json");
  writeFileSync(file, JSON.stringify(tags.map((tag_name) => ({ tag_name, draft: false }))));
  return file;
}

const SHELLS: Shell[] = [
  ...(BASH ? (["bash"] as const) : []),
  ...(process.platform === "win32" ? (["powershell"] as const) : []),
];

describe.each(SHELLS)("update-worker (%s)", (shell) => {
  it("moves to the newest release, and carries the local files into app/worker", { timeout: 120_000 }, () => {
    const remote = makeRemote({ tags: true });
    const install = makeInstall(remote, "refs/tags/worker-v2026.12.20");

    update(shell, install);

    expect(git(install, "describe", "--tags")).toBe("worker-v2026.12.27");
    const w = join(install, "app", "worker");
    expect(readFileSync(join(w, "config.json"), "utf8")).toBe('{"machine_id":"m1"}');
    expect(existsSync(join(w, "llama-builds", "b1", "llama-server"))).toBe(true);
    expect(existsSync(join(w, "logs", "2026-12-27.log"))).toBe(true);
    // Merged into the tracked chrome-host/ folder, next to register.sh.
    expect(existsSync(join(w, "chrome-host", "com.llamatoaster.vram.json"))).toBe(true);
    expect(existsSync(join(w, "chrome-host", "register.sh"))).toBe(true);
    expect(existsSync(join(install, "worker"))).toBe(false);
    // Sparse: the server is not checked out on a worker.
    expect(existsSync(join(install, "app", "server"))).toBe(false);
  });

  it("skips a tag that has no published release", { timeout: 120_000 }, () => {
    const remote = makeRemote({ tags: true });
    const install = makeInstall(remote, "refs/tags/worker-v2026.12.20");

    // worker-v2026.12.27 is tagged, but its release workflow never published it.
    updateWith({ LLAMATOASTER_RELEASES_JSON: releasesFile("worker-v2026.12.20", "extension-v1.0.0") }, shell, install);
    expect(git(install, "describe", "--tags")).toBe("worker-v2026.12.20");
    expect(existsSync(join(install, "app", "worker"))).toBe(false);

    updateWith(
      { LLAMATOASTER_RELEASES_JSON: releasesFile("worker-v2026.12.27", "worker-v2026.12.20") },
      shell,
      install
    );
    expect(git(install, "describe", "--tags")).toBe("worker-v2026.12.27");
  });

  it("goes back to an older release with --tag, files and all", { timeout: 120_000 }, () => {
    const remote = makeRemote({ tags: true });
    const install = makeInstall(remote, "refs/tags/worker-v2026.12.20");
    update(shell, install);

    update(shell, install, "--tag", "worker-v2026.12.20");

    expect(git(install, "describe", "--tags")).toBe("worker-v2026.12.20");
    expect(readFileSync(join(install, "worker", "config.json"), "utf8")).toBe('{"machine_id":"m1"}');
    expect(existsSync(join(install, "worker", "llama-builds", "b1", "llama-server"))).toBe(true);
    expect(existsSync(join(install, "app", "worker", "config.json"))).toBe(false);
  });

  it("follows main while no release exists", { timeout: 120_000 }, () => {
    const remote = makeRemote({ tags: false });
    const install = makeInstall(remote, "main", 2);

    update(shell, install);

    expect(git(install, "log", "-1", "--format=%s")).toBe("after the release");
    expect(existsSync(join(install, "app", "worker", "config.json"))).toBe(true);
  });

  it("picks worker-v….10 over ….9 and ignores other products' tags", { timeout: 120_000 }, () => {
    const remote = makeRemote({ tags: false });
    const src = join(dirname(remote), "src");
    git(src, "tag", "worker-v2026.12.27.9", "HEAD~1");
    git(src, "tag", "worker-v2026.12.27.10", "HEAD~1");
    git(src, "tag", "extension-v9.9.9", "HEAD");
    git(src, "push", "-q", remote, "--tags");
    const install = makeInstall(remote, "main", 2);

    update(shell, install);

    expect(git(install, "describe", "--tags", "--match", "worker-v*")).toBe("worker-v2026.12.27.10");
  });
});

// The installers, re-run on an existing install (how a machine that missed
// the updater's migration gets fixed). With --tag they never ask GitHub.
// bootstrap.sh refuses Git Bash on Windows by design, so bash runs on Linux
// and macOS only.
const INSTALLERS: Shell[] = [
  ...(BASH && process.platform !== "win32" ? (["bash"] as const) : []),
  ...(process.platform === "win32" ? (["powershell"] as const) : []),
];

describe.each(INSTALLERS)("bootstrap (%s) over an existing install", (shell) => {
  it("moves to the release and carries the local files into app/worker", { timeout: 180_000 }, () => {
    const remote = makeRemote({ tags: true });
    const install = makeInstall(remote, "refs/tags/worker-v2026.12.20");
    const [exe, argv] =
      shell === "bash"
        ? [BASH!, [join(HERE, "bootstrap.sh"), "--dir", install, "--tag", "worker-v2026.12.27"]]
        : [
            "powershell.exe",
            [
              "-NoProfile",
              "-ExecutionPolicy",
              "Bypass",
              "-File",
              join(HERE, "bootstrap.ps1"),
              "-Dir",
              install,
              "-Tag",
              "worker-v2026.12.27",
            ],
          ];
    execFileSync(exe, argv, {
      cwd: install,
      encoding: "utf8",
      env: {
        ...process.env,
        SETUP_MARKER: join(install, "setup-ran.txt"),
        npm_config_audit: "false",
        npm_config_fund: "false",
        npm_config_update_notifier: "false",
      },
      stdio: ["ignore", "pipe", "pipe"],
    });

    expect(git(install, "describe", "--tags")).toBe("worker-v2026.12.27");
    expect(readFileSync(join(install, "app", "worker", "config.json"), "utf8")).toBe('{"machine_id":"m1"}');
    expect(existsSync(join(install, "app", "worker", "llama-builds", "b1", "llama-server"))).toBe(true);
    expect(existsSync(join(install, "worker"))).toBe(false);
    // It handed over to the setup script in the new place.
    expect(readFileSync(join(install, "setup-ran.txt"), "utf8").trim().replace(/\\/g, "/")).toMatch(
      /\/install\/app\/worker$/
    );
  });
});
