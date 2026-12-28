import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { readCodeVersion } from "./codeVersion.js";

const dirs: string[] = [];
afterEach(() => {
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true });
});

function git(cwd: string, ...args: string[]): void {
  execFileSync(
    "git",
    ["-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false", ...args],
    { cwd, stdio: "ignore" }
  );
}

function repoWithCommit(): { root: string; workerDir: string } {
  const root = mkdtempSync(join(tmpdir(), "lt-codever-"));
  dirs.push(root);
  const workerDir = join(root, "app", "worker");
  mkdirSync(workerDir, { recursive: true });
  writeFileSync(join(workerDir, "a.txt"), "1");
  git(root, "init", "-q");
  git(root, "add", ".");
  git(root, "commit", "-q", "-m", "one");
  return { root, workerDir };
}

describe("readCodeVersion", () => {
  it("names the worker-v* release, from a folder below the repository root", async () => {
    const { root, workerDir } = repoWithCommit();
    git(root, "tag", "worker-v2026.12.27");
    git(root, "tag", "extension-v1.4.0");
    expect(await readCodeVersion(workerDir)).toBe("worker-v2026.12.27");
  });

  it("counts commits past the release, and ignores other products' tags", async () => {
    const { root, workerDir } = repoWithCommit();
    git(root, "tag", "worker-v2026.12.27");
    writeFileSync(join(workerDir, "a.txt"), "2");
    git(root, "commit", "-q", "-am", "two");
    git(root, "tag", "extension-v1.4.0");
    expect(await readCodeVersion(workerDir)).toMatch(/^worker-v2026\.12\.27-1-g[0-9a-f]+$/);
  });

  it("falls back to the commit, and marks hand-edited files", async () => {
    const { workerDir } = repoWithCommit();
    writeFileSync(join(workerDir, "a.txt"), "edited");
    expect(await readCodeVersion(workerDir)).toMatch(/^[0-9a-f]{7,}-dirty$/);
  });

  it("is null outside a git checkout", async () => {
    const dir = mkdtempSync(join(tmpdir(), "lt-codever-nogit-"));
    dirs.push(dir);
    expect(await readCodeVersion(dir)).toBeNull();
  });
});
