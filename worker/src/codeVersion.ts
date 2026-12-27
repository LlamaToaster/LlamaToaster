// Which code this worker is running, reported on every heartbeat so the
// Workers page (and the operator, before a layout change such as the move
// into app/) can see which machines have taken an update.
//
// Read once at startup: `toaster update` restarts the worker, so the code
// cannot change under a running process.
//
// `git describe` against worker-v* release tags gives
//   worker-v2026.12.27            on a release
//   worker-v2026.12.27-3-gabc1234 three commits past it
//   abc1234                       no release tag reachable (--always)
// and "-dirty" when tracked files were edited by hand. Run from the worker's
// own folder, which works whether the folder is the repository root's
// worker/ or app/worker/, and under a sparse checkout. An install with no
// git (the tarball/zip fallback) reports null.
import { execFile } from "node:child_process";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";

const execFileAsync = promisify(execFile);

export const WORKER_DIR = resolve(dirname(fileURLToPath(import.meta.url)), "..");

export async function readCodeVersion(dir: string = WORKER_DIR): Promise<string | null> {
  try {
    const { stdout } = await execFileAsync(
      "git",
      ["-C", dir, "describe", "--tags", "--match", "worker-v*", "--always", "--dirty"],
      { timeout: 5000, windowsHide: true }
    );
    const version = stdout.trim();
    return version.length > 0 && version.length <= 128 ? version : null;
  } catch {
    return null;
  }
}
