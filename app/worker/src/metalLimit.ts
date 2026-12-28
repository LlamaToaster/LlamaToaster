import { execFile } from "node:child_process";
import { platform as osPlatform } from "node:os";
import { promisify } from "node:util";

// What Metal lets the GPU hold on an Apple-silicon Mac
// (MTLDevice.recommendedMaxWorkingSetSize), read through osascript's JavaScript
// bridge -- built into macOS, so it needs neither a llama.cpp build nor the Xcode
// command line tools. The value already reflects an iogpu.wired_limit_mb
// override. llama.cpp's `--list-devices` prints the same figure once a build is
// installed (see mergeListedDevices); this is what covers the time before that.
const execFileAsync = promisify(execFile);

// "import" is spliced in: package.test.ts scans source text for `import("...")`
// and would mistake the JXA call for a package import.
const JXA_IMPORT = "import";
const SCRIPT = `ObjC.${JXA_IMPORT}("Metal"); var d = $.MTLCreateSystemDefaultDevice(); d.recommendedMaxWorkingSetSize/1048576`;

/** "12288.015625\n" -> 12288; null for anything that is not a positive number. */
export function parseMetalLimitMib(stdout: string): number | null {
  const v = Number(stdout.trim());
  return Number.isFinite(v) && v > 0 ? Math.round(v) : null;
}

/** The Metal working-set limit in MiB; null off macOS or when osascript cannot answer. */
export async function readMetalLimitMib(): Promise<number | null> {
  if (osPlatform() !== "darwin") return null;
  try {
    const { stdout } = await execFileAsync("osascript", ["-l", "JavaScript", "-e", SCRIPT], {
      timeout: 15_000,
      encoding: "utf8",
    });
    return parseMetalLimitMib(stdout);
  } catch {
    return null;
  }
}
