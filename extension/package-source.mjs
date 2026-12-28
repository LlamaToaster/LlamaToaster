// Zips the committed source for addons.mozilla.org's reviewers, who rebuild the add-on
// from it and compare (README.md, "Rebuilding the Firefox package"). The zip holds
// extension/ and the repository's shared/, which the build imports from ../shared.
//
//   npm run package:source   ->  store/build/llamatoaster-<version>-source.zip

import { execFileSync } from "node:child_process";
import { mkdirSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
// git runs from the repository root: from extension/ it refuses the ../shared pathspec.
const root = join(here, "..");
const git = (...args) => execFileSync("git", args, { cwd: root, encoding: "utf8" });
const { version } = JSON.parse(readFileSync(join(here, "manifest.json"), "utf8"));

// The zip holds the last commit: an uncommitted change would be in the add-on and not in its source.
const changed = git("status", "--porcelain", "--untracked-files=no", "--", "extension", "shared").trim();
if (changed) throw new Error(`Commit these first, the source zip is made from the last commit:\n${changed}`);

const out = join(here, "store", "build", `llamatoaster-${version}-source.zip`);
mkdirSync(dirname(out), { recursive: true });
// Line endings as committed (LF), and without the store images, which no build reads,
// or shared/'s test fixtures. Paths keep their repository prefix (extension/, shared/).
git(
  "-c",
  "core.autocrlf=false",
  "archive",
  "--format=zip",
  "-o",
  out,
  "HEAD",
  "--",
  "extension",
  "shared",
  ":!extension/store/media",
  ":!shared/__fixtures__"
);
console.log(`${out}\n  from commit ${git("rev-parse", "--short", "HEAD").trim()}`);
