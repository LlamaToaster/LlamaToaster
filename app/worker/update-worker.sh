#!/usr/bin/env bash
# Brings this install's code and dependencies up to date. Called by
# `toaster update` (the shim setup-worker.sh writes), which only starts the
# worker if this exits 0 -- so every failure below exits non-zero with the
# real reason, rather than falling through to an old copy of the code that
# looks, from the outside, like an update that did nothing.
#
# Handles three shapes of install:
#   - a git checkout (the normal case): fetch + reset --hard to the latest
#     worker-v* release tag (or to --tag / --branch when given)
#   - a folder with no .git (installed from the tarball fallback on a machine
#     that had no git at the time): turned into a checkout in place, same
#     sparse worker/+shared/ layout bootstrap.sh uses. Untracked files --
#     app/worker/config.json, llama/, models/ -- are never touched by git here.
#   - no git on this machine at all: stops and says how to get it.
#
# Usage: ./app/worker/update-worker.sh [--tag worker-vYYYY.MM.DD | --branch main]
#
# With neither option it takes the newest worker-v* tag on GitHub, and the
# tip of main only while no such tag exists yet. --branch is for development.
#
# The code may live in worker/ (today) or app/worker/ (after the repository
# takes in the browser extension). Whichever the fetched code has is used,
# and on the switch the files git doesn't track -- config.json, llama-builds/,
# logs/, and the rest -- are moved across with it (migrate_worker_state).
#
# Everything lives inside main(), called on the last line: `git reset --hard`
# below can rewrite THIS file mid-run, and bash reads scripts incrementally --
# a function body is parsed in full before any of it executes, so the old
# copy runs to completion no matter what lands on disk.

# worker-v* tags that have a published GitHub release, one per line. The
# release workflow publishes one only for a tag on main whose tests passed on
# Linux and Windows, so a mistaken tag (or one whose tests failed) is never
# installed. Fails when the list can't be had (no network, not on GitHub, rate
# limit); the caller then falls back to the newest tag. $1 is owner/repo.
# LLAMATOASTER_RELEASES_JSON names a file to read instead (tests).
released_worker_tags() {
  local json
  if [ -n "${LLAMATOASTER_RELEASES_JSON:-}" ]; then
    json="$(cat "$LLAMATOASTER_RELEASES_JSON")" || return 1
  else
    [ -n "$1" ] && command -v curl >/dev/null 2>&1 || return 1
    json="$(curl -fsSL --max-time 20 "https://api.github.com/repos/$1/releases?per_page=100" 2>/dev/null)" || return 1
  fi
  printf '%s\n' "$json" \
    | grep -o '"tag_name"[[:space:]]*:[[:space:]]*"worker-v[0-9][0-9.]*"' \
    | sed 's/.*"\(worker-v[0-9][0-9.]*\)"$/\1/' || true
}

# Keeps the lines of stdin that are in the list $1 (one per line).
only_listed() {
  local line
  while IFS= read -r line; do
    [ -n "$line" ] || continue
    case "
$1
" in *"
$line
"*) printf '%s\n' "$line" ;; esac
  done
}

# Newest released worker-v* tag on remote $2 of checkout $1, or nothing. Tags
# are worker-vYYYY.MM.DD with an optional .N for a second release on the same
# day; sorted field by field so .10 comes after .9. Plain POSIX sort, so macOS
# works too.
latest_worker_tag() {
  local tags url slug released
  tags="$(git -C "$1" ls-remote --tags --refs "$2" 'worker-v*' 2>/dev/null \
    | sed -n 's#.*refs/tags/\(worker-v[0-9][0-9.]*\)$#\1#p')"
  url="$(git -C "$1" remote get-url "$2" 2>/dev/null)" || url=""
  case "$url" in
    *github.com[:/]*) slug="${url#*github.com[:/]}"; slug="${slug%.git}"; slug="${slug%/}" ;;
    *) slug="" ;;
  esac
  if released="$(released_worker_tags "$slug")"; then
    tags="$(printf '%s\n' "$tags" | only_listed "$released")"
  elif [ -n "$tags" ]; then
    echo "Couldn't read the list of releases from GitHub -- taking the newest worker-v* tag." >&2
  fi
  [ -n "$tags" ] || return 0
  printf '%s\n' "$tags" | sort -t. -k1,1 -k2,2n -k3,3n -k4,4n | tail -n 1
}

# The folder the worker's code is in: app/worker/ once the repository has
# moved it there, worker/ before.
worker_dir_of() {
  if [ -f "$1/app/worker/package.json" ]; then echo "$1/app/worker"; else echo "$1/worker"; fi
}

# After the code moved from $1 (worker/) to $2 (app/worker/), carries over
# everything git left behind in $1 -- it only ever removes tracked files.
# An entry already present in $2 is kept as is (for a folder, its missing
# children are moved in); node_modules is dropped, the install below makes a
# fresh one. Whatever could not be moved is named, never deleted.
migrate_worker_state() {
  local old="$1" new="$2" entry name child
  [ -d "$old" ] || return 0
  [ "$old" != "$new" ] || return 0
  echo "The worker's code moved to ${new#"$3"/} -- moving its local files across..."
  rm -rf "$old/node_modules"
  for entry in "$old"/* "$old"/.[!.]* "$old"/..?*; do
    [ -e "$entry" ] || [ -L "$entry" ] || continue
    name="$(basename "$entry")"
    if [ ! -e "$new/$name" ] && [ ! -L "$new/$name" ]; then
      mv "$entry" "$new/$name"
    elif [ -d "$entry" ] && [ -d "$new/$name" ]; then
      for child in "$entry"/* "$entry"/.[!.]* "$entry"/..?*; do
        [ -e "$child" ] || [ -L "$child" ] || continue
        [ -e "$new/$name/$(basename "$child")" ] || mv "$child" "$new/$name/"
      done
      rmdir "$entry" 2>/dev/null || true
    fi
  done
  if rmdir "$old" 2>/dev/null; then
    echo "Moved. $old is gone."
  else
    echo "Moved what could be moved. Left in $old (already present in $new):" >&2
    ls -A "$old" >&2 || true
  fi
}

main() {
  local branch="" tag=""
  while [ $# -gt 0 ]; do
    case "$1" in
      --branch) branch="$2"; shift 2 ;;
      --tag) tag="$2"; shift 2 ;;
      *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
  done

  # The checkout's root. This script sits in worker/ or, once the repository
  # moved the worker, app/worker/ -- two levels up only when that is really
  # the new layout (root package.json beside app/), so an old install in a
  # folder named "app" stays one level up. Same rule as setup-worker.sh.
  local script_dir repo_root
  script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  repo_root="$(dirname "$script_dir")"
  case "$script_dir" in
    */app/worker)
      if [ -f "${script_dir%/app/worker}/package.json" ]; then repo_root="${script_dir%/app/worker}"; fi ;;
  esac
  local repo_url="https://github.com/LlamaToaster/LlamaToaster.git"
  # Private Node.js downloaded by bootstrap.sh, if this machine needed one.
  if [ -x "$repo_root/.node/bin/node" ]; then
    export PATH="$repo_root/.node/bin:$PATH"
  fi

  fail() {
    echo "" >&2
    echo "$1" >&2
    echo "Nothing was started. Fix the problem above, then run: toaster update" >&2
    exit 1
  }

  # Runs git, and on failure prints its output plus a specific fix for the
  # known causes before failing.
  run_git() {
    local what="$1"; shift
    local out code=0
    out="$(git -C "$repo_root" "$@" 2>&1)" || code=$?
    if [ "$code" -eq 0 ]; then
      [ -z "$out" ] || printf '%s\n' "$out"
      return 0
    fi
    printf '%s\n' "$out" >&2
    case "$out" in
      *"dubious ownership"*)
        echo "" >&2
        echo "git refuses to use $repo_root because it's owned by a different user. Trust it with:" >&2
        echo "  git config --global --add safe.directory \"$repo_root\"" >&2 ;;
      *index.lock*)
        echo "" >&2
        echo "A previous git command was interrupted and left a lock file. If no other git command is running, delete:" >&2
        echo "  $repo_root/.git/index.lock" >&2 ;;
      *"Could not resolve host"*|*"unable to access"*|*"Failed to connect"*|*"timed out"*)
        echo "" >&2
        echo "Could not reach GitHub -- check this machine's internet connection." >&2 ;;
    esac
    fail "Update failed while trying to $what (git exit $code)."
  }

  # A worker still running from this folder keeps running the old code. On
  # Linux, /proc gives each process's working directory; `npm run worker`
  # always runs from the repo root. No /proc (macOS): skip the check.
  if [ -d /proc/self ]; then
    local pids="" p
    for p in /proc/[0-9]*; do
      if [ "$(readlink "$p/cwd" 2>/dev/null)" = "$repo_root" ] \
        && tr '\0' ' ' < "$p/cmdline" 2>/dev/null | grep -q 'tsx.*worker/src/index.ts'; then
        pids="$pids ${p#/proc/}"
      fi
    done
    if [ -n "$pids" ]; then
      fail "A worker from $repo_root is still running (PID$pids). Stop it with Ctrl+C in its window first."
    fi
  fi

  command -v git >/dev/null 2>&1 \
    || fail "git is not installed, so this install can't be updated in place. Install git with your package manager, then run toaster update again."

  local before=""
  if [ -d "$repo_root/.git" ]; then
    before="$(git -C "$repo_root" rev-parse --short HEAD 2>/dev/null || true)"
  else
    echo "$repo_root is not a git checkout yet (it was installed from a tarball) -- converting it so it can be updated."
    run_git "initialise a git repository" init --quiet
    run_git "add the GitHub remote" remote add origin "$repo_url"
    # Same trimmed layout as a fresh git install. Best-effort, like
    # bootstrap.sh: an old git without cone mode just gets the full tree.
    if git -C "$repo_root" sparse-checkout init --cone >/dev/null 2>&1; then
      git -C "$repo_root" sparse-checkout set worker app/worker shared >/dev/null 2>&1 || true
    fi
  fi
  # An install made before app/worker/ existed has worker + shared in its
  # sparse set; add app/worker so the code is checked out wherever it lives.
  # Only touches checkouts that are already sparse.
  if [ "$(git -C "$repo_root" config --get core.sparseCheckout 2>/dev/null)" = "true" ]; then
    git -C "$repo_root" sparse-checkout set worker app/worker shared >/dev/null 2>&1 || true
  fi

  local old_worker_dir
  old_worker_dir="$(worker_dir_of "$repo_root")"

  if [ -n "$branch" ] && [ -n "$tag" ]; then
    fail "Give --tag or --branch, not both."
  fi
  if [ -z "$branch" ] && [ -z "$tag" ]; then
    tag="$(latest_worker_tag "$repo_root" origin)" || true
    [ -n "$tag" ] || branch="main"
  fi
  if [ -n "$tag" ]; then
    echo "Fetching release $tag..."
    # Into a local tag as well, so the worker can report it (codeVersion.ts).
    run_git "download release $tag" fetch --quiet --force origin "refs/tags/$tag:refs/tags/$tag"
  else
    echo "Fetching latest $branch..."
    run_git "download the latest code" fetch --quiet origin "$branch"
  fi
  run_git "switch this install to the new code" reset --hard --quiet FETCH_HEAD
  local after
  after="$(git -C "$repo_root" rev-parse --short HEAD)"

  if [ -z "$before" ]; then
    echo "Converted to a git checkout at $after."
  elif [ "$before" = "$after" ]; then
    echo "Already up to date ($after)."
  else
    echo "Updated $before -> $after:"
    git -C "$repo_root" log --oneline --no-decorate "$before..$after"
  fi

  local worker_dir
  worker_dir="$(worker_dir_of "$repo_root")"
  migrate_worker_state "$old_worker_dir" "$worker_dir" "$repo_root"
  local worker_rel="${worker_dir#"$repo_root"/}"

  echo ""
  echo "Installing worker dependencies (npm install --prefix $worker_rel)..."
  # Only the worker's own package.json runtime deps -- see setup-worker.sh.
  (cd "$repo_root" && npm install --prefix "$worker_rel" --omit=dev --ignore-scripts) \
    || fail "npm install failed. The code is updated but its dependencies may not be."

  # Registers (or re-points) the Chrome extension's VRAM host -- how a worker
  # installed before the host existed, or whose code just moved, picks it up.
  # Never fatal.
  sh "$worker_dir/chrome-host/register.sh" || echo "Warning: Chrome VRAM host not registered." >&2

  # Installs from before app/worker/package.json existed have the whole repo's
  # dependency tree in the root node_modules, which nothing on a worker uses
  # any more. Only removed on a worker-only checkout (no server/ folder) -- a
  # dev checkout needs it -- and only after the running-worker check above.
  if [ ! -d "$repo_root/server" ] && [ ! -d "$repo_root/app/server" ] && [ -d "$repo_root/node_modules" ]; then
    echo "Removing the old full-repo node_modules (no longer used by the worker)..."
    rm -rf "$repo_root/node_modules" || true
  fi
}

main "$@"
exit 0
