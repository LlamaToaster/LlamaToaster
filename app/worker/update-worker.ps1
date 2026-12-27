# Brings this install's code and dependencies up to date. Called by
# `toaster update` (the shim setup-worker.ps1 writes), which only starts the
# worker if this exits 0 -- so every failure below exits non-zero with the
# real reason, rather than falling through to an old copy of the code that
# looks, from the outside, like an update that did nothing.
#
# Handles three shapes of install:
#   - a git checkout (the normal case): fetch + reset --hard to the latest
#     worker-v* release tag (or to -Tag / -Branch when given)
#   - a folder with no .git (installed from the zip fallback on a machine
#     that had no git at the time): turned into a checkout in place, same
#     sparse worker/+shared/ layout bootstrap.ps1 uses. Untracked files --
#     worker\config.json, llama\, models\ -- are never touched by git here.
#   - no git on this machine at all: stops and says how to get it.
#
# Usage: .\app\worker\update-worker.ps1 [-Tag worker-vYYYY.MM.DD | -Branch main]
#
# With neither it takes the newest worker-v* tag on GitHub, and the tip of
# main only while no such tag exists yet. -Branch is for development.
#
# The code may live in worker\ (today) or app\worker\ (after the repository
# takes in the browser extension). Whichever the fetched code has is used,
# and on the switch the files git doesn't track -- config.json,
# llama-builds\, logs\ and the rest -- move across with it
# (Move-WorkerState). Same rules as update-worker.sh.

param(
    [string]$Branch = "",
    [string]$Tag = ""
)

$ErrorActionPreference = "Stop"

# The checkout's root. This script sits in worker\ or app\worker\ -- two
# levels up only when that is really the new layout (root package.json
# beside app\), so an old install in a folder named "app" stays one up.
$RepoRoot = Split-Path -Parent $PSScriptRoot
if ((Split-Path -Leaf $PSScriptRoot) -eq 'worker' -and (Split-Path -Leaf $RepoRoot) -eq 'app') {
    $up = Split-Path -Parent $RepoRoot
    if (Test-Path (Join-Path $up "package.json")) { $RepoRoot = $up }
}
$RepoUrl = "https://github.com/LlamaToaster/LlamaToaster.git"

# app\worker once the repository moved the worker there, worker\ before.
function Get-WorkerDir {
    $new = Join-Path $RepoRoot "app\worker"
    if (Test-Path (Join-Path $new "package.json")) { return $new }
    return (Join-Path $RepoRoot "worker")
}

# worker-v* tags that have a published GitHub release, or $null when the list
# can't be had (no network, not on GitHub, rate limit) -- the caller then falls
# back to the newest tag. The release workflow publishes one only for a tag on
# main whose tests passed on Linux and Windows, so a mistaken tag (or one whose
# tests failed) is never installed. LLAMATOASTER_RELEASES_JSON names a file to
# read instead (tests).
function Get-ReleasedWorkerTags {
    param([string]$Slug)
    try {
        if ($env:LLAMATOASTER_RELEASES_JSON) {
            $releases = Get-Content -Raw -LiteralPath $env:LLAMATOASTER_RELEASES_JSON | ConvertFrom-Json
        } elseif ($Slug) {
            [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
            $releases = Invoke-RestMethod -TimeoutSec 20 -Uri "https://api.github.com/repos/$Slug/releases?per_page=100"
        } else {
            return $null
        }
    } catch {
        return $null
    }
    return ,@($releases | ForEach-Object { $_ } | ForEach-Object { "$($_.tag_name)" } | Where-Object { $_ -match '^worker-v[0-9][0-9.]*$' })
}

# The newest of $Tags, sorted as numbers field by field so .10 comes after .9;
# kept to those in $Released unless that is $null.
function Select-NewestWorkerTag {
    param([string[]]$Tags, $Released)
    $Tags = @($Tags | Where-Object { $_ })
    if ($null -ne $Released) {
        $Tags = @($Tags | Where-Object { $Released -contains $_ })
    } elseif ($Tags.Count -gt 0) {
        Write-Host "Couldn't read the list of releases from GitHub -- taking the newest worker-v* tag." -ForegroundColor Yellow
    }
    if ($Tags.Count -eq 0) { return $null }
    return ($Tags | Sort-Object -Property @{ Expression = {
        (($_ -replace '^worker-v', '') -split '\.' | ForEach-Object { '{0:D8}' -f [int]$_ }) -join '.'
    } } | Select-Object -Last 1)
}

# Newest released worker-v* tag on origin, or $null.
function Get-LatestWorkerTag {
    $r = Invoke-Git @('ls-remote', '--tags', '--refs', 'origin', 'worker-v*')
    if ($r.Exit -ne 0) { return $null }
    $tags = @($r.Output -split "`n" | ForEach-Object {
        if ($_ -match 'refs/tags/(worker-v[0-9][0-9.]*)\s*$') { $Matches[1] }
    })
    $slug = $null
    $url = (Invoke-Git @('remote', 'get-url', 'origin')).Output
    if ($url -match 'github\.com[:/](.+?)(\.git)?/?$') { $slug = $Matches[1] }
    $released = Get-ReleasedWorkerTags $slug
    return Select-NewestWorkerTag $tags $released
}

# After the code moved from $Old to $New, carries over what git left behind
# in $Old (it only removes tracked files). An entry already in $New is kept
# (for a folder, its missing children move in); node_modules is dropped, the
# install below makes a fresh one. What could not move is named, not deleted.
function Move-WorkerState {
    param([string]$Old, [string]$New)
    if (-not (Test-Path $Old) -or $Old -eq $New) { return }
    Write-Host "The worker's code moved to $New -- moving its local files across..."
    Remove-Item -Recurse -Force (Join-Path $Old "node_modules") -ErrorAction SilentlyContinue
    foreach ($entry in @(Get-ChildItem -Force -LiteralPath $Old)) {
        $target = Join-Path $New $entry.Name
        if (-not (Test-Path -LiteralPath $target)) {
            Move-Item -LiteralPath $entry.FullName -Destination $target
        } elseif ($entry.PSIsContainer -and (Test-Path -LiteralPath $target -PathType Container)) {
            foreach ($child in @(Get-ChildItem -Force -LiteralPath $entry.FullName)) {
                $childTarget = Join-Path $target $child.Name
                if (-not (Test-Path -LiteralPath $childTarget)) { Move-Item -LiteralPath $child.FullName -Destination $childTarget }
            }
            if (@(Get-ChildItem -Force -LiteralPath $entry.FullName).Count -eq 0) { Remove-Item -LiteralPath $entry.FullName }
        }
    }
    $left = @(Get-ChildItem -Force -LiteralPath $Old)
    if ($left.Count -eq 0) {
        Remove-Item -LiteralPath $Old
        Write-Host "Moved. $Old is gone."
    } else {
        Write-Host "Moved what could be moved. Left in $Old (already present in $New): $(($left.Name) -join ', ')" -ForegroundColor Yellow
    }
}

function Fail {
    param([string]$Message)
    Write-Host ""
    Write-Host $Message -ForegroundColor Red
    Write-Host "Nothing was started. Fix the problem above, then run: toaster update" -ForegroundColor Red
    exit 1
}

# git writes routine progress to stderr, which $ErrorActionPreference=Stop
# would turn into a terminating error -- same wrapper as bootstrap.ps1. Output
# is kept (not just printed) so a failure can be matched against the known
# causes below and given a specific fix instead of a generic one.
function Invoke-Git {
    param([string[]]$GitArgs)
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    # "$_" turns each stderr ErrorRecord back into git's plain message line --
    # Out-String on the record itself prints PowerShell's NativeCommandError
    # boilerplate around it.
    $output = & git -C $RepoRoot @GitArgs 2>&1 | ForEach-Object { "$_" } | Out-String
    $exitCode = $LASTEXITCODE
    $ErrorActionPreference = $prevEap
    return [pscustomobject]@{ Exit = $exitCode; Output = $output.Trim() }
}

function Assert-Git {
    param([string[]]$GitArgs, [string]$What)
    $r = Invoke-Git $GitArgs
    if ($r.Exit -eq 0) { return $r }
    Write-Host $r.Output
    $hint = ""
    if ($r.Output -match 'dubious ownership') {
        $hint = "git refuses to use $RepoRoot because the folder is owned by a different Windows account. Trust it with:`n  git config --global --add safe.directory `"$($RepoRoot -replace '\\','/')`""
    } elseif ($r.Output -match 'index\.lock') {
        $hint = "A previous git command was interrupted and left a lock file. If no other git command is running, delete:`n  $RepoRoot\.git\index.lock"
    } elseif ($r.Output -match 'Could not resolve host|unable to access|Failed to connect|timed out') {
        $hint = "Could not reach GitHub -- check this machine's internet connection."
    }
    if ($hint) { Write-Host ""; Write-Host $hint -ForegroundColor Yellow }
    Fail "Update failed while trying to $What (git exit $($r.Exit))."
}

# A worker already running from this folder holds node_modules files open
# (tsx's esbuild.exe above all), which makes `npm install` fail with
# EBUSY/EPERM -- and even when it doesn't, that worker keeps running the old
# code. tsx's own command line always carries the absolute node_modules path,
# so that's what identifies "a worker from THIS install" rather than any
# node process.
# worker\node_modules is where tsx lives now; root node_modules is where a
# worker still on the pre-worker\package.json code runs it from.
$tsxMarkers = @(
    (Join-Path $RepoRoot "worker\node_modules\tsx").ToLower(),
    (Join-Path $RepoRoot "app\worker\node_modules\tsx").ToLower(),
    (Join-Path $RepoRoot "node_modules\tsx").ToLower()
)
$running = @(Get-CimInstance Win32_Process -Filter "Name='node.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $cl = $_.CommandLine; $cl -and @($tsxMarkers | Where-Object { $cl.ToLower().Contains($_) }).Count -gt 0 })
if ($running.Count -gt 0) {
    Fail "A worker from $RepoRoot is still running (PID $(($running.ProcessId) -join ', ')). Stop it with Ctrl+C in its window first."
}

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    Fail "git is not installed, so this install can't be updated in place. Install it (winget install --id Git.Git -e), open a new terminal, and run toaster update again."
}

if (Test-Path (Join-Path $RepoRoot ".git")) {
    $before = (Invoke-Git @('rev-parse', '--short', 'HEAD')).Output
} else {
    Write-Host "$RepoRoot is not a git checkout yet (it was installed from a zip) -- converting it so it can be updated."
    Assert-Git @('init', '--quiet') "initialise a git repository" | Out-Null
    Assert-Git @('remote', 'add', 'origin', $RepoUrl) "add the GitHub remote" | Out-Null
    # Same trimmed layout as a fresh git install (bootstrap.ps1's
    # Set-SparseCheckout). Best-effort, like there: an old git without cone
    # mode just gets the full tree.
    if ((Invoke-Git @('sparse-checkout', 'init', '--cone')).Exit -eq 0) {
        Invoke-Git @('sparse-checkout', 'set', 'worker', 'app/worker', 'shared') | Out-Null
    }
    $before = $null
}
# An install made before app\worker existed has worker + shared in its sparse
# set; add app/worker so the code is checked out wherever it lives. Only
# touches checkouts that are already sparse.
if ((Invoke-Git @('config', '--get', 'core.sparseCheckout')).Output -eq 'true') {
    Invoke-Git @('sparse-checkout', 'set', 'worker', 'app/worker', 'shared') | Out-Null
}

$oldWorkerDir = Get-WorkerDir

if ($Branch -and $Tag) { Fail "Give -Tag or -Branch, not both." }
if (-not $Branch -and -not $Tag) {
    $Tag = Get-LatestWorkerTag
    if (-not $Tag) { $Branch = "main" }
}
if ($Tag) {
    Write-Host "Fetching release $Tag..."
    # Into a local tag as well, so the worker can report it (codeVersion.ts).
    Assert-Git @('fetch', '--force', 'origin', "refs/tags/${Tag}:refs/tags/${Tag}") "download release $Tag" | Out-Null
} else {
    Write-Host "Fetching latest $Branch..."
    Assert-Git @('fetch', 'origin', $Branch) "download the latest code" | Out-Null
}
Assert-Git @('reset', '--hard', 'FETCH_HEAD') "switch this install to the new code" | Out-Null
$after = (Invoke-Git @('rev-parse', '--short', 'HEAD')).Output

if (-not $before) {
    Write-Host "Converted to a git checkout at $after." -ForegroundColor Green
} elseif ($before -eq $after) {
    Write-Host "Already up to date ($after)." -ForegroundColor Green
} else {
    Write-Host "Updated ${before} -> ${after}:" -ForegroundColor Green
    Write-Host (Invoke-Git @('log', '--oneline', '--no-decorate', "$before..$after")).Output
}

$workerDir = Get-WorkerDir
Move-WorkerState -Old $oldWorkerDir -New $workerDir
$workerRel = $workerDir.Substring($RepoRoot.Length).TrimStart('\', '/')

Write-Host ""
Write-Host "Installing worker dependencies (npm install --prefix $workerRel)..."
Push-Location $RepoRoot
# Only the worker's own package.json runtime deps -- see setup-worker.ps1.
npm install --prefix $workerRel --omit=dev --ignore-scripts
$npmExit = $LASTEXITCODE
Pop-Location
# Installs from before worker\package.json existed have the whole repo's
# dependency tree (server, test tooling) in the root node_modules, which
# nothing on a worker uses any more. Only removed on a worker-only checkout
# (no server\ folder) -- a dev checkout needs it -- and only after the
# running-worker check above passed. Best-effort: leftovers are just disk.
if ($npmExit -eq 0 -and -not (Test-Path (Join-Path $RepoRoot "server")) -and -not (Test-Path (Join-Path $RepoRoot "app\server")) -and (Test-Path (Join-Path $RepoRoot "node_modules"))) {
    Write-Host "Removing the old full-repo node_modules (no longer used by the worker)..."
    Remove-Item -Recurse -Force (Join-Path $RepoRoot "node_modules") -ErrorAction SilentlyContinue
}
if ($npmExit -ne 0) {
    Fail "npm install failed (exit $npmExit). The code is updated but its dependencies may not be. If the error mentions EBUSY/EPERM, close every worker window and any editor open in $RepoRoot, then retry."
}
# Registers (or re-points) the Chrome extension's VRAM host -- how a worker
# installed before the host existed, or whose code just moved, picks it up.
# Never fatal.
try { & (Join-Path $workerDir "chrome-host\register.ps1") } catch { Write-Warning "Chrome VRAM host not registered: $_" }
exit 0
