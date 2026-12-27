# Standalone installer for the LlamaToaster browser extension's local VRAM helper (Windows).
# No admin rights, no Node.js, no git, no account, no background service, no network calls after install.
# Chrome/Edge/Brave/Firefox starts this read-only host on demand via native messaging.
#
# Install or update (PowerShell):
#   irm https://llamatoaster.com/helper.ps1 | iex
# (302 redirect to https://raw.githubusercontent.com/LlamaToaster/LlamaToaster/main/extension/helper/install.ps1)
#
# Uninstall (PowerShell):
#   iex "& { $(irm https://llamatoaster.com/helper.ps1) } -Uninstall"

param(
    [switch]$Uninstall,
    [string]$Branch = "main"
)

$ErrorActionPreference = "Stop"

$InstallDir = Join-Path $env:LOCALAPPDATA "LlamaToaster\helper"
$BaseUrl = "https://raw.githubusercontent.com/LlamaToaster/LlamaToaster/$Branch/extension/helper"

if ($Uninstall) {
    $reg = Join-Path $InstallDir "register.ps1"
    if (Test-Path -LiteralPath $reg) {
        & $reg -Uninstall
    } else {
        $name = "com.llamatoaster.vram"
        $manifest = Join-Path $InstallDir "$name.json"
        foreach ($b in @("Google\Chrome", "Microsoft\Edge", "BraveSoftware\Brave-Browser", "Chromium", "Mozilla")) {
            $key = "HKCU:\Software\$b\NativeMessagingHosts\$name"
            $cur = try { (Get-ItemProperty -Path $key -Name "(default)" -ErrorAction Stop)."(default)" } catch { $null }
            if ($cur -and (($cur -ieq $manifest) -or ($cur -ieq (Join-Path $InstallDir "$name.firefox.json")))) {
                Remove-Item $key -ErrorAction SilentlyContinue
            }
        }
    }
    if (Test-Path -LiteralPath $InstallDir) {
        Remove-Item -LiteralPath $InstallDir -Recurse -Force
    }
    Write-Host "LlamaToaster local helper removed." -ForegroundColor Green
    return
}

try {
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
} catch {}

try {
    if ((Get-ExecutionPolicy -Scope Process) -eq "Undefined") {
        Set-ExecutionPolicy -ExecutionPolicy Bypass -Scope Process -Force
    }
} catch {}

New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null

foreach ($file in @("vram-host.ps1", "vram-host.bat", "register.ps1")) {
    $dest = Join-Path $InstallDir $file
    Invoke-WebRequest -Uri "$BaseUrl/$file" -OutFile $dest -UseBasicParsing
}

& (Join-Path $InstallDir "register.ps1")

Write-Host ""
Write-Host "LlamaToaster local helper installed in $InstallDir" -ForegroundColor Green
Write-Host "Registered for Chrome, Edge, Brave, Chromium and Firefox (current user only, no background service)."
Write-Host "Reopen the LlamaToaster popup to see live free VRAM."
Write-Host ""
Write-Host "To remove later:" -ForegroundColor DarkGray
Write-Host "  & `"$InstallDir\register.ps1`" -Uninstall; Remove-Item -Recurse -Force `"$InstallDir`"" -ForegroundColor DarkGray
