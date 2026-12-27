# Registers the LlamaToaster local VRAM helper with Chrome, Edge, Brave, Chromium and Firefox so the
# extension can read VRAM -- installed before or after the extension, either order works
# (Chrome reads the registration on every call). Current user only, no admin.
# Called by helper/install.ps1 and the LlamaToaster worker setup/update scripts; safe to re-run.
# -Uninstall removes the registration.
param([switch]$Uninstall)
$ErrorActionPreference = 'Stop'
$name = 'com.llamatoaster.vram'
# Every LlamaToaster extension ID allowed to call the host: the unpacked build
# (fixed by the "key" in extension/manifest.json in the LlamaToaster repository) and the
# Chrome Web Store build, which has no key and so its own ID. Without the store ID
# Chrome refuses the host and the popup shows an estimated 0 GB in use.
$extensionIds = @('odghfahbjacleniojhemnojbiabfebon', 'lmgiomdgkifkclhigbnagcafibbegjmg')
# The Firefox add-on's ID (build.mjs, browser_specific_settings).
$firefoxIds = @('extension@llamatoaster.com')
$dir = Split-Path -Parent $MyInvocation.MyCommand.Path
$manifest = Join-Path $dir "$name.json"
# Firefox names the allowed extensions under another key, and Chrome rejects a manifest without its own: one file each.
$firefoxManifest = Join-Path $dir "$name.firefox.json"
$targets = @(
  @('Google\Chrome', $manifest), @('Microsoft\Edge', $manifest), @('BraveSoftware\Brave-Browser', $manifest), @('Chromium', $manifest),
  @('Mozilla', $firefoxManifest)
)

if ($Uninstall) {
  foreach ($t in $targets) {
    $key = "HKCU:\Software\$($t[0])\NativeMessagingHosts\$name"
    $cur = try { (Get-ItemProperty -Path $key -Name '(default)' -ErrorAction Stop).'(default)' } catch { $null }
    if ($cur -and ($cur -ieq $t[1])) {
      Remove-Item $key -ErrorAction SilentlyContinue
    }
  }
  Remove-Item $manifest, $firefoxManifest -ErrorAction SilentlyContinue
  exit 0
}

$common = [ordered]@{
  name        = $name
  description = 'LlamaToaster VRAM host'
  path        = (Join-Path $dir 'vram-host.bat')
  type        = 'stdio'
}
($common + @{ allowed_origins = @($extensionIds | ForEach-Object { "chrome-extension://$_/" }) }) | ConvertTo-Json | Set-Content -Encoding ascii $manifest
($common + @{ allowed_extensions = $firefoxIds }) | ConvertTo-Json | Set-Content -Encoding ascii $firefoxManifest

foreach ($t in $targets) {
  $key = "HKCU:\Software\$($t[0])\NativeMessagingHosts\$name"
  New-Item -Path $key -Force | Out-Null
  Set-ItemProperty -Path $key -Name '(default)' -Value $t[1]
}
