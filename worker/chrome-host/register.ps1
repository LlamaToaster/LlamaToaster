# Registers the LlamaToaster local VRAM helper with Chrome, Edge, Brave and Chromium so the
# extension can read VRAM -- installed before or after the extension, either order works
# (Chrome reads the registration on every call). Current user only, no admin.
# Called by helper/install.ps1 and the LlamaToaster worker setup/update scripts; safe to re-run.
# -Uninstall removes the registration.
param([switch]$Uninstall)
$ErrorActionPreference = 'Stop'
$name = 'com.llamatoaster.vram'
# Every LlamaToaster extension ID allowed to call the host: the unpacked build
# (fixed by the "key" in manifest.json of the LlamaToaster/extension repo) and the
# Chrome Web Store build, which has no key and so its own ID. Without the store ID
# Chrome refuses the host and the popup shows an estimated 0 GB in use.
$extensionIds = @('odghfahbjacleniojhemnojbiabfebon', 'lmgiomdgkifkclhigbnagcafibbegjmg')
$dir = Split-Path -Parent $MyInvocation.MyCommand.Path
$manifest = Join-Path $dir "$name.json"
$browsers = 'Google\Chrome', 'Microsoft\Edge', 'BraveSoftware\Brave-Browser', 'Chromium'

if ($Uninstall) {
  foreach ($b in $browsers) {
    $key = "HKCU:\Software\$b\NativeMessagingHosts\$name"
    $cur = try { (Get-ItemProperty -Path $key -Name '(default)' -ErrorAction Stop).'(default)' } catch { $null }
    if ($cur -and ($cur -ieq $manifest)) {
      Remove-Item $key -ErrorAction SilentlyContinue
    }
  }
  Remove-Item $manifest -ErrorAction SilentlyContinue
  exit 0
}

[ordered]@{
  name            = $name
  description     = 'LlamaToaster VRAM host'
  path            = (Join-Path $dir 'vram-host.bat')
  type            = 'stdio'
  allowed_origins = @($extensionIds | ForEach-Object { "chrome-extension://$_/" })
} | ConvertTo-Json | Set-Content -Encoding ascii $manifest

foreach ($b in $browsers) {
  $key = "HKCU:\Software\$b\NativeMessagingHosts\$name"
  New-Item -Path $key -Force | Out-Null
  Set-ItemProperty -Path $key -Name '(default)' -Value $manifest
}
