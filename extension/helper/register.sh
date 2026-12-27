#!/bin/sh
# Registers the LlamaToaster local VRAM helper with Chrome, Chromium, Brave, Edge and Firefox so the
# extension can read VRAM -- installed before or after the extension, either order works.
# Current user only. Called by helper/install.sh and the LlamaToaster worker setup/update
# scripts; safe to re-run. --uninstall removes the registration.
set -e
NAME=com.llamatoaster.vram
# Every LlamaToaster extension ID allowed to call the host (see register.ps1).
ORIGINS='"chrome-extension://odghfahbjacleniojhemnojbiabfebon/","chrome-extension://lmgiomdgkifkclhigbnagcafibbegjmg/"'
# The Firefox add-on's ID (build.mjs, browser_specific_settings).
FIREFOX_IDS='"extension@llamatoaster.com"'
DIR=$(cd "$(dirname "$0")" && pwd)
UNINSTALL=0
[ "${1:-}" = --uninstall ] && UNINSTALL=1

if [ "$(uname)" = Darwin ]; then
  BASE="$HOME/Library/Application Support"
  set -- "Google/Chrome" "Chromium" "BraveSoftware/Brave-Browser" "Microsoft Edge"
  FIREFOX="$BASE/Mozilla/NativeMessagingHosts"
else
  BASE="$HOME/.config"
  set -- "google-chrome" "chromium" "BraveSoftware/Brave-Browser" "microsoft-edge"
  FIREFOX="$HOME/.mozilla/native-messaging-hosts"
fi

if [ "$UNINSTALL" = 0 ]; then
  # Chrome starts the host with a minimal PATH (no nvm/fnm shims), so pin the
  # node this install runs with.
  NODE=$(command -v node)
  [ -n "$NODE" ] || { echo "register.sh: node not found" >&2; exit 1; }
  printf '#!/bin/sh\nexec "%s" "%s/vram-host.mjs" "$@"\n' "$NODE" "$DIR" > "$DIR/vram-host.sh"
  chmod +x "$DIR/vram-host.sh"
fi

# place <folder> <"allowed_..." key and its IDs>: writes this host's manifest there, or removes it.
place() {
  T=$1
  if [ "$UNINSTALL" = 1 ]; then
    if [ -f "$T/$NAME.json" ] && grep -Fq "\"$DIR/vram-host.sh\"" "$T/$NAME.json"; then
      rm -f "$T/$NAME.json"
    fi
    return 0
  fi
  mkdir -p "$T"
  printf '{"name":"%s","description":"LlamaToaster VRAM host","path":"%s","type":"stdio",%s}\n' \
    "$NAME" "$DIR/vram-host.sh" "$2" > "$T/$NAME.json"
}

for b in "$@"; do
  place "$BASE/$b/NativeMessagingHosts" "\"allowed_origins\":[$ORIGINS]"
done
# Firefox: its own folder, and its own key for who may call.
place "$FIREFOX" "\"allowed_extensions\":[$FIREFOX_IDS]"
