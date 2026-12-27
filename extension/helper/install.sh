#!/bin/sh
# Standalone installer for the LlamaToaster browser extension's local VRAM helper (macOS and Linux).
# No sudo, no account, no background service, no network calls after install.
# Chrome/Edge/Brave/Chromium/Firefox starts this read-only host on demand via native messaging.
#
# Install or update:
#   curl -fsSL https://llamatoaster.com/helper.sh | sh
# (302 redirect to https://raw.githubusercontent.com/LlamaToaster/LlamaToaster/main/extension/helper/install.sh)
#
# Uninstall:
#   curl -fsSL https://llamatoaster.com/helper.sh | sh -s -- --uninstall

set -eu

BRANCH="main"
UNINSTALL=0
for arg in "$@"; do
  case "$arg" in
    --uninstall) UNINSTALL=1 ;;
    --branch=*) BRANCH="${arg#--branch=}" ;;
  esac
done

if [ "$(uname)" = "Darwin" ]; then
  INSTALL_DIR="$HOME/Library/Application Support/LlamaToaster/helper"
else
  INSTALL_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/llamatoaster-helper"
fi

BASE_URL="https://raw.githubusercontent.com/LlamaToaster/LlamaToaster/$BRANCH/extension/helper"

if [ "$UNINSTALL" = 1 ]; then
  if [ -f "$INSTALL_DIR/register.sh" ]; then
    sh "$INSTALL_DIR/register.sh" --uninstall
  else
    NAME=com.llamatoaster.vram
    if [ "$(uname)" = "Darwin" ]; then
      for b in "Google/Chrome" "Chromium" "BraveSoftware/Brave-Browser" "Microsoft Edge" "Mozilla"; do
        M="$HOME/Library/Application Support/$b/NativeMessagingHosts/$NAME.json"
        if [ -f "$M" ] && grep -Fq "\"$INSTALL_DIR/vram-host.sh\"" "$M"; then rm -f "$M"; fi
      done
    else
      for b in "google-chrome" "chromium" "BraveSoftware/Brave-Browser" "microsoft-edge"; do
        M="$HOME/.config/$b/NativeMessagingHosts/$NAME.json"
        if [ -f "$M" ] && grep -Fq "\"$INSTALL_DIR/vram-host.sh\"" "$M"; then rm -f "$M"; fi
      done
      M="$HOME/.mozilla/native-messaging-hosts/$NAME.json"
      if [ -f "$M" ] && grep -Fq "\"$INSTALL_DIR/vram-host.sh\"" "$M"; then rm -f "$M"; fi
    fi
  fi
  rm -rf "$INSTALL_DIR"
  echo "LlamaToaster local helper removed."
  exit 0
fi

if ! command -v node >/dev/null 2>&1; then
  echo "Error: Node.js is required for the macOS/Linux helper, but 'node' was not found in PATH." >&2
  echo "Install Node.js (https://nodejs.org) and re-run this command." >&2
  exit 1
fi

mkdir -p "$INSTALL_DIR"
curl -fsSL "$BASE_URL/vram-host.mjs" -o "$INSTALL_DIR/vram-host.mjs"
curl -fsSL "$BASE_URL/register.sh" -o "$INSTALL_DIR/register.sh"
chmod +x "$INSTALL_DIR/register.sh"

sh "$INSTALL_DIR/register.sh"

echo ""
echo "LlamaToaster local helper installed in $INSTALL_DIR"
echo "Registered for Chrome, Chromium, Brave, Edge and Firefox (current user only, no background service)."
echo "Reopen the LlamaToaster popup to see live free VRAM."
echo ""
echo "To remove later:"
echo "  sh \"$INSTALL_DIR/register.sh\" --uninstall && rm -rf \"$INSTALL_DIR\""
