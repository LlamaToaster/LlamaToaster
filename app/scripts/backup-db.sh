#!/usr/bin/env bash
# Recurring backup for the live LlamaToaster DB, using
# sqlite3's WAL-aware .backup. This is the ongoing cron job; app/scripts/pre-multiuser-backup.sh
# is a separate one-shot pre-migration safety gate (FK/dupe checks specific
# to the multi-user schema change) -- run this one on a schedule, not that one.
#
# sqlite3's own `.backup` command is what makes this safe against a live,
# actively-written WAL-mode DB (app/server/src/db/migrate.ts sets
# `journal_mode = WAL`): unlike a plain file copy, it's a proper online
# backup API that takes a consistent snapshot without needing to stop the
# server or interfering with concurrent writers.
#
# Usage (wire into cron, e.g. `0 3 * * * DB_PATH=... BACKUP_DIR=... /path/to/backup-db.sh`):
#   DB_PATH=/home/ubuntu/LlamaToaster/data/llamatoaster.db \
#   BACKUP_DIR=/home/ubuntu/LlamaToaster/backups \
#   app/scripts/backup-db.sh
#
# DB_PATH, first match wins: the environment; the DB_PATH line of
# app/deploy/orchestrator.env, the file the server itself starts with; the
# default below. A file with no `runs` table is refused, so a wrong or empty
# path fails the run instead of backing up nothing.
#
# RETENTION_DAYS (default 14) -- backups older than this are deleted after a
# successful run. A failed run never deletes anything, so old backups keep
# accumulating (and cron's own failure-mail-on-nonzero-exit fires) until
# whatever's wrong is fixed, rather than quietly losing history.

set -euo pipefail

ENV_FILE="$(dirname "$0")/../deploy/orchestrator.env"
DB_PATH_SOURCE="environment"
if [ -z "${DB_PATH:-}" ] && [ -f "$ENV_FILE" ]; then
  # Read only this one line, never source the file: it holds secrets and is not
  # shell syntax. Parsed like ecosystem.server.config.cjs: trimmed line, the
  # value verbatim after the first `=`, the last occurrence wins.
  DB_PATH="$(sed -n 's/^[[:space:]]*DB_PATH=//p' "$ENV_FILE" | tail -n 1 | sed 's/[[:space:]]*$//')"
  DB_PATH_SOURCE="$ENV_FILE"
fi
if [ -z "${DB_PATH:-}" ]; then
  DB_PATH="/home/ubuntu/LlamaToaster/data/llamatoaster.db"
  DB_PATH_SOURCE="default"
fi
BACKUP_DIR="${BACKUP_DIR:-/home/ubuntu/LlamaToaster/backups}"
RETENTION_DAYS="${RETENTION_DAYS:-14}"
DATE_TAG="$(date +%F)"
BACKUP_PATH="${BACKUP_DIR}/llamatoaster-${DATE_TAG}.db"

if ! command -v sqlite3 >/dev/null 2>&1; then
  echo "sqlite3 CLI not found -- install it before running this script" >&2
  exit 1
fi
# Before any sqlite3 call: opening a missing path would create an empty DB.
if [ ! -f "$DB_PATH" ]; then
  echo "no DB file at $DB_PATH (from $DB_PATH_SOURCE) -- set DB_PATH to the real one" >&2
  exit 1
fi
HAS_RUNS="$(sqlite3 -readonly "$DB_PATH" "SELECT count(*) FROM sqlite_master WHERE type = 'table' AND name = 'runs';")"
if [ "$HAS_RUNS" != "1" ]; then
  echo "$DB_PATH (from $DB_PATH_SOURCE) has no runs table -- not a LlamaToaster DB; set DB_PATH to the real one" >&2
  exit 1
fi

mkdir -p "$BACKUP_DIR"

echo "==> Backing up $DB_PATH (from $DB_PATH_SOURCE) -> $BACKUP_PATH"
sqlite3 "$DB_PATH" ".backup '${BACKUP_PATH}'"

echo "==> Integrity check on the backup file (must say 'ok')"
INTEGRITY="$(sqlite3 "$BACKUP_PATH" "PRAGMA integrity_check;")"
if [ "$INTEGRITY" != "ok" ]; then
  echo "BACKUP FILE FAILED INTEGRITY CHECK: $INTEGRITY -- leaving it in place for inspection, not deleting old backups this run." >&2
  exit 1
fi
echo "    ok"

echo "==> Pruning backups older than ${RETENTION_DAYS} days"
find "$BACKUP_DIR" -maxdepth 1 -name 'llamatoaster-*.db' -mtime "+${RETENTION_DAYS}" -print -delete

echo "Done. Backup at: $BACKUP_PATH"
