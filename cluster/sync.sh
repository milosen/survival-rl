#!/usr/bin/env bash
# Mirror the repo's code to Raven (~/workspace/mdpo): only files git would track are sent, and files
# that exist only on Raven are deleted, EXCEPT the protected paths below.
#
# Usage: cluster/sync.sh            (DRY_RUN=1 cluster/sync.sh lists what would change)
# Env overrides: HOST=raven, REMOTE_REPO=workspace/mdpo
#
# The `protect` rules are needed because macOS's /usr/bin/rsync (openrsync) does not protect excluded
# paths on the receiver from --delete, unlike GNU rsync: without them a sync would delete a .venv,
# runs/ or job logs that exist only on Raven. Keep this list in sync with .gitignore.
set -euo pipefail
cd "$(dirname "$0")/.."

HOST="${HOST:-raven}"
REMOTE_REPO="${REMOTE_REPO:-workspace/mdpo}"

rsync -az ${DRY_RUN:+-n --itemize-changes} --delete \
    --filter='protect .venv/' --filter='protect runs/' --filter='protect results/' \
    --filter='protect videos/' --filter='protect wandb/' --filter='protect __pycache__/' \
    --filter='protect cluster/slurm_logs/' \
    --filter=':- .gitignore' --exclude '.git' \
    ./ "$HOST:$REMOTE_REPO/"
