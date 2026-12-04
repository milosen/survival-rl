#!/usr/bin/env bash
# Fetch a study's results from Raven into results/<study>/ (incremental; safe to rerun while it runs).
#
# Usage: cluster/fetch.sh <study>      e.g. cluster/fetch.sh stage1
# Env overrides: HOST=raven, CHECKPOINTS=1 to also fetch the *.pt checkpoints (skipped by default: GBs)
set -euo pipefail
cd "$(dirname "$0")/.."

STUDY="${1:?usage: cluster/fetch.sh <study>}"
HOST="${HOST:-raven}"
REMOTE_OUT=$(ssh "$HOST" 'echo /ptmp/$USER/mdpo') || { echo "[fetch] cannot reach $HOST: ssh $HOST true"; exit 1; }

if ! ssh "$HOST" "test -d $REMOTE_OUT/$STUDY"; then
    echo "[fetch] $REMOTE_OUT/$STUDY does not exist yet: the job creates it when it starts."
    echo "        queued or failed?  ssh $HOST 'squeue --me; sacct -X --starttime today -o JobID,JobName%20,State,ExitCode'"
    echo "        job log:           ssh $HOST 'tail -30 \"\$(ls -t ~/workspace/mdpo/cluster/slurm_logs/* | head -1)\"'"
    exit 1
fi
mkdir -p "results/$STUDY"
EXCLUDE=(--exclude="*.pt")
[[ -n "${CHECKPOINTS:-}" ]] && EXCLUDE=()
rsync -az ${EXCLUDE[@]+"${EXCLUDE[@]}"} "$HOST:$REMOTE_OUT/$STUDY/" "results/$STUDY/"
echo "[fetch] results/$STUDY: $(find "results/$STUDY" -name DONE | wc -l | tr -d ' ') done, \
$(find "results/$STUDY" -name FAILED | wc -l | tr -d ' ') failed"
echo "[fetch] analyze: uv run python cluster/analyze.py $STUDY"
