#!/usr/bin/env bash
# Submit a study to Raven from the laptop: build the manifest, sync the repo, sbatch the array.
#
# Usage (from anywhere; open the daily SSH session first with `ssh raven true`):
#   cluster/submit.sh cluster/studies/stage1.yaml
#
# Env overrides:
#   HOST=raven       SSH alias (see cluster/README.md)
#   TIME=08:00:00    SLURM time limit (default: the spec's `time`)
#   ARRAY=0-2        submit only these array tasks (e.g. to resubmit timed-out nodes)
#   DRY_RUN=1        print the commands instead of running them
set -euo pipefail
cd "$(dirname "$0")/.."

SPEC="${1:?usage: cluster/submit.sh cluster/studies/<name>.yaml}"
HOST="${HOST:-raven}"
REMOTE_REPO="${REMOTE_REPO:-workspace/mdpo}"   # relative to $HOME on Raven

run() { if [[ -n "${DRY_RUN:-}" ]]; then echo "+ $*"; else "$@"; fi; }

STUDY=$(uv run python -c "import yaml, sys; print(yaml.safe_load(open(sys.argv[1]))['name'])" "$SPEC")
SPEC_TIME=$(uv run python -c "import yaml, sys; print(yaml.safe_load(open(sys.argv[1])).get('time', '12:00:00'))" "$SPEC")
# resources per array task: a full node by default, or `cpus_per_task` / `mem` from the spec
RESOURCES=$(uv run python -c "
import yaml, sys; s = yaml.safe_load(open(sys.argv[1]))
print(' '.join(f'--{k.replace(\"_\", \"-\")}={s[k]}' for k in ('cpus_per_task', 'mem') if k in s))" "$SPEC")
uv run python cluster/make_manifest.py "$SPEC"
read -r N_NODES PER_NODE < "cluster/manifests/${STUDY}.nodes"

echo "[submit] syncing repo -> $HOST:$REMOTE_REPO/ ..."
export HOST REMOTE_REPO
run cluster/sync.sh

REMOTE_CMD="cd $REMOTE_REPO && mkdir -p cluster/slurm_logs && \
sbatch --parsable -J mdpo-$STUDY $RESOURCES \
--array=${ARRAY:-0-$((N_NODES - 1))} --time=${TIME:-$SPEC_TIME} cluster/study.sbatch $STUDY $PER_NODE"

if [[ -n "${DRY_RUN:-}" ]]; then
    echo "+ ssh $HOST \"$REMOTE_CMD\""
    exit 0
fi
JOB_ID=$(ssh "$HOST" "$REMOTE_CMD") || { echo "[submit] failed; (re)open the SSH session: ssh $HOST true"; exit 1; }

cat <<EOF
[submit] job $JOB_ID: study $STUDY, ${N_NODES} array task(s) x ${PER_NODE} runs ${RESOURCES:-(full node each)}
  queue:    ssh $HOST squeue --me
  progress: ssh $HOST 'find /ptmp/\$USER/mdpo/$STUDY -name DONE | wc -l'
  log:      ssh $HOST "tail -f $REMOTE_REPO/cluster/slurm_logs/mdpo-${STUDY}_${JOB_ID}_0.out"
  cancel:   ssh $HOST scancel $JOB_ID
  fetch:    cluster/fetch.sh $STUDY
EOF
