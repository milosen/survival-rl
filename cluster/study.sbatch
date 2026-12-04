#!/bin/bash -l
# SLURM array job for a study on Raven CPU nodes: each array task runs its share of the manifest
# (`runs_per_node` runs, one single-threaded run per core). By default a task takes one full node (72
# cores); a study's `cpus_per_task` / `mem` override that (submit.sh passes them to sbatch), e.g. one
# small task per run.
#
# Normally submitted from the laptop via cluster/submit.sh. Direct use on a Raven login node,
# from the repo root (~/workspace/mdpo):
#   sbatch --array=0-6 --time=08:00:00 cluster/study.sbatch stage1 65
# Arguments: <study> <runs per node>. They are positional, not environment variables: on Raven the
# job does not inherit the submitting shell's environment.
#
#SBATCH -J mdpo-study
#SBATCH -D ./
#SBATCH -o cluster/slurm_logs/%x_%A_%a.out
#SBATCH -e cluster/slurm_logs/%x_%A_%a.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --time=12:00:00
#SBATCH --mail-type=none

set -euo pipefail

STUDY="${1:?usage: sbatch cluster/study.sbatch <study> <runs per node>}"
PER_NODE="${2:?usage: sbatch cluster/study.sbatch <study> <runs per node>}"
SIF="${SIF:-$HOME/containers/mdpo.sif}"
OUT_ROOT="${OUT_ROOT:-/ptmp/$USER/mdpo}"   # batch I/O belongs on /ptmp
OUT="${OUT_ROOT}/${STUDY}"
mkdir -p "$OUT" cluster/slurm_logs

module purge
module load apptainer

echo "job=${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID} task=${SLURM_ARRAY_TASK_ID} node=$(hostname) study=${STUDY} per_node=${PER_NODE}"

srun apptainer exec --containall \
    --bind "${PWD}:/workspace:ro" \
    --bind "${OUT}:/out" \
    --pwd /out \
    "${SIF}" \
    python /workspace/cluster/run_node.py \
        --manifest "/workspace/cluster/manifests/${STUDY}.jsonl" \
        --out /out \
        --index "${SLURM_ARRAY_TASK_ID}" \
        --per-node "${PER_NODE}" \
        --workers "${SLURM_CPUS_PER_TASK}"
