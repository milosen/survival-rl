#!/usr/bin/env bash
# Build the mdpo Apptainer image. Run ON A RAVEN LOGIN NODE (compute nodes have no internet),
# from the synced repo root (~/workspace/mdpo):
#   bash cluster/build.sh                    # -> ~/containers/mdpo.sif
#   bash cluster/build.sh /path/to/out.sif
#   DEF=cluster/dreamer.def bash cluster/build.sh ~/containers/dreamer.sif   # the r2dreamer image
# The image lives in $HOME (backed up, no auto-cleanup). Build scratch goes to /ptmp, not /tmp.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

OUTPUT="${1:-$HOME/containers/mdpo.sif}"
DEF="${DEF:-cluster/container.def}"
mkdir -p "$(dirname "$OUTPUT")"

if ! type module >/dev/null 2>&1; then
    source /etc/profile.d/modules.sh
fi
module purge
module load apptainer

export APPTAINER_TMPDIR="/ptmp/$USER/apptainer-tmp"
export APPTAINER_CACHEDIR="/ptmp/$USER/apptainer-cache"
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"

echo "Building $OUTPUT from $DEF ..."
apptainer build --force "$OUTPUT" "$DEF"
apptainer test "$OUTPUT"
echo "Build complete: $OUTPUT"
