#!/usr/bin/env bash
# Sync the repo to PACE-ICE and run a command in the activated conda env.
#
# rsync is not available in this Git-Bash, so we tar the source tree, pipe it
# over ssh, extract into the remote project dir, then run the given command
# there with the env already loaded.
#
# Usage:
#   bash pace.sh "ROGII_DATA_ROOT=~/scratch/rogii/data python -m pytest -q"
#   bash pace.sh "ROGII_DATA_ROOT=~/scratch/rogii/data python scripts/run_baselines.py"
#   bash pace.sh --install "..."   # also run `pip install -e .` before the command
set -euo pipefail

REMOTE="kpatel3009@login-ice.pace.gatech.edu"
REMOTE_DIR='~/scratch/rogii/tvt-project'

INSTALL=0
if [[ "${1:-}" == "--install" ]]; then INSTALL=1; shift; fi
CMD="${1:-python -m pytest -q}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

ENV_SETUP='module load anaconda3/2023.03 >/dev/null 2>&1; source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate ~/scratch/rogii/env'
INSTALL_CMD=''
if [[ "$INSTALL" == "1" ]]; then INSTALL_CMD='pip install -e . >/dev/null && echo "[pace.sh] pip install -e . done";'; fi

# tar the tracked source; stream to remote; extract; set up env; run CMD.
tar czf - pyproject.toml src tests scripts \
  | ssh -o BatchMode=yes "$REMOTE" \
      "mkdir -p $REMOTE_DIR && tar xzf - -C $REMOTE_DIR && cd $REMOTE_DIR && \
       $ENV_SETUP && $INSTALL_CMD echo '[pace.sh] running:' \"$CMD\" && $CMD"
