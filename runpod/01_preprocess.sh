#!/usr/bin/env bash
# AMASS -> synthetic IMU data (train / validation shards and the held-out test set).
# Extra arguments are passed on, e.g.:  bash runpod/01_preprocess.sh --force
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

"$PYTHON" -m rmi.preprocess "$@" 2>&1 | tee -a "$WORK_DIR/logs/preprocess.log"
