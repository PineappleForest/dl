#!/usr/bin/env bash
# Trains the GRU that fills in missing sensor readings and reports its reconstruction error.
# A run that was interrupted continues from its last finished epoch.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

"$PYTHON" -m rmi.train_gru --resume "$@" 2>&1 | tee -a "$WORK_DIR/logs/train_gru.log"
