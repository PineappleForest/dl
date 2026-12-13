#!/usr/bin/env bash
# Sensor outages: scores every backbone on complete readings, on the last reading held, and with the
# GRU repair in front of it (the TransPose repository's evaluator, as in 04_evaluate.sh).
# Needs the trained backbones (02) and the trained GRU (03).
#   bash runpod/04b_evaluate_outages.sh --modes offline online   # also the slow frame-by-frame mode
#   bash runpod/04b_evaluate_outages.sh --checkpoint last        # last epoch instead of the best validation epoch
#   bash runpod/04b_evaluate_outages.sh --seed 7                 # other places for the outages
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

"$PYTHON" -m rmi.evaluate_outage "$@" 2>&1 | tee "$WORK_DIR/logs/evaluate_outage.log"
