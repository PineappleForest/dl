#!/usr/bin/env bash
# Scores the three backbones with the evaluator of the TransPose repository (offline and online).
#   bash runpod/04_evaluate.sh --modes offline                 # skip the slow frame-by-frame online mode
#   bash runpod/04_evaluate.sh --checkpoint last               # last epoch instead of the best validation epoch
#   bash runpod/04_evaluate.sh --runs transpose=$WORK_DIR/runs/transpose official=/workspace/weights.pt
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

"$PYTHON" -m rmi.evaluate "$@" 2>&1 | tee "$WORK_DIR/logs/evaluate.log"
