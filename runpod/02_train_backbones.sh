#!/usr/bin/env bash
# Trains the three backbones one after the other with the same settings file.
# A run that was interrupted continues from its last finished epoch.
#   BACKBONES="transformer lstm" bash runpod/02_train_backbones.sh       # only some of them
#   bash runpod/02_train_backbones.sh --set train.epochs=50               # extra arguments are passed on
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

BACKBONES="${BACKBONES:-transpose transformer lstm}"
for backbone in $BACKBONES; do
  echo
  echo "=================== training: $backbone ==================="
  "$PYTHON" -m rmi.train_backbone --backbone "$backbone" --resume "$@" 2>&1 | tee -a "$WORK_DIR/logs/train_$backbone.log"
done
