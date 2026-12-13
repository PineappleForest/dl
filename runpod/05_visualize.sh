#!/usr/bin/env bash
# Charts (metrics, training curves, GRU repair, sensor outages) and side-by-side motion videos of the
# three backbones.
#   bash runpod/05_visualize.sh --seqs 0 7 21 --frames 900     # choose the motions and the clip length
#   bash runpod/05_visualize.sh --mesh --num-seqs 1 --frames 240   # body surface instead of the skeleton (slow)
#   bash runpod/05_visualize.sh --no-video                     # charts only
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

"$PYTHON" -m rmi.visualize "$@" 2>&1 | tee "$WORK_DIR/logs/visualize.log"
