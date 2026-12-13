#!/usr/bin/env bash
# Videos of the body surface: ground truth | TransPose | Transformer side by side. A body is gray
# where it lies on the ground truth and turns red with the distance from it (fully red at 15 cm).
# Needs the trained backbones. Written to $WORK_DIR/vis as mesh_<test set>_<n>.mp4, with one picture
# (.png) per video and mesh_videos.json. Clips that are there already are kept (--again renders
# them once more).
# Not part of run_all.sh. runpod/06_ablations.sh makes the same videos and puts them into
# $WORK_DIR/ablations/mesh_videos.
#   bash runpod/05b_mesh_videos.sh --seqs 0 7 21 --seconds 15               # choose the motions and the clip length
#   bash runpod/05b_mesh_videos.sh --backbones transpose transformer lstm   # the LSTM as a fourth body
#   bash runpod/05b_mesh_videos.sh --max-cm 10                              # fully red at 10 cm already
#   bash runpod/05b_mesh_videos.sh --out /workspace/rmi_work/vis_span \
#        --runs transformer=/workspace/rmi_work/runs/transformer \
#               past_only=/workspace/rmi_work/ablations/runs/span_past      # a variant of the ablations next to the main run
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

"$PYTHON" -m rmi.mesh_video "$@" 2>&1 | tee "$WORK_DIR/logs/mesh_videos.log"
