#!/usr/bin/env bash
# Ablations of the Transformer pose stages. Not part of run_all.sh: run it after run_all.sh has
# finished (it needs the finished Transformer and LSTM runs and the test set).
#
#     tmux new -s ablations 'bash runpod/06_ablations.sh'
#
# Everything it produces goes to $WORK_DIR/ablations: the tables (ablations.md / .json / .csv), the
# charts, the trained variants and a log.
#
#   swap    which pose stage gains from attention: LSTM or Transformer in each of the three stages,
#           put together from the two finished runs                              no training
#   order   frame positions: none / from frame 0 / random start                  2 extra trainings
#   span    attention span: own frame / 20 past + 5 future / past only / all     3 extra trainings
#   depth   2 / 4 / 6 encoder layers at the same parameter count                 2 extra trainings
#
# An extra training is one more Transformer backbone trained from scratch with one setting changed,
# so each takes about as long as the Transformer did in run_all.sh. The table of the stage swap is
# written first, before any training starts. Safe to restart: finished variants are skipped, an
# interrupted one continues, and models that are scored already are not scored again.
#
# The same command makes the body-surface videos of the main run first (05b_mesh_videos.sh: ground
# truth | TransPose | Transformer, red where a body is away from the ground truth) and puts them
# into $WORK_DIR/ablations/mesh_videos. They are made from the weights of run_all.sh, not from an
# ablation; if they fail, the ablations go on.
#
#   bash runpod/06_ablations.sh --videos 5 --video-seconds 15   # more and longer videos (default: 3 of 10 s)
#   bash runpod/06_ablations.sh --videos 0                 # no videos
#   bash runpod/06_ablations.sh --studies swap             # only the study that needs no training
#   bash runpod/06_ablations.sh --studies swap order       # any selection of the four
#   bash runpod/06_ablations.sh --no-train                 # the report of what is trained so far
#   bash runpod/06_ablations.sh --set train.epochs=30      # shorter trainings: a reference with the same
#                                                          # settings is then trained too (8 trainings)
#   bash runpod/06_ablations.sh --modes offline online     # also the slow frame-by-frame mode
#   bash runpod/06_ablations.sh --out /workspace/other     # another folder than $WORK_DIR/ablations
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

OUT="$WORK_DIR/ablations"
previous=""
for arg in "$@"; do
  case "$arg" in
    --out=*) OUT="${arg#--out=}" ;;
  esac
  if [ "$previous" = "--out" ]; then OUT="$arg"; fi
  previous="$arg"
done
mkdir -p "$OUT"

"$PYTHON" -m rmi.ablations "$@" 2>&1 | tee -a "$OUT/ablations.log"
