#!/usr/bin/env bash
# Runs the ablations (06_ablations.sh) on the tiny data of the smoke test: one short body-surface
# video is made, every variant is trained for two short epochs and scored on two short motions, so
# that mistakes show up within minutes instead of hours into the real ablations. It uses the work
# folder of the smoke test and never touches the real results. The numbers it prints mean nothing.
# Needs the smoke test (smoke_test.sh) to have run on this pod.
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export WORK_DIR="${SMOKE_WORK_DIR:-${WORKSPACE:-/workspace}/rmi_smoke}"
export CONFIG="$DIR/../configs/smoke.json"

for run in transformer lstm; do
  if [ ! -f "$WORK_DIR/runs/$run/done.json" ]; then
    echo "The smoke test has not finished on this pod ($WORK_DIR/runs/$run/done.json is missing)."
    echo "Run it first:  bash runpod/smoke_test.sh"
    exit 1
  fi
done

# 1. one short body-surface video of the smoke-test backbones, then all four studies with the
#    settings of the smoke test: seven variants are trained
bash "$DIR/06_ablations.sh" --max-seqs 2 --max-frames 400 --videos 1 --video-seconds 2
if [ ! -f "$WORK_DIR/ablations/mesh_videos/mesh_videos.json" ]; then
  echo "The body-surface video was not made (its messages are further up, before the first training)."
  exit 1
fi
# 2. started with other settings: a reference with those settings is trained as well
bash "$DIR/06_ablations.sh" --studies order --set train.epochs=1 --max-seqs 2 --max-frames 400 --videos 0 \
  --out "$WORK_DIR/ablations_other_settings"

echo
echo "Ablation smoke test passed: every step ran. Its files are in $WORK_DIR/ablations and"
echo "$WORK_DIR/ablations_other_settings (delete them when you like)."
echo "Start the real ablations with:  bash runpod/06_ablations.sh"
