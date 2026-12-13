#!/usr/bin/env bash
# Runs every step of the pipeline on a tiny subset (a few motions, two short epochs), so that
# mistakes show up within minutes instead of hours into the long run. It uses its own work folder
# and never touches the real results. The numbers it prints mean nothing.
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export WORK_DIR="${SMOKE_WORK_DIR:-${WORKSPACE:-/workspace}/rmi_smoke}"
export CONFIG="$DIR/../configs/smoke.json"

bash "$DIR/00_setup.sh"
bash "$DIR/01_preprocess.sh"
bash "$DIR/02_train_backbones.sh"
bash "$DIR/03_train_gru.sh"
bash "$DIR/04_evaluate.sh" --max-seqs 2 --max-frames 400
bash "$DIR/04b_evaluate_outages.sh" --max-seqs 2 --max-frames 400
bash "$DIR/05_visualize.sh" --num-seqs 1 --frames 120

echo
echo "Smoke test passed: every step ran. Its files are in $WORK_DIR (delete the folder when you like)."
echo "Start the real run with:  bash runpod/run_all.sh"
