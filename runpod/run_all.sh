#!/usr/bin/env bash
# The whole pipeline: setup, preprocessing, the three backbones, the GRU, evaluation (complete
# readings, then sensor outages), visualization.
# Every step skips or resumes what is already done, so this can simply be started again after an
# interruption. Run it inside tmux (or with nohup) so it survives a closed browser tab:
#   tmux new -s rmi 'bash runpod/run_all.sh'
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

bash "$DIR/00_setup.sh"
bash "$DIR/01_preprocess.sh"
bash "$DIR/02_train_backbones.sh"
bash "$DIR/03_train_gru.sh"
bash "$DIR/04_evaluate.sh"
bash "$DIR/04b_evaluate_outages.sh"
bash "$DIR/05_visualize.sh"

source "$DIR/env.sh"
echo
echo "Finished. Results:"
echo "  $WORK_DIR/eval/results.md         comparison table (also results.json / results.csv)"
echo "  $WORK_DIR/eval/outage.md          the backbones during sensor outages, with and without the GRU repair"
echo "  $WORK_DIR/vis/                    charts and videos"
echo "  $WORK_DIR/runs/gru/gru_eval.json  GRU repair vs. holding the last reading"
