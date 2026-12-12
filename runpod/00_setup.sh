#!/usr/bin/env bash
# One-time setup on the RunPod machine:
#   Python packages, clone of the TransPose repository, AMASS check, SMPL body model, self-test.
# Safe to run again; it only does what is still missing.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

echo "== paths =="
echo "project        $PROJECT_DIR"
echo "AMASS_DIR      $AMASS_DIR"
echo "SMPL_FILE      $SMPL_FILE"
echo "TRANSPOSE_DIR  $TRANSPOSE_DIR"
echo "WORK_DIR       $WORK_DIR"
echo "CONFIG         $CONFIG"

echo
echo "== Python =="
"$PYTHON" - <<'EOF'
import sys
try:
    import torch
except ImportError:
    sys.exit('PyTorch is not installed. Start the pod from a RunPod PyTorch template (or: pip install torch).')
print('python %s | torch %s | GPU %s' % (sys.version.split()[0], torch.__version__,
                                       torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'))
if not torch.cuda.is_available():
    print('WARNING: no GPU is visible - training would be very slow')
EOF

echo
echo "== Python packages =="
# Keep the pod's NumPy exactly as it is: a package that pulls in a newer NumPy can break the
# PyTorch build that came with the pod. pip then picks package versions that fit this NumPy.
constraints="$WORK_DIR/logs/pip_constraints.txt"
"$PYTHON" - > "$constraints" <<'EOF'
try:
    import numpy
    print('numpy==%s' % numpy.__version__)
except Exception:
    pass
EOF
missing=()
for pair in numpy:numpy scipy:scipy tqdm:tqdm matplotlib:matplotlib cv2:opencv-python-headless imageio_ffmpeg:imageio-ffmpeg; do
  module="${pair%%:*}"
  package="${pair##*:}"
  if ! "$PYTHON" -c "import $module" >/dev/null 2>&1; then
    missing+=("$package")
  fi
done
if [ "${#missing[@]}" -gt 0 ]; then
  echo "installing: ${missing[*]}"
  if ! "$PYTHON" -m pip install --quiet --constraint "$constraints" "${missing[@]}"; then
    echo
    echo "pip could not install the packages above (see its message)."
    echo "If it mentions 'externally-managed-environment', install them yourself with"
    echo "  $PYTHON -m pip install --break-system-packages --constraint $constraints ${missing[*]}"
    echo "and run this script again."
    exit 1
  fi
else
  echo "all present"
fi

echo
echo "== TransPose repository =="
if [ -f "$TRANSPOSE_DIR/net.py" ]; then
  echo "already cloned: $TRANSPOSE_DIR"
else
  if ! command -v git >/dev/null 2>&1; then
    echo "git is not installed. Run:  apt-get update && apt-get install -y git   and start this script again."
    exit 1
  fi
  git clone --depth 1 https://github.com/Xinyu-Yi/TransPose.git "$TRANSPOSE_DIR"
fi
git -C "$TRANSPOSE_DIR" log -1 --format='commit %h (%cd)' --date=short || true

echo
echo "== AMASS =="
# number of AMASS motion files below a folder (find's own complaints, e.g. about a broken link, are ignored)
count_motions() {
  (find -L "$1" \( -name '*_poses.npz' -o -name '*_stageii.npz' \) 2>/dev/null || true) | wc -l
}
if [ ! -d "$AMASS_DIR" ]; then
  echo "AMASS folder not found: $AMASS_DIR"
  hint="$(find -L "$WORKSPACE" -maxdepth 6 -name '*_poses.npz' -print -quit 2>/dev/null || true)"
  if [ -n "$hint" ]; then
    echo "A motion file exists here: $hint"
    echo "AMASS_DIR must be the folder that contains the dataset folders (TotalCapture, BMLrub, ...)."
  fi
  echo "Set it with:  export AMASS_DIR=/path/to/AMASS   (or edit runpod/env.sh), then run this script again."
  exit 1
fi
count="$(count_motions "$AMASS_DIR")"
if [ "$count" -eq 0 ]; then
  archives="$( (find -L "$AMASS_DIR" -maxdepth 2 \( -name '*.tar.bz2' -o -name '*.tar.gz' -o -name '*.tar' \) 2>/dev/null || true) | sort)"
  if [ -z "$archives" ]; then
    echo "No motion files (*_poses.npz) and no archives below $AMASS_DIR."
    echo "AMASS_DIR must hold the extracted SMPL+H datasets from https://amass.is.tue.mpg.de"
    exit 1
  fi
  echo "No extracted motions yet - extracting the archives into $AMASS_DIR"
  while IFS= read -r archive; do
    echo "  $archive"
    tar -xf "$archive" -C "$AMASS_DIR"
  done <<< "$archives"
  count="$(count_motions "$AMASS_DIR")"
fi
echo "$count motion files in $AMASS_DIR"
for folder in "$AMASS_DIR"/*/; do
  [ -d "$folder" ] || continue
  printf '  %-30s %6d files\n' "$(basename "$folder")" "$(count_motions "$folder")"
done
if [ -z "$(find -L "$AMASS_DIR" -maxdepth 3 -type d -iname 'TotalCapture' -print -quit 2>/dev/null || true)" ]; then
  echo "NOTE: there is no TotalCapture folder. It is the default test set (data.test_datasets in the settings file)."
  echo "      Without it, preprocessing holds out randomly chosen subjects as the test set instead."
fi

echo
echo "== SMPL body model =="
CLEAN="$WORK_DIR/models/SMPL_male_clean.pkl"
if [ -f "$CLEAN" ]; then
  echo "ready: $CLEAN"
else
  if [ ! -f "$SMPL_FILE" ]; then
    found=""
    for name in basicmodel_m_lbs_10_207_0_v1.0.0.pkl basicModel_m_lbs_10_207_0_v1.0.0.pkl SMPL_MALE.pkl SMPL_male.pkl \
                basicmodel_m_lbs_10_207_0_v1.1.0.pkl; do
      found="$(find -L "$WORKSPACE" -maxdepth 6 -name "$name" -not -path "$WORK_DIR/*" -print -quit 2>/dev/null || true)"
      if [ -n "$found" ]; then break; fi
    done
    if [ -n "$found" ]; then
      echo "found the SMPL model at $found"
      export SMPL_FILE="$found"
    else
      cat <<EOF
The SMPL body model is missing. TransPose needs it for training targets, evaluation and visualization,
and its licence does not allow these scripts to download it for you.

  1. Register (free) at https://smpl.is.tue.mpg.de and open "Downloads".
  2. Under "SMPL for Python" download version 1.0.0 (10 shape PCs): SMPL_python_v.1.0.0.zip
  3. Unzip it and copy   smpl/models/basicmodel_m_lbs_10_207_0_v1.0.0.pkl   to
         $SMPL_FILE
     (any other place on the volume works too: export SMPL_FILE=/path/to/that.pkl)
  4. Run this script again.

The SMPL+H model that comes with AMASS is a different model and cannot be used here.
EOF
      exit 1
    fi
  fi
  if ! "$PYTHON" -m rmi.smpl_tools --src "$SMPL_FILE" --dst "$CLEAN"; then
    echo "Reading the model without chumpy failed - installing chumpy and trying once more"
    "$PYTHON" -m pip install --quiet --constraint "$constraints" chumpy || true
    "$PYTHON" -m rmi.smpl_tools --src "$SMPL_FILE" --dst "$CLEAN"
  fi
fi

echo
echo "== self-test =="
"$PYTHON" -m rmi.selftest

echo
echo "Setup is complete. Next:"
echo "  bash runpod/smoke_test.sh        # recommended first: runs every step on a tiny subset"
echo "  bash runpod/run_all.sh           # preprocessing, training, evaluation, visualization"
