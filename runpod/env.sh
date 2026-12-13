#!/usr/bin/env bash
# Paths used by every script. Change them here, or export the variables before running a script.
# This file is sourced by the other scripts; it is not run on its own.

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PROJECT_DIR

export WORKSPACE="${WORKSPACE:-/workspace}"                      # the RunPod volume
export AMASS_DIR="${AMASS_DIR:-$WORKSPACE/AMASS}"                # folder that holds the AMASS dataset folders
# official SMPL model (male): on the volume, or else in this project's own smpl/ folder
if [ -z "${SMPL_FILE:-}" ]; then
  SMPL_FILE="$WORKSPACE/smpl/basicmodel_m_lbs_10_207_0_v1.0.0.pkl"
  if [ ! -f "$SMPL_FILE" ] && [ -f "$PROJECT_DIR/smpl/basicmodel_m_lbs_10_207_0_v1.0.0.pkl" ]; then
    SMPL_FILE="$PROJECT_DIR/smpl/basicmodel_m_lbs_10_207_0_v1.0.0.pkl"
  fi
fi
export SMPL_FILE
export TRANSPOSE_DIR="${TRANSPOSE_DIR:-$WORKSPACE/TransPose}"    # where 00_setup.sh clones the TransPose repository
export WORK_DIR="${WORK_DIR:-$WORKSPACE/rmi_work}"               # processed data, checkpoints, results, videos
export CONFIG="${CONFIG:-$PROJECT_DIR/configs/default.json}"     # settings shared by all scripts

if [ -z "${PYTHON:-}" ]; then
  if command -v python >/dev/null 2>&1; then PYTHON=python; else PYTHON=python3; fi
fi
export PYTHON
export PYTHONUNBUFFERED=1

mkdir -p "$WORK_DIR/logs"
cd "$PROJECT_DIR"
