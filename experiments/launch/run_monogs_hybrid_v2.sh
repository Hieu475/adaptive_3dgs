#!/usr/bin/env bash
# MonoGS tracker + our mapper with the v2 steps regime (Adam (0.5, 0.999), lr x3), same protocol as the paper's
# hybrid table: first 150 frames of six TUM sequences, 640x480, held-out every 5th frame, MonoGS' own evaluation.
# k3_jr3b: seeds 42-44; k3 (no replay): seed 42. `orig` (original mapper) does not use the steps regime.
set -e
REPO=$(cd "$(dirname "$0")/../.." && pwd)
PY="${MONOGS_PY:-$HOME/miniconda3/envs/monogs/bin/python}"; MONOGS="${MONOGS:-$HOME/Documents/external/MonoGS}"
OUT=$REPO/results/baselines/monogs_hybrid_v2
cd "$MONOGS"; export PYTHONPATH=$MONOGS:$REPO
export A3DGS_STEPS_REGIME=v2
for c in fr1_desk fr2_xyz fr1_xyz fr1_rpy fr2_desk fr3_sitting_static; do
  for s in 42 43 44; do
    $PY $REPO/experiments/run/run_monogs_hybrid.py --monogs "$MONOGS" --config configs/rgbd/tum/${c}_local.yaml --conds k3_jr3b --n_frames 150 --seed $s --out_dir $OUT
  done
  $PY $REPO/experiments/run/run_monogs_hybrid.py --monogs "$MONOGS" --config configs/rgbd/tum/${c}_local.yaml --conds k3 --n_frames 150 --seed 42 --out_dir $OUT
done
