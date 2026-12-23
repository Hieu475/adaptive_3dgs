#!/usr/bin/env bash
# Step 1 of docs/a (13/11/2026): full-length sequences on the 6 GB laptop with the v2 regime and the calibrated
# controller (`auto`, t_rel=1), against the original system. Development scenes plus fr3_long_office (not a test
# scene) only, because the outcome decides whether a stratified reservoir is needed. Frames are streamed from disk.
set -e
cd "$(dirname "$0")/../.."
PY="${PYTHON:-python}"; OUT=results/controllers/long_seq_v2
export A3DGS_STEPS_REGIME=v2
$PY experiments/run/calibrate_gpu.py --H 340 --W 600 --scene replicanice_room1
C="--conds orig auto --t_rel 1.0 --gpu_profile auto --seeds 42 --n_frames 100000 --stream --trace"
$PY experiments/run/run_retention.py --scenes tum_fr1_desk tum_fr3_long_office --H 480 --W 640 $C --out_dir $OUT
$PY experiments/run/run_retention.py --scenes replicanice_room1 replicanice_office2 --H 340 --W 600 $C --out_dir $OUT
