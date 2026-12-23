#!/usr/bin/env bash
# Long sequences with the pruning fix: prune_mode=in_view (only Gaussians that could have been seen but contributed
# nothing count toward the 50-frame zero-contribution prune; the legacy rule deletes every region left for 50 frames)
# and a 2M Gaussian cap (legacy 150k). Applied to the original system too (shared base). Dev scenes + fr3_long_office.
set -e
cd "$(dirname "$0")/../.."
PY="${PYTHON:-python}"; OUT=results/controllers/long_seq_v2
export A3DGS_STEPS_REGIME=v2
C="--conds orig auto --t_rel 1.0 --gpu_profile auto --seeds 42 --n_frames 100000 --stream --trace --cfg densification.prune_mode=in_view gaussian.max_gaussians=2000000 --tag _iv"
$PY experiments/run/run_retention.py --scenes tum_fr1_desk tum_fr3_long_office --H 480 --W 640 $C --out_dir $OUT
$PY experiments/run/run_retention.py --scenes replicanice_room1 replicanice_office2 --H 340 --W 600 $C --out_dir $OUT
