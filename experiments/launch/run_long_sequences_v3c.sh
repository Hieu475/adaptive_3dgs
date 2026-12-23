#!/usr/bin/env bash
# v3c = v3b + adaptive map growth (--adapt_growth): the controller stops spawning when K and V are at their floors and the frame is still over target.
# statistics (rendering.frustum_cull) + adaptive number of replayed views (--adapt_views). Dev scenes + fr3_long_office.
set -e
cd "$(dirname "$0")/../.."
PY="${PYTHON:-python}"; OUT=results/controllers/long_seq_v2
export A3DGS_STEPS_REGIME=v2
C="--conds auto --t_rel 1.0 --gpu_profile auto --adapt_views --adapt_growth --seeds 42 --n_frames 100000 --stream --trace --cfg densification.prune_mode=in_view gaussian.max_gaussians=2000000 rendering.frustum_cull=1 --set visible_subset=1 replay.first_step_joint=1 --tag _iv"
for spec in "tum_fr1_desk 480 640" "tum_fr3_long_office 480 640" "replicanice_room1 340 600" "replicanice_office2 340 600"; do
  set -- $spec
  mkdir -p $OUT/v3c/$1; cp $OUT/$1/orig_iv_seed42.json $OUT/v3c/$1/
  $PY experiments/run/run_retention.py --scenes $1 --H $2 --W $3 $C --out_dir $OUT/v3c
done
