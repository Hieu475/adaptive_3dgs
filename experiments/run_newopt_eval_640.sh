#!/usr/bin/env bash
# Frozen test + fresh windows at 640x480 for the optimizer setting chosen on dev in tab C (C.1c):
# k2_jr2b with Adam betas (0.5, 0.999) and lr x0.5 of the steps-regime lr. Same scenes, frame counts,
# offsets and seeds as experiments/run/retention_eval.sh; compared against the existing k2_jr2b / orig results.
set -e
PY="${PYTHON:-python}"; OUT="${1:-results/controllers/retention_640}"
C="--conds k2_jr2b --seeds 42 43 --H 480 --W 640 --set adam_betas=0.5,0.999 --lr_mult 0.5 --tag _b0.5_0.999_lr0.5"
$PY experiments/run/run_retention.py --scenes tum_fr2_xyz tum_fr1_xyz replica_office0 replica_office1 --n_frames 150 $C --out_dir $OUT/test
$PY experiments/run/run_retention.py --scenes replica_office3 replica_office4 replica_room0 replica_room2 tum_fr1_room tum_fr1_rpy tum_fr3_sitting_static --n_frames 99 $C --out_dir $OUT/test
for spec in tum_fr2_xyz:300 tum_fr1_xyz:200 tum_fr1_desk:200 tum_fr3_sitting_static:300 tum_fr1_room:200; do
  sc=${spec%%:*}; off=${spec##*:}
  $PY experiments/run/run_retention.py --scenes $sc --offset $off --n_frames 150 $C --out_dir $OUT/fresh/$sc
done
