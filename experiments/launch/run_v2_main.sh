#!/usr/bin/env bash
# Re-run the main 640x480 results with the v2 steps regime (Adam (0.5, 0.999), lr x3; src/control/time_budget.py).
# Writes results/controllers/retention_640_v2/{dev,test,fresh}; `orig` does not use the steps regime and is copied
# from results/controllers/retention_640. Same scenes / frames / offsets / seeds as experiments/run/retention_eval.sh.
set -e
cd "$(dirname "$0")/../.."
PY="${PYTHON:-python}"; SRC=results/controllers/retention_640; OUT=results/controllers/retention_640_v2
export A3DGS_STEPS_REGIME=v2
$PY experiments/run/calibrate_gpu.py --H 480 --W 640
$PY experiments/run/calibrate_gpu.py --H 240 --W 320
# dev sweep for the (K, V) preference table
$PY experiments/run/run_retention.py --scenes tum_fr1_desk tum_fr3_structure_texture_near replica_room1 replica_office2 \
  --conds k2 k3 k2_jr1b k2_jr2b k2_jr3b k3_jr1b k3_jrb k3_jr3b --seeds 42 --n_frames 150 --H 480 --W 640 --out_dir $OUT/dev
# frozen test + fresh
C="--conds k3 k2_jr2b k3_jr3b --seeds 42 43 --H 480 --W 640"
$PY experiments/run/run_retention.py --scenes tum_fr2_xyz tum_fr1_xyz replica_office0 replica_office1 --n_frames 150 $C --out_dir $OUT/test
$PY experiments/run/run_retention.py --scenes replica_office3 replica_office4 replica_room0 replica_room2 tum_fr1_room tum_fr1_rpy tum_fr3_sitting_static --n_frames 99 $C --out_dir $OUT/test
for spec in tum_fr2_xyz:300 tum_fr1_xyz:200 tum_fr1_desk:200 tum_fr3_sitting_static:300 tum_fr1_room:200; do
  sc=${spec%%:*}; off=${spec##*:}
  $PY experiments/run/run_retention.py --scenes $sc --offset $off --n_frames 150 $C --out_dir $OUT/fresh/$sc
done
for f in $(cd $SRC && find test fresh dev -name 'orig_seed*.json'); do mkdir -p $OUT/$(dirname $f); cp $SRC/$f $OUT/$f; done
