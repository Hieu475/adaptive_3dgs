#!/usr/bin/env bash
# GPU-independent condition `auto` at t_rel=1 (same frame time as the original system on this GPU) with the v2
# steps regime, on the frozen test scenes and fresh windows (same protocol as run_v2_main.sh).
set -e
cd "$(dirname "$0")/../.."
PY="${PYTHON:-python}"; OUT=results/controllers/retention_640_v2
C="--conds auto --t_rel 1.0 --gpu_profile auto --tag _r1.0 --seeds 42 43 --H 480 --W 640"
$PY experiments/run/run_retention.py --scenes tum_fr2_xyz tum_fr1_xyz replica_office0 replica_office1 --n_frames 150 $C --out_dir $OUT/test
$PY experiments/run/run_retention.py --scenes replica_office3 replica_office4 replica_room0 replica_room2 tum_fr1_room tum_fr1_rpy tum_fr3_sitting_static --n_frames 99 $C --out_dir $OUT/test
for spec in tum_fr2_xyz:300 tum_fr1_xyz:200 tum_fr1_desk:200 tum_fr3_sitting_static:300 tum_fr1_room:200; do
  sc=${spec%%:*}; off=${spec##*:}
  $PY experiments/run/run_retention.py --scenes $sc --offset $off --n_frames 150 $C --out_dir $OUT/fresh/$sc
done
