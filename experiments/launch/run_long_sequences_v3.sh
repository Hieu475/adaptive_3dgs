#!/usr/bin/env bash
# Long sequences, candidate "v3" mapper: pruning fix (prune_mode=in_view), 2M cap, visible-subset optimization,
# joint replay also when the controller reaches K=1 (replay.first_step_joint). Original system with the same
# pruning fix and cap as reference (orig_iv, already in results/controllers/long_seq_v2). Dev scenes + fr3_long_office.
set -e
cd "$(dirname "$0")/../.."
PY="${PYTHON:-python}"; OUT=results/controllers/long_seq_v2
export A3DGS_STEPS_REGIME=v2
C="--conds auto --t_rel 1.0 --gpu_profile auto --seeds 42 --n_frames 100000 --stream --trace --cfg densification.prune_mode=in_view gaussian.max_gaussians=2000000 --set visible_subset=1 replay.first_step_joint=1 --tag _iv"
# results go to $OUT/v3/<scene>/auto_iv_seed42.json; orig_iv is copied there first so that `auto` uses the
# original system's measured time (with the same pruning fix) as its reference
for spec in "tum_fr1_desk 480 640" "tum_fr3_long_office 480 640" "replicanice_room1 340 600" "replicanice_office2 340 600"; do
  set -- $spec
  mkdir -p $OUT/v3/$1; cp $OUT/$1/orig_iv_seed42.json $OUT/v3/$1/
  $PY experiments/run/run_retention.py --scenes $1 --H $2 --W $3 $C --out_dir $OUT/v3
done
