#!/usr/bin/env bash
# One-shot validation of the v3c mapper on full-length sequences that were not used to design it (no tuning here).
# For each sequence: original system with the same pruning fix and cap (orig_iv; its frame time is the target),
# then `auto` at t_rel=1 with all v3c options. Results: results/controllers/long_val_v3c/<scene>/.
set -e
cd "$(dirname "$0")/../.."
PY="${PYTHON:-python}"; OUT=results/controllers/long_val_v3c
export A3DGS_STEPS_REGIME=v2
CF="densification.prune_mode=in_view gaussian.max_gaussians=2000000"
O="--conds orig --seeds 42 --n_frames 100000 --stream --trace --tag _iv"
A="--conds auto --t_rel 1.0 --gpu_profile auto --adapt_views --adapt_growth --seeds 42 --n_frames 100000 --stream --trace --set visible_subset=1 replay.first_step_joint=1 --tag _iv"
for spec in "replicanice_room0 340 600" "replicanice_room2 340 600" "replicanice_office0 340 600" "replicanice_office1 340 600" \
            "replicanice_office3 340 600" "replicanice_office4 340 600" "tum_fr1_xyz 480 640" "tum_fr1_room 480 640" "tum_fr2_xyz 480 640"; do
  set -- $spec
  $PY experiments/run/run_retention.py --scenes $1 --H $2 --W $3 $O --cfg $CF --out_dir $OUT
  $PY experiments/run/run_retention.py --scenes $1 --H $2 --W $3 $A --cfg $CF rendering.frustum_cull=1 --out_dir $OUT
done
