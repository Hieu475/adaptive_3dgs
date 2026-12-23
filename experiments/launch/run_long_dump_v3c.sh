#!/usr/bin/env bash
# Replay-viewer dumps of full-length runs: original mapper (pruning fix) vs v3c on all 13 long sequences.
# Per-frame thumbnails, map snapshots every 200 frames, CVQ checkpoints every 100 frames; extra renders happen
# outside the timers. Then packages every run into viewer/replay/data (build_replay.py).
set -e
cd "$(dirname "$0")/../.."
PY="${PYTHON:-python}"; OUT=results/controllers/long_dump_v3c
export A3DGS_STEPS_REGIME=v2
CF="densification.prune_mode=in_view gaussian.max_gaussians=2000000"
D="--dump --snap_every 200 --cvq_every 100 --seeds 42 --n_frames 100000 --stream --tag _iv"
O="--conds orig $D"
A="--conds auto --t_rel 1.0 --gpu_profile auto --adapt_views --adapt_growth $D --set visible_subset=1 replay.first_step_joint=1"
for spec in "replicanice_room0 340 600" "replicanice_room1 340 600" "replicanice_room2 340 600" "replicanice_office0 340 600" \
            "replicanice_office1 340 600" "replicanice_office2 340 600" "replicanice_office3 340 600" "replicanice_office4 340 600" \
            "tum_fr1_desk 480 640" "tum_fr1_xyz 480 640" "tum_fr1_room 480 640" "tum_fr2_xyz 480 640" "tum_fr3_long_office 480 640"; do
  set -- $spec
  $PY experiments/run/run_retention.py --scenes $1 --H $2 --W $3 $O --cfg $CF --out_dir $OUT
  $PY experiments/run/run_retention.py --scenes $1 --H $2 --W $3 $A --cfg $CF rendering.frustum_cull=1 --out_dir $OUT
  for c in orig_iv auto_iv; do $PY viewer/replay/build_replay.py $OUT/dump/$1_$c; done
done
