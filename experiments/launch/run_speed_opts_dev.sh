#!/usr/bin/env bash
# Speed options at equal settings (k2_jr2b fixed, 600 dev frames): baseline (visible subset + frustum culling) vs
# + rendering.native_quats (gsplat builds covariances in CUDA) vs + training.adam_masked (masked Adam, no gather/scatter).
set -e
cd "$(dirname "$0")/../.."
export A3DGS_STEPS_REGIME=v2
OUT=results/controllers/speed_opts_dev
B="--conds k2_jr2b --seeds 42 --stream --trace --n_frames 600"
CF="densification.prune_mode=in_view gaussian.max_gaussians=2000000 rendering.frustum_cull=1"
for v in base nq nq_am; do
  X=""; [ $v != base ] && X="rendering.native_quats=1"; [ $v = nq_am ] && S="training.adam_masked=1" || S=""
  for spec in "replicanice_room1 340 600" "tum_fr1_desk 480 640"; do set -- $spec
    python experiments/run/run_retention.py --scenes $1 --H $2 --W $3 $B --cfg $CF $X --set visible_subset=1 replay.first_step_joint=1 $( [ -n "$S" ] && echo adam_masked=1 ) --tag _$v --out_dir $OUT
  done
done
