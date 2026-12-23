#!/usr/bin/env bash
# TUM with ground-truth poses (no tracker, no MonoGS): original mapper vs batched 3-view joint replay, first 600 frames, every 5th
# frame held out, 640x480. Same protocol as run_replay_dump_replica.sh. Dumps for the replay viewer into $OUT/dump/.
# (tum_fr2_desk is not in the sequence loader's scene map; tum_fr1_room is an incomplete download.)
cd "$(dirname "$0")/../.."
OUT=${OUT:-results/baselines/tum_gt_replay}
SCENES=("$@"); [ ${#SCENES[@]} -eq 0 ] && SCENES=(tum_fr1_desk tum_fr1_rpy tum_fr1_xyz tum_fr2_xyz tum_fr3_sitting_static tum_fr3_structure_texture_near)
python experiments/run/run_retention.py --scenes "${SCENES[@]}" --conds orig k3_jr3b --n_frames 600 --H 480 --W 640 \
  --dump --snap_every 50 --cvq_every 20 --out_dir $OUT 2>&1 | grep --line-buffered -E "DONE|Error|Traceback|out of memory"
echo ALLFIN
