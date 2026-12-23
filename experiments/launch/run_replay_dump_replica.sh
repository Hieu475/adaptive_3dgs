#!/usr/bin/env bash
# Replica with ground-truth poses (no tracker; the local Replica copies have 100-120 frames spaced ~20 raw frames apart,
# too sparse for a tracker): original mapper vs batched 3-view joint replay, 99 frames, every 5th frame held out, 640x480.
# Dumps for the replay viewer into results/baselines/replica_replay/dump/. Finished runs are skipped.
cd "$(dirname "$0")/../.."
OUT=${OUT:-results/baselines/replica_replay}
SCENES=("$@"); [ ${#SCENES[@]} -eq 0 ] && SCENES=(replica_room0 replica_room1 replica_room2 replica_office0 replica_office1 replica_office2 replica_office3 replica_office4)
python experiments/run/run_retention.py --scenes "${SCENES[@]}" --conds orig k3_jr3b --n_frames 99 --H 480 --W 640 \
  --dump --snap_every 10 --out_dir $OUT 2>&1 | grep --line-buffered -E "DONE|Error|Traceback|out of memory"
echo ALLFIN
