#!/usr/bin/env bash
# Hybrid runs with --dump for the replay viewer (viewer/replay): original mapper vs 3-view batched joint replay on three TUM sequences.
# Usage: experiments/launch/run_replay_dump.sh [scene ...]   (scene = MonoGS config stem under configs/rgbd/tum/<scene>_local.yaml)
# Existing result JSONs in the out dir are skipped, so re-running resumes. About 10-15 min per sequence and condition on the RTX 4050.
cd ~/Documents/external/MonoGS
export PYTHONPATH=$PWD:$HOME/Documents/adaptive_3dgs
OUT=${OUT:-$HOME/Documents/adaptive_3dgs/results/baselines/monogs_replay}
SCENES=("$@"); [ ${#SCENES[@]} -eq 0 ] && SCENES=(fr1_desk fr3_sitting_static fr1_rpy)
for sc in "${SCENES[@]}"; do
  echo "== $sc"
  ~/miniconda3/envs/monogs/bin/python ~/Documents/adaptive_3dgs/experiments/run/run_monogs_hybrid.py \
    --monogs ~/Documents/external/MonoGS --config configs/rgbd/tum/${sc}_local.yaml \
    --conds k3_jr3b orig --n_frames 600 --dump --snap_every 50 --out_dir $OUT 2>&1 | grep --line-buffered -E "DONE|Error|Traceback|out of memory"
done
echo ALLFIN
