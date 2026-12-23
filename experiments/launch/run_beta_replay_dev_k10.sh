#!/bin/bash
# Same beta1/beta2 x replay grid as run_beta_replay_dev.sh, at K=10 (where the optimizer effect was largest).
set -e
cd "$(dirname "$0")/../.."
OUT=results/controllers/beta_replay_dev
SCENES="tum_fr1_desk tum_fr3_structure_texture_near replica_room1 replica_office2"
for B in "0.5,0.8" "0.5,0.999" "0.9,0.8" "0.9,0.999" "0.0,0.8"; do
  T="_b${B/,/_}"
  python experiments/run/run_retention.py --scenes $SCENES --conds k10 --seeds 42 --n_frames 150 --H 240 --W 320 \
    --set adam_betas=$B --tag "$T" --out_dir $OUT
  python experiments/run/run_retention.py --scenes $SCENES --conds k10 --seeds 42 --n_frames 150 --H 240 --W 320 \
    --set adam_betas=$B replay.every=1 replay.size=32 replay.stride=2 replay.joint=2 replay.batched=1 --tag "_jr2b$T" --out_dir $OUT
done
