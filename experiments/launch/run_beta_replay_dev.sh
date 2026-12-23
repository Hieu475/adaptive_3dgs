#!/bin/bash
# beta2 x replay interaction on the four development scenes (tab C / A-P3):
# does a short second-moment memory increase forgetting when there is no replay?
# Conditions: K=2 without replay (k2) and with 2 batched replayed views (k2_jr2b); betas varied, all else = steps regime.
set -e
cd "$(dirname "$0")/../.."
OUT=results/controllers/beta_replay_dev
SCENES="tum_fr1_desk tum_fr3_structure_texture_near replica_room1 replica_office2"
for B in "0.5,0.8" "0.5,0.95" "0.5,0.99" "0.9,0.999" "0.9,0.8" "0.5,0.999" "0.0,0.8"; do
  TAG="_b${B/,/_}"
  python experiments/run/run_retention.py --scenes $SCENES --conds k2 k2_jr2b --seeds 42 \
    --n_frames 150 --H 240 --W 320 --set adam_betas=$B --tag "$TAG" --out_dir $OUT
done
