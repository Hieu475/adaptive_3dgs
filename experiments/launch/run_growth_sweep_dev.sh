#!/usr/bin/env bash
# Map-growth sweep on two dev sequences (600 frames): initial Gaussian size (gaussian.scale_pixel_multiplier,
# default 1.5 px) x spawn cap (densification.max_new_per_frame, default 4000), with the v3 mapper settings.
set -e
cd "$(dirname "$0")/../.."
OUT=results/controllers/long_growth_dev
B="--conds k2_jr2b --seeds 42 --stream --trace --set visible_subset=1 replay.first_step_joint=1"
for sm in 1.5 3.0; do for mn in 4000 1500; do
  CF="densification.prune_mode=in_view gaussian.max_gaussians=2000000 rendering.frustum_cull=1 gaussian.scale_pixel_multiplier=$sm densification.max_new_per_frame=$mn"
  python experiments/run/run_retention.py --scenes replicanice_room1 --n_frames 600 --H 340 --W 600 $B --cfg $CF --tag _s${sm}_m${mn} --out_dir $OUT
  python experiments/run/run_retention.py --scenes tum_fr1_desk --n_frames 600 --H 480 --W 640 $B --cfg $CF --tag _s${sm}_m${mn} --out_dir $OUT
done; done
