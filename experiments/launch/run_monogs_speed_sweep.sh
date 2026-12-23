#!/usr/bin/env bash
# "Same quality, faster" against MonoGS (docs/a, A.0b): lighten MonoGS's backend (mapping iterations per keyframe, the
# dominant cost) and read two maps from the SAME run: MonoGS's own online map (before_opt PSNR, its eval frames) and our
# v3c plug-in map. Compare quality vs total time with the default (150 iterations) run in results/baselines/monogs_plugin.
#   experiments/launch/run_monogs_speed_sweep.sh room0_f1000 150 30 10     (room0_f1000: first 1000 frames, see below)
# Each iteration count writes results/baselines/monogs_plugin_<scene>_it<N>/ (150 = MonoGS default).
# Full 2000-frame room0 does not fit a 6 GB card with the plug-in (CUDA OOM at frame ~1450 for 10 and 30 iterations). The 26000-iteration offline colour refinement is
# cut to 10 (MONOGS_REFINE_ITERS): it is not part of the online latency and is not compared.
set -u
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
scene="$1"; shift
for it in "$@"; do
  OUT_DIR="$REPO/results/baselines/monogs_plugin_${scene}_it${it}" MONOGS_MAP_ITERS="$it" MONOGS_REFINE_ITERS=10 \
    CONFIG="$REPO/external_patches/monogs/configs/${scene}_half_local.yaml" bash "$REPO/experiments/launch/run_monogs_plugin.sh" "$scene"
done
