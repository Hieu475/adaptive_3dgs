#!/bin/bash
# Clone MonoGS at the pinned commit, apply the local patches and create its conda env.
#   bash external_patches/install_monogs.sh [EXT_DIR]   (default ../external)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
EXT=${1:-$HERE/../../external}
mkdir -p "$EXT"; cd "$EXT"
[ -d MonoGS ] || git clone --recursive https://github.com/muskie82/MonoGS.git
cd MonoGS
git checkout 6c9254c319d8bff5caeef65259e6bb0941a9b9f6
git submodule update --init --recursive
(cd submodules/diff-gaussian-rasterization && git checkout 43e21bff91cd24986ee3dd52fe0bb06952e50ec7 && git apply "$HERE/monogs/diff-gaussian-rasterization.diff")
(cd submodules/simple-knn && git checkout 44f764299fa305faf6ec5ebd99939e0508331503 && git apply "$HERE/monogs/simple-knn.diff")
git apply "$HERE/monogs/monogs.diff"
cp "$HERE"/monogs/configs/fr*_local.yaml "$HERE"/monogs/configs/base_config_local.yaml configs/rgbd/tum/
cp "$HERE"/monogs/configs/*_half_local.yaml configs/rgbd/replica/
ln -sfn "${REPLICA_HALF:-$HERE/../datasets/Replica_nice_half}" datasets/replica_half
conda env list | grep -q "^monogs " || conda env create -n monogs -f "$HERE/monogs/environment_monogs.yml"
echo "MonoGS ready at $EXT/MonoGS (env: monogs). Dataset paths in configs/rgbd/tum/*_local.yaml are relative to MonoGS/."
