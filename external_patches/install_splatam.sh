#!/bin/bash
# Clone SplaTAM at the pinned commit, apply the local patch + new files and create its conda env.
#   bash external_patches/install_splatam.sh [EXT_DIR]   (default ../external)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
EXT=${1:-$HERE/../../external}
mkdir -p "$EXT"; cd "$EXT"
[ -d SplaTAM ] || git clone https://github.com/spla-tam/SplaTAM.git
cd SplaTAM
git checkout da6bbcd24c248dc884ac7f49d62e91b841b26ccc
git apply "$HERE/splatam/splatam.diff"
cp -r "$HERE"/splatam/new_files/* .
conda env list | grep -q "^splatam " || conda env create -n splatam -f "$HERE/splatam/environment_splatam.yml"
echo "SplaTAM ready at $EXT/SplaTAM (env: splatam)."
