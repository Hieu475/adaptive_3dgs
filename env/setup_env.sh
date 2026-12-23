#!/bin/bash
# One-command environment setup for a fresh (rented) GPU machine.
#   bash env/setup_env.sh [--with-monogs] [--with-splatam]
# Creates conda env `a3dgs` from env/requirements_core.txt; optionally clones MonoGS / SplaTAM at the pinned
# commits into ../external/ and applies the local patches from external_patches/ (see external_patches/README.md).
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=$(pwd)
EXT=${EXT:-$REPO/../external}

if ! conda env list | grep -q "^a3dgs "; then
  conda create -y -n a3dgs python=3.12
fi
conda run -n a3dgs pip install -r env/requirements_core.txt
conda run -n a3dgs python -c "import torch, gsplat; assert torch.cuda.is_available(); print('torch', torch.__version__, 'gsplat', gsplat.__version__, torch.cuda.get_device_name(0))"

for arg in "$@"; do
  case $arg in
    --with-monogs)  bash external_patches/install_monogs.sh "$EXT" ;;
    --with-splatam) bash external_patches/install_splatam.sh "$EXT" ;;
  esac
done
echo "OK. Next: conda activate a3dgs && python experiments/run/calibrate_gpu.py --H 480 --W 640"
