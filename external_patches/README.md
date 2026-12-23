# External systems: pinned commits and local patches

Everything needed to rebuild the external SLAM systems exactly as they were run on the development laptop,
so a rented GPU can be set up with one command (`bash env/setup_env.sh --with-monogs --with-splatam`).

| System | Upstream | Commit | Local changes |
| --- | --- | --- | --- |
| MonoGS | github.com/muskie82/MonoGS | `6c9254c` | `monogs/monogs.diff` (touches `slam.py`, `utils/slam_backend.py`, `utils/dataset.py`, `utils/eval_utils.py`, `gaussian_splatting/scene/gaussian_model.py`; used by `experiments/run/run_monogs_hybrid.py`), submodule diffs, `*_local.yaml` TUM configs |
| diff-gaussian-rasterization (MonoGS submodule) | | `43e21bf` | `monogs/diff-gaussian-rasterization.diff` |
| simple-knn (MonoGS submodule) | | `44f7642` | `monogs/simple-knn.diff` |
| SplaTAM | github.com/spla-tam/SplaTAM | `da6bbcd` | `splatam/splatam.diff` (`datasets/gradslam_datasets/tum.py`), `splatam/new_files/` (`configs/tum/splatam_proto.py`, `scripts/splatam_protocol.py`, `datasets/__init__.py`) |

Conda environments exported with `conda env export --no-builds` (prefix removed):
`monogs/environment_monogs.yml`, `splatam/environment_splatam.yml`. The mapper's own environment is
`env/requirements_core.txt` (minimal, pinned); `env/environment_ai.yml` is the full laptop env for reference.

Regenerate after changing an external repo (diffs use `.diff` because `*.patch` is git-ignored):

    (cd ../external/MonoGS && git diff) > external_patches/monogs/monogs.diff

## MonoGS integration (docs/a, A.0b / P5)

Environment switches of the patched MonoGS (all off by default; MonoGS behaves as upstream):

| Variable | Effect |
| --- | --- |
| `MONOGS_A3DGS=1` | runs our mapper (`experiments/run/monogs_plugin.py`, v3c settings) as a plug-in rendering map in the frontend process; tracked poses per frame, BA-refined keyframe poses pushed via `sync_backend`; writes `$MONOGS_A3DGS_OUT/<scene>.json` (our metric on all held-out frames + MonoGS's own metric on MonoGS's evaluation frames) |
| `MONOGS_A3DGS_REPO` | path of this repository (default `~/Documents/adaptive_3dgs`) |
| `A3DGS_MAX_GAUSSIANS` | cap of the plug-in map (default 1,000,000; it shares the GPU with MonoGS's two processes) |
| `MONOGS_GT_POSES=1` | mapping-only MonoGS: ground-truth poses, no tracking, keyframe poses frozen in the backend |
| `MONOGS_REFINE_ITERS`, `MONOGS_EXTRA_ATE`, `MONOGS_MAX_FRAMES` (TUM only) | see `results/baselines/monogs_check/README.md` |

Do not set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` with MonoGS: it breaks its CUDA tensor sharing between
processes (`pidfd_getfd: Operation not permitted`). After a crash, check `nvidia-smi` for leftover MonoGS processes.

Half-resolution Replica for same-input comparisons: `python experiments/make/make_replica_half.py` ->
`datasets/Replica_nice_half/` (MonoGS configs `configs/rgbd/replica/*_half_local.yaml`, our scenes `replicahalf_*`).
