# Scripts

Utilities that are not experiments (experiments live in `experiments/`). Run from the repository root with `PYTHONPATH` containing the repo root, e.g. `python scripts/run/run_demo.py`.

| Group | Contents |
|---|---|
| `fetch/` | dataset download/preparation: `download_*`, `upscale_all_replica_scenes.py` |
| `run/` | `run_demo.py`, `run_pipeline.py`, `reproduce_closed_loop.sh` |
| `viz/` | viewers and figure generators: `view_3d.py`, `visualize_gaussians.py`, `optimize_splat_for_web.py`, `generate_*figures*`, `build_supp_video.py`, `open_web_gpu.sh` |
| `audit/` | `verify_closed_loop_manifest.py` |

`docs/layout_renames.json` maps every old flat path to its new location.
