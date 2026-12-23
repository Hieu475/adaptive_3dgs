# src/ map

Imported as `from src.<group>.<module> import ...` (the repository root is on `sys.path`, as in every script and test).

- `core/`: online RGB-D 3DGS mapper under a modeled per-frame optimization budget (`pipeline`, `gaussian_repr`, `rasterizer`, `densification`, `scheduler`, `selective_optimizer`, `state_store`, `attribution`, ...).
- `tracking/`: `tracker` (frame-to-frame odometer), `map_tracker` (map-based tracker for the closed-loop check).
- `control/`: `time_budget` (time target, steps regime), `gpu_profile` (calibrated cost model), `growth_value` + `growth_controller` (VGG), `noise_adaptive`.
- `evaluation/`: metrics, held-out views and ATE (`holdout_eval`), protocols, benchmark harnesses, provenance (`reproducibility`).
- `mechanism/`: depth/RGB metric bundles and residual selection used by the pipeline. `baselines/`: re-implemented external policy (RTG-SLAM style).
- `utility/`: what remains of the learned per-Gaussian utility line: only modules that `core/pipeline.py`, the closed-loop runners or their tests import. Not used by the paper.
