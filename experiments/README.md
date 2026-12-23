# Experiments registry — canonical vs legacy

## Layout

Scripts are grouped by role. Run them from the repository root, either as
`python experiments/<group>/<script>.py` or `python -m experiments.<group>.<script>`
(`PYTHONPATH` must contain the repo root). `docs/layout_renames.json` maps every old
flat path (`experiments/run_x.py`, `results/<bundle>`) to its new location.

| Group | Contents |
|---|---|
| `run/` | experiment runners (`run_*.py`), GPU calibration, host plug-ins, job queue, and the drivers that `reproduce.sh` calls |
| `launch/` | shell launchers for one batch of runs each (`run_long_*`, `run_monogs_*`, `run_v2_*`, `run_beta_*`, ...) |
| `analyze/` | post-hoc analysis (`analyze_*`, `process_*`) |
| `make/` | dataset and figure builders |
| `checks/` | validation and measurements |

Metric protocol note (2026-10-16): artifacts created before
`phase13-authoritative-v2-final-map-quality`,
`full-sequence-v2-final-map-quality-synced-latency`, or
`long-horizon-prefix-v1-final-map-quality-synced-latency` reported depth L1
from the pre-update render and PSNR/SSIM before prune/compaction. In new runs,
PSNR, SSIM, and depth L1 are rendered from the final per-frame map after
optimization, spawn/prune, and compaction. `depth_l1_pre` retains the
pre-update residual. Do not compare old and new depth L1 values directly.

Pose protocol correction (2026-10-17): `TUMDataset.__getitem__` returns C2W,
while the mapping pipeline expects W2C. The full-sequence TUM runner now calls
`TUMDataset.w2c_pose()` before processing. TUM long-horizon/full-sequence
artifacts produced by this runner before the `*-v3-w2c-*` / `*-v2-w2c-*`
protocol are not valid pose-controlled mapping evidence and must not be used as
primary results. Replica runtime poses are already converted by the Phase 10
loader. The current TUM runner also rejects selected frames whose nearest
ground-truth pose is more than 50 ms away by default; use `--start_frame` to
select a contiguous valid window and record its source-frame interval.

Main entry points:
- `run/run_retention.py` — final-map evaluation on never-mapped frames (current work)
- `run/calibrate_gpu.py` — per-GPU frame-time model
- `run/run_monogs_hybrid.py`, `run/monogs_plugin.py` — MonoGS integration
- `run/run_frozen_benchmark.py`, `run/run_final_confirmation.py` — original budgeted system
- `checks/audit_experiment_manifests.py` — provenance gate for paper numbers

Baselines (same budget interface):
- internal: `src/evaluation/benchmark_policies.py` (NO_OP, ERROR_ONLY, ERROR_INFLUENCE, FULL)
- external: `src/baselines/rtg_slam_policy.py` (numpy reference, unit-tested)
  + `src/core/scheduler.py::RTG_SLAM_REIMPL` (torch mirror, used in harness)
  Post projected-area-fix clean-source 150f x 8 seeds, `results/frozen/phase14_projected_area_fix_clean_7policy_8seeds/`:
  OURS 27.64±0.04 vs RTG-SLAM 23.16 (+4.48), error_only +3.59,
  error_influence +2.61, temporal +2.70, FULL -0.21 dB; all six paired
  contrasts Holm p=0.0469; 97.6% headroom, 23.8K vs 90.6K map. The bundle
  passes `audit_experiment_manifests` as `paper_ready` and records the frozen
  source commit plus config/source/artifact hashes. The prior
  `results/frozen/phase14_corrected/` bundle is retained as historical reference.
  Old `results/frozen/final_confirmation/` (19.24dB) is pose-bugged — see DEPRECATED.md,
  never compare absolutes across the fix.

Configs: single source is `src/core/pipeline.py::_default_config()`;
`configs/default.yaml` mirrors it. Benchmark overrides: `budget=15ms, sh_degree=0/1`.

## Provenance gate

Before copying numbers into a paper table, run:

```bash
python -m experiments.checks.audit_experiment_manifests
```

The auditor checks commit cleanliness, config/snapshot hash, dataset, pose
convention, seed identity, renderer backend, and declared artifact hashes. It
labels bundles `paper_ready`, `exploratory`, `invalid`, or `legacy`; the known
pre-pose-fix `results/frozen/final_confirmation/` bundle is always `legacy`. To enforce
the gate in a paper-export workflow, pass `--require-paper-ready` and the exact
bundle paths. The auditor is conservative: missing provenance prevents a bundle
from being paper-ready even when its metrics look plausible.

Phase 13 and long-horizon manifests record the effective per-policy configs,
renderer backend, pose convention, and statistical replicate unit. Confidence
intervals use complete run summaries per seed; frames within one trajectory are
not treated as independent samples. A fixed seed does not imply bitwise CUDA
repeatability when gsplat atomic gradient accumulation is active.
