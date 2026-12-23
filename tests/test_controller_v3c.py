"""CPU-only tests for the GPU-independent controller pieces (docs/a): relative targets, adaptive replay views,
adaptive map growth, the per-GPU cost model / (K, V) choice, and the steps-regime versions.

Run with CUDA hidden so nothing touches a GPU that may be busy:  CUDA_VISIBLE_DEVICES="" python -m pytest tests/test_controller_v3c.py
"""
import json
import os
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.control import gpu_profile as gp  # noqa: E402
from src.control import time_budget as tb  # noqa: E402


class _Model:
    def __init__(self, n):
        self.num_gaussians = n


class _Pipe:
    def __init__(self, joint=3, n=1000, cap=2_000_000):
        self.config = {"training": {"replay": {"joint": joint}}, "gaussian": {"max_gaussians": cap}}
        self.scheduler = type("S", (), {"gpu_budget_ms": 15.0})()
        self.gaussian_model = _Model(n)


def _frame(pipe, p, st, ms):
    """One controller frame whose measured time is `ms`."""
    tb.before(pipe, p, st)
    st.t0 = time.perf_counter() - ms / 1000.0
    tb.after(pipe, p, st)


def test_relative_target():
    assert tb.resolve_target(tb.TTParams(T_rel=0.9, ref_ms=72.0)) == pytest.approx(64.8)
    assert tb.resolve_target(tb.TTParams(T_ms=50.0)) == 50.0
    with pytest.raises(ValueError):
        tb.resolve_target(tb.TTParams(T_rel=1.0))


def test_relative_target_is_installed_before_the_frame():
    p, st, pipe = tb.TTParams(mode="steps", T_rel=0.5, ref_ms=100.0), tb.TTState(), _Pipe()
    tb.before(pipe, p, st)
    assert p.T_ms == pytest.approx(50.0)


def test_adapt_views_lowers_then_restores_V():
    p = tb.TTParams(mode="steps", T_ms=50.0, adapt_views=True, n_min=1, n_max=4, n_init=1, warmup_frames=1)
    st, pipe = tb.TTState(), _Pipe(joint=3)
    for _ in range(6):
        _frame(pipe, p, st, 120.0)        # far over target with K already at its floor
    assert st.v == p.v_min == 1
    assert pipe.config["training"]["replay"]["joint"] == 1
    for _ in range(12):
        _frame(pipe, p, st, 10.0)         # plenty of slack
    assert st.v == 3                      # back to the initial number of views, never above it
    assert st.n_steps > 1


def test_adapt_views_can_drop_replay_only_when_allowed():
    p = tb.TTParams(mode="steps", T_ms=50.0, adapt_views=True, v_min=0, n_min=1, n_max=4, n_init=1, warmup_frames=1)
    st, pipe = tb.TTState(), _Pipe(joint=2)
    for _ in range(6):
        _frame(pipe, p, st, 200.0)
    assert st.v == 0
    assert pipe.config["training"]["replay_off"] is True


def test_adapt_growth_caps_map_only_at_the_floor_and_lifts_with_slack():
    p = tb.TTParams(mode="steps", T_ms=50.0, adapt_views=True, adapt_growth=True, n_min=1, n_max=4, n_init=1,
                    warmup_frames=1)
    st, pipe = tb.TTState(), _Pipe(joint=1, n=800_000, cap=2_000_000)
    for _ in range(4):
        _frame(pipe, p, st, 150.0)        # K and V (=1=v_min) at floor, over target -> freeze growth
    assert st.cap == 800_000
    tb.before(pipe, p, st)
    assert pipe.config["gaussian"]["max_gaussians"] == 800_000
    st.t0 = time.perf_counter() - 0.010
    tb.after(pipe, p, st)
    for _ in range(3):
        _frame(pipe, p, st, 10.0)
    assert st.cap is None
    tb.before(pipe, p, st)
    assert pipe.config["gaussian"]["max_gaussians"] == 2_000_000


def test_no_growth_cap_while_views_can_still_be_lowered():
    p = tb.TTParams(mode="steps", T_ms=50.0, adapt_views=True, adapt_growth=True, n_min=1, n_max=4, n_init=1,
                    warmup_frames=1)
    st, pipe = tb.TTState(), _Pipe(joint=3, n=500_000)
    _frame(pipe, p, st, 150.0)            # first over-target frame: V goes 3 -> 2, not yet at its floor
    assert st.v == 2 and st.cap is None


ENTRY = {"H": 480, "W": 640, "ref_ms": 72.0, "vram_free_mb": 5000.0, "bytes_per_gaussian": 730.0,
         "cost_model": {"a": 28.0, "b": 8.0, "c": 8.3}}


def test_predict_and_choose_kv(tmp_path):
    assert gp.predict_ms(ENTRY, 2, 2) == pytest.approx(28 + 16 + 8.3 * 2)
    pareto = [(3, 3), (3, 2), (2, 3), (2, 2), (3, 1), (2, 1), (3, 0), (2, 0)]
    assert gp.choose_kv(ENTRY, 72.0, pareto) == (2, 3)    # 28+16+24.9 = 68.9 fits, (3,2) = 85.2 does not
    assert gp.choose_kv(ENTRY, 10.0, pareto) == (2, 0)    # nothing fits: the cheapest option


def test_load_profile_and_memory_suggestions(tmp_path):
    f = tmp_path / "gpu.json"
    f.write_text(json.dumps({"gpu": "test", "vram_total_mb": 6000, "resolutions": {"640x480": ENTRY}}))
    e = gp.load_profile(f, 480, 640)
    assert e["gpu"] == "test" and e["ref_ms"] == 72.0
    with pytest.raises(KeyError):
        gp.load_profile(f, 340, 600)
    assert gp.replay_settings(e) == {"size": 32}                       # full-res reservoir fits in 10% of 5 GB
    assert gp.max_gaussians(e) == int(0.6 * 5000 * 2 ** 20 / 730.0)


def test_pareto_file_is_ranked_by_quality():
    rows = json.loads(gp.DEFAULT_PARETO.read_text())["options"]
    order = gp.load_pareto()
    best = max(rows, key=lambda r: r["heldout_final_psnr"])
    assert order[0] == (best["K"], best["V"])


@pytest.mark.parametrize("version,betas", [("v1", [0.5, 0.8]), ("v2", [0.5, 0.999])])
def test_steps_regime_versions(version, betas):
    cfg = tb.apply_steps_regime({}, version=version)
    assert cfg["training"]["adam_betas"] == betas
    assert cfg["training"]["steps_regime"] == version
    assert cfg["training"]["learning_rate"]["position"] == pytest.approx(4.0e-4 * (6 if version == "v1" else 3))


def test_default_regime_is_v2_unless_overridden():
    if os.environ.get("A3DGS_STEPS_REGIME") in (None, "v2"):
        assert tb.STEPS_REGIME_VERSION == "v2"
