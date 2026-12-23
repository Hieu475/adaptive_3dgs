"""Wall-clock-targeted optimization budget.

The modeled optimization budget is a poor proxy for real cost: it does not account for the
rendering time that grows with the map. This controller keeps the measured end-to-end frame time
near a target ``T_ms`` by scaling the modeled budget with a multiplier m in [1, m_max]:

    m <- clip(m * (T_ms / ema_frame_ms) ** gamma, 1, m_max)

so a compact, fast-to-render map automatically receives more optimization, and a large map
less. The spawn allowance stays at the base budget (extra compute cannot buy extra splats).

``mode="steps"`` controls the number of optimization steps per frame instead. Each step costs a fixed
render+backward pass regardless of how many Gaussians it updates, so the step count is the knob that
actually moves wall-clock time, while the modeled budget is held at a large constant.
"""
import os
import time
from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class TTParams:
    T_ms: float = 100.0
    # GPU-independent target: if T_rel is set, the target is T_rel * ref_ms, where ref_ms is the measured
    # frame time of the reference (original) system on the *same* GPU and resolution (see resolve_target).
    T_rel: Optional[float] = None
    ref_ms: Optional[float] = None
    gamma: float = 0.5
    m_max: float = 16.0
    ema: float = 0.5
    warmup_frames: int = 3
    mode: str = "budget"      # "budget": scale the modeled budget; "steps": scale the optimization steps per frame
    n_init: float = 5.0       # steps mode: initial and minimum-to-maximum range of micro-steps
    n_min: float = 2.0
    n_max: float = 24.0
    m_fixed: float = 64.0     # steps mode: modeled budget multiplier, large enough never to bind
    adapt_views: bool = False  # steps mode: also adapt the number of replayed views V (training.replay.joint)
    v_min: int = 1             # once K is at n_min and the frame is still over target, lower V down to v_min;
    v_max: Optional[int] = None  # raise it back (up to v_max, default the initial V) when there is slack
    adapt_growth: bool = False  # steps mode: when K and V are at their floors and the frame is still over target,
                                # stop the map from growing (cap = current size); lift the cap again when there is slack


@dataclass
class TTState:
    m: float = 1.0
    n_steps: float = 5.0
    ema_ms: Optional[float] = None
    base_ms: Optional[float] = None
    n: int = 0
    t0: float = 0.0
    v: Optional[int] = None
    cap: Optional[int] = None
    base_cap: Optional[int] = None


def resolve_target(p: TTParams) -> float:
    """Target frame time in ms: T_rel * ref_ms when a relative target is given, else the absolute T_ms."""
    if p.T_rel is not None:
        if p.ref_ms is None:
            raise ValueError("TTParams.T_rel needs ref_ms (reference frame time on this GPU, e.g. from gpu_profile.json)")
        return float(p.T_rel) * float(p.ref_ms)
    return float(p.T_ms)


def before(pipe, p: TTParams, st: TTState) -> None:
    if p.T_rel is not None:
        p.T_ms = resolve_target(p)
    if st.base_ms is None:
        st.base_ms = float(pipe.scheduler.gpu_budget_ms)
    if p.mode == "steps":
        if st.n == 0:
            st.n_steps = p.n_init
        pipe.scheduler.gpu_budget_ms = st.base_ms * p.m_fixed
        pipe.config.setdefault("training", {})["n_micro_steps"] = max(1, int(round(st.n_steps)))
        rp = pipe.config["training"].get("replay")
        if p.adapt_views and rp and rp.get("joint"):
            if st.v is None:
                st.v = int(rp["joint"])
            rp["joint"] = int(st.v)
            pipe.config["training"]["replay_off"] = (st.v == 0)
        if p.adapt_growth:
            g = pipe.config.setdefault("gaussian", {})
            if st.base_cap is None:
                st.base_cap = int(g.get("max_gaussians", 500000))
            g["max_gaussians"] = int(st.cap) if st.cap is not None else st.base_cap
    else:
        pipe.scheduler.gpu_budget_ms = st.base_ms * st.m
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    st.t0 = time.perf_counter()


def after(pipe, p: TTParams, st: TTState) -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    ms = (time.perf_counter() - st.t0) * 1000.0
    st.n += 1
    st.ema_ms = ms if st.ema_ms is None else p.ema * ms + (1 - p.ema) * st.ema_ms
    if p.mode == "steps":
        if st.n >= p.warmup_frames:
            st.n_steps = min(p.n_max, max(p.n_min, st.n_steps * (p.T_ms / st.ema_ms) ** p.gamma))
            if p.adapt_views and st.v is not None:
                v_max = p.v_max if p.v_max is not None else getattr(st, "v_init", None)
                if getattr(st, "v_init", None) is None:
                    st.v_init = st.v; v_max = st.v if p.v_max is None else p.v_max
                at_floor = st.n_steps <= p.n_min + 1e-6
                if at_floor and st.ema_ms > 1.05 * p.T_ms and st.v > p.v_min:
                    st.v -= 1
                elif st.ema_ms < 0.90 * p.T_ms and st.v < v_max:
                    st.v += 1
            if p.adapt_growth:
                floor = st.n_steps <= p.n_min + 1e-6 and (not p.adapt_views or st.v is None or st.v <= p.v_min)
                if floor and st.ema_ms > 1.05 * p.T_ms:
                    n_now = int(pipe.gaussian_model.num_gaussians)
                    st.cap = n_now if st.cap is None else min(st.cap, n_now)
                elif st.ema_ms < 0.90 * p.T_ms:
                    st.cap = None
    elif st.n >= p.warmup_frames:
        st.m = min(p.m_max, max(1.0, st.m * (p.T_ms / st.ema_ms) ** p.gamma))


# Optimizer settings for the steps regime. Chosen on the four development scenes only
# (fr1_desk, fr3_structure_texture_near, replica_room1, replica_office2).
#
# v2 (default since 2026-11-12): learning rates x3 (scale x6) with a within-frame decay from 1.4x to 0.6x of the
#   base rate, Adam betas (0.5, 0.999). A beta/lr grid with 3 seeds (docs/a, tab C, C.1c) showed that once the lr
#   is chosen per setting the short beta2 of v1 brings nothing; the rule that matters is beta1 < sqrt(beta2).
#   Frozen check at 640x480 with k2_jr2b: test +0.33 dB over v1 (9/11 scenes), fresh -0.09 dB (2/5).
# v1 (paper draft up to 2026-11-12): learning rates x6 (scale x12), same decay, Adam betas (0.5, 0.8).
#   Select with the environment variable A3DGS_STEPS_REGIME=v1 to reproduce results frozen before the switch.
STEPS_REGIMES = {
    "v1": {"lr": {"position": 4.0e-4 * 6, "scale": 5e-3 * 12, "rotation": 1e-3 * 6, "opacity": 5e-2 * 6, "sh": 1.0e-2 * 6},
           "lr_in_frame": [1.4, 0.6], "adam_betas": [0.5, 0.8]},
    "v2": {"lr": {"position": 4.0e-4 * 3, "scale": 5e-3 * 6, "rotation": 1e-3 * 3, "opacity": 5e-2 * 3, "sh": 1.0e-2 * 3},
           "lr_in_frame": [1.4, 0.6], "adam_betas": [0.5, 0.999]},
}
STEPS_REGIME_VERSION = os.environ.get("A3DGS_STEPS_REGIME", "v2")
STEPS_REGIME_LR = STEPS_REGIMES[STEPS_REGIME_VERSION]["lr"]
STEPS_REGIME_LR_IN_FRAME = STEPS_REGIMES[STEPS_REGIME_VERSION]["lr_in_frame"]
STEPS_REGIME_ADAM_BETAS = STEPS_REGIMES[STEPS_REGIME_VERSION]["adam_betas"]


def apply_steps_regime(cfg: dict, version: Optional[str] = None) -> dict:
    """Install the steps-regime optimizer settings into a pipeline config (in place).

    version: "v1" or "v2"; default from A3DGS_STEPS_REGIME (else "v2"). Recorded in cfg["training"]["steps_regime"].
    """
    v = version or STEPS_REGIME_VERSION
    reg = STEPS_REGIMES[v]
    tr = cfg.setdefault("training", {})
    tr["learning_rate"] = dict(reg["lr"])
    tr["lr_in_frame"] = list(reg["lr_in_frame"])
    tr["adam_betas"] = list(reg["adam_betas"])
    tr["steps_regime"] = v
    return cfg
