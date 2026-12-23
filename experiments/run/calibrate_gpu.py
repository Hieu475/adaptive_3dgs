#!/usr/bin/env python3
"""Calibrate the mapper's cost on the current GPU (run once per GPU and resolution, ~2-5 min).

For each (K, V) option the pipeline maps `--warm` frames of a development scene and then times `--measure`
frames; the original system is timed the same way and gives ref_ms (reference for relative targets
T = t_rel * ref_ms). The frame time is fitted as

    tau(K, V) = a + b*K + c*(K-1)*V      [ms]

(K steps per frame; V replayed views batched into steps 2..K). The result is merged into a gpu_profile.json
keyed by resolution, together with VRAM numbers used to size memory-dependent settings
(src/control/gpu_profile.py). Nothing is tuned here: the profile only measures cost.

    python experiments/run/calibrate_gpu.py --H 480 --W 640
    python experiments/run/run_retention.py --scenes ... --conds orig auto --t_rel 1.0 --gpu_profile <profile>
"""
import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import experiments.run.run_vgg as vgg  # noqa: E402
from experiments.run.stream_sequences import load_sequence  # noqa: E402
from experiments.run.run_retention import CONDS  # noqa: E402
from src.core.pipeline import OnlineReconstructionPipeline  # noqa: E402
from src.evaluation.reproducibility import set_seed  # noqa: E402
from src.control import gpu_profile as gp  # noqa: E402

DEFAULT_OPTIONS = ["k1", "k2", "k3", "k4", "k2_jr1b", "k2_jr2b", "k2_jr3b", "k3_jr1b", "k3_jrb", "k3_jr3b", "k3_jr4b"]


def kv_of(name):
    m = re.fullmatch(r"k(\d+)(?:_jr(\d)?b)?", name)
    if not m:
        raise ValueError(name)
    return int(m.group(1)), (0 if "_jr" not in name else int(m.group(2) or 2))


def cond_of(name):
    if name in CONDS:
        return CONDS[name]
    K, V = kv_of(name)
    tt = {"T_ms": 1.0, "n_min": K, "n_max": K, "n_init": K}
    tr = {"replay": {"every": 1, "size": 32, "stride": 2, "joint": V, "batched": True}} if V else {}
    return "tts", tt, tr


def time_option(name, frames, intr, warm, measure, seed):
    cond, tt, tr = cond_of(name)
    set_seed(seed)
    _, cfg = vgg.config_for(cond, seed, 15.0, "cuda", {}, tt)
    cfg["training"].update(json.loads(json.dumps(tr)))
    vgg.STATES.clear(); vgg.TT_STATES.clear()
    torch.cuda.empty_cache(); torch.cuda.synchronize()
    base_alloc = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    pipe = OnlineReconstructionPipeline(config=cfg, device="cuda")
    pipe.initialize(rgb=frames[0]["rgb"], depth=frames[0]["depth"], intrinsics=intr, pose=frames[0]["pose"])
    ms = []
    for t in range(1, warm + measure + 1):
        f = frames[t]
        torch.cuda.synchronize(); t0 = time.perf_counter()
        pipe.process_frame(rgb=f["rgb"], depth=f["depth"], gt_pose=f["pose"])
        torch.cuda.synchronize()
        if t > warm:
            ms.append(1000 * (time.perf_counter() - t0))
    n_g = int(pipe.gaussian_model.num_gaussians)
    out = {"ms_mean": float(np.mean(ms)), "ms_median": float(np.median(ms)), "ms_std": float(np.std(ms)),
           "N": n_g, "peak_vram_mb": torch.cuda.max_memory_allocated() / 2 ** 20,
           "alloc_mb": (torch.cuda.memory_allocated() - base_alloc) / 2 ** 20}
    del pipe; torch.cuda.empty_cache()
    return out


def fit(rows):
    X = np.array([[1.0, r["K"], max(0, r["K"] - 1) * r["V"]] for r in rows])
    y = np.array([r["ms_mean"] for r in rows])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    r2 = 1 - float(np.sum((y - pred) ** 2)) / max(1e-9, float(np.sum((y - y.mean()) ** 2)))
    loo = []
    for i in range(len(rows)):  # leave-one-out relative error: prediction quality on points not used to fit
        m = np.arange(len(rows)) != i
        ci, *_ = np.linalg.lstsq(X[m], y[m], rcond=None)
        loo.append(abs(float(X[i] @ ci) - y[i]) / y[i])
    return {"a": float(coef[0]), "b": float(coef[1]), "c": float(coef[2]), "r2": r2,
            "loo_rel_err_mean": float(np.mean(loo)), "loo_rel_err_max": float(np.max(loo))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--H", type=int, default=480)
    ap.add_argument("--W", type=int, default=640)
    ap.add_argument("--scene", default="tum_fr1_desk", help="a development scene (never a test scene)")
    ap.add_argument("--options", nargs="+", default=DEFAULT_OPTIONS)
    ap.add_argument("--warm", type=int, default=30)
    ap.add_argument("--measure", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=None, help="default: results/gpu_profiles/<gpu>.json")
    a = ap.parse_args()

    name = torch.cuda.get_device_name(0)
    out = a.out or gp.default_profile_path()
    _, total = torch.cuda.mem_get_info()
    frames, intr = load_sequence(a.scene, a.warm + a.measure + 1, a.H, a.W, lazy=a.scene.startswith("replicanice_"))
    free_after_frames, _ = torch.cuda.mem_get_info()

    ref = time_option("orig", frames, intr, a.warm, a.measure, a.seed)
    print(f"orig: {ref['ms_mean']:.1f} ms  N={ref['N']}", flush=True)
    rows = []
    for opt in a.options:
        K, V = kv_of(opt)
        r = time_option(opt, frames, intr, a.warm, a.measure, a.seed)
        r.update(name=opt, K=K, V=V)
        rows.append(r)
        print(f"{opt:10s} K={K} V={V}: {r['ms_mean']:.1f} ms (sd {r['ms_std']:.1f})  N={r['N']}  peak {r['peak_vram_mb']:.0f} MB", flush=True)
    cm = fit(rows)
    bpg = float(np.median([r["alloc_mb"] * 2 ** 20 / max(1, r["N"]) for r in rows]))
    entry = {"H": a.H, "W": a.W, "scene": a.scene, "warm": a.warm, "measure": a.measure,
             "ref_ms": ref["ms_mean"], "ref": ref, "cost_model": cm, "options": rows,
             "vram_free_mb": free_after_frames / 2 ** 20, "bytes_per_gaussian": bpg,
             "peak_vram_mb_max": max(r["peak_vram_mb"] for r in rows), "date": datetime.now().isoformat(timespec="seconds")}
    entry["suggested"] = {"max_gaussians": gp.max_gaussians(entry), "replay": gp.replay_settings(entry),
                          "kv_at_t_rel": {str(t): list(gp.choose_kv(entry, t * entry["ref_ms"])) for t in (0.5, 0.75, 1.0, 1.25, 1.5)}}

    prof = json.loads(out.read_text()) if out.exists() else {}
    prof.update({"gpu": name, "vram_total_mb": total / 2 ** 20, "torch": torch.__version__, "cuda": torch.version.cuda})
    prof.setdefault("resolutions", {})[gp.res_key(a.H, a.W)] = entry
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(prof, indent=1))
    print(f"\ncost model: tau = {cm['a']:.1f} + {cm['b']:.1f}*K + {cm['c']:.1f}*(K-1)*V ms  "
          f"R2={cm['r2']:.3f}  LOO err mean {100*cm['loo_rel_err_mean']:.1f}% max {100*cm['loo_rel_err_max']:.1f}%")
    print(f"ref_ms={entry['ref_ms']:.1f}  bytes/Gaussian~{bpg:.0f}  suggested={entry['suggested']}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
