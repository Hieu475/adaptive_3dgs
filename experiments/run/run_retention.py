#!/usr/bin/env python3
"""Long-term retention of the map: final-map PSNR on frames that were never mapped or mapped long ago.

Frames with index % 5 == 0 are never mapped (MonoGS' evaluation grid). After the last frame the final map
is rendered from those frames' ground-truth poses ("held-out, final map"); the PSNR of the same held-out
frames right when they arrive ("held-out, causal") and of mapped frames of the first and last thirds of the
sequence ("mapped, early / late", final map) are also reported. A map that only fits the recent views shows
a large gap between causal and final-map PSNR.
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import experiments.run.run_vgg as vgg  # noqa: E402  (installs the time-target / VGG wrappers)
from experiments.run.run_frozen_benchmark import load_benchmark_sequence  # noqa: E402
from experiments.run.stream_sequences import load_sequence  # noqa: E402
from src.core.pipeline import OnlineReconstructionPipeline  # noqa: E402
from src.evaluation.reproducibility import set_seed  # noqa: E402
from src.control import gpu_profile as gp  # noqa: E402

CONDS = {
    "orig": ("error_off", {}, {}),
    "k3": ("tts", {"T_ms": 1.0, "n_min": 3, "n_max": 3, "n_init": 3}, {}),
    "k10": ("tts", {"T_ms": 1.0, "n_min": 10, "n_max": 10, "n_init": 10}, {}),
    # replay constants chosen on the four development scenes: every 3rd step, 32-frame reservoir, every 2nd mapped frame
    "k3_rp": ("tts", {"T_ms": 1.0, "n_min": 3, "n_max": 3, "n_init": 3}, {"replay": {"every": 3, "size": 32, "stride": 2}}),
    # joint replay (chosen on the four development scenes): steps 2..K optimize the current frame jointly with 2 replayed frames
    "k3_jr": ("tts", {"T_ms": 1.0, "n_min": 3, "n_max": 3, "n_init": 3}, {"replay": {"every": 1, "size": 32, "stride": 2, "joint": 2}}),
    # joint replay drawing the replayed frames from the m stored frames closest in pose (keyframe window)
    "k3_jn4": ("tts", {"T_ms": 1.0, "n_min": 3, "n_max": 3, "n_init": 3}, {"replay": {"every": 1, "size": 32, "stride": 2, "joint": 2, "near": 4}}),
    "k3_jn8": ("tts", {"T_ms": 1.0, "n_min": 3, "n_max": 3, "n_init": 3}, {"replay": {"every": 1, "size": 32, "stride": 2, "joint": 2, "near": 8}}),
    "k3_c1": ("tts", {"T_ms": 1.0, "n_min": 3, "n_max": 3, "n_init": 3}, {"consolidation": {"beta": 1.0, "decay": 1.0}}),
    "k3_c4": ("tts", {"T_ms": 1.0, "n_min": 3, "n_max": 3, "n_init": 3}, {"consolidation": {"beta": 4.0, "decay": 1.0}}),
    "k3_c16": ("tts", {"T_ms": 1.0, "n_min": 3, "n_max": 3, "n_init": 3}, {"consolidation": {"beta": 16.0, "decay": 1.0}}),
    "k3_jr_c4": ("tts", {"T_ms": 1.0, "n_min": 3, "n_max": 3, "n_init": 3}, {"replay": {"every": 1, "size": 32, "stride": 2, "joint": 2}, "consolidation": {"beta": 4.0, "decay": 1.0}}),
    "k3_jr_s2": ("tts", {"T_ms": 1.0, "n_min": 3, "n_max": 3, "n_init": 3}, {"replay": {"every": 1, "size": 32, "stride": 2, "joint": 2, "scale": 0.5}}),
    "k3_jr_s4": ("tts", {"T_ms": 1.0, "n_min": 3, "n_max": 3, "n_init": 3}, {"replay": {"every": 1, "size": 32, "stride": 2, "joint": 2, "scale": 0.25}}),
    "k3_jr_s4x4": ("tts", {"T_ms": 1.0, "n_min": 3, "n_max": 3, "n_init": 3}, {"replay": {"every": 1, "size": 128, "stride": 2, "joint": 2, "scale": 0.25}}),
    "k3_jr_s8x16": ("tts", {"T_ms": 1.0, "n_min": 3, "n_max": 3, "n_init": 3}, {"replay": {"every": 1, "size": 256, "stride": 2, "joint": 2, "scale": 0.125}}),
    "k3_jr_div": ("tts", {"T_ms": 1.0, "n_min": 3, "n_max": 3, "n_init": 3}, {"replay": {"every": 1, "size": 32, "stride": 2, "joint": 2, "evict": "diverse"}}),
    "k3_jr_far8": ("tts", {"T_ms": 1.0, "n_min": 3, "n_max": 3, "n_init": 3}, {"replay": {"every": 1, "size": 32, "stride": 2, "joint": 2, "far": 8}}),
    "k3_jr_far16": ("tts", {"T_ms": 1.0, "n_min": 3, "n_max": 3, "n_init": 3}, {"replay": {"every": 1, "size": 32, "stride": 2, "joint": 2, "far": 16}}),
    "k3_jrb": ("tts", {"T_ms": 1.0, "n_min": 3, "n_max": 3, "n_init": 3}, {"replay": {"every": 1, "size": 32, "stride": 2, "joint": 2, "batched": True}}),
    "k3_jr3b": ("tts", {"T_ms": 1.0, "n_min": 3, "n_max": 3, "n_init": 3}, {"replay": {"every": 1, "size": 32, "stride": 2, "joint": 3, "batched": True}}),
    "k3_jr3": ("tts", {"T_ms": 1.0, "n_min": 3, "n_max": 3, "n_init": 3}, {"replay": {"every": 1, "size": 32, "stride": 2, "joint": 3}}),
    "k3_jr4b": ("tts", {"T_ms": 1.0, "n_min": 3, "n_max": 3, "n_init": 3}, {"replay": {"every": 1, "size": 32, "stride": 2, "joint": 4, "batched": True}}),
    "k3_jr6b": ("tts", {"T_ms": 1.0, "n_min": 3, "n_max": 3, "n_init": 3}, {"replay": {"every": 1, "size": 32, "stride": 2, "joint": 6, "batched": True}}),
    "k2_jr1b": ("tts", {"T_ms": 1.0, "n_min": 2, "n_max": 2, "n_init": 2}, {"replay": {"every": 1, "size": 32, "stride": 2, "joint": 1, "batched": True}}),
    "k2_jr2b": ("tts", {"T_ms": 1.0, "n_min": 2, "n_max": 2, "n_init": 2}, {"replay": {"every": 1, "size": 32, "stride": 2, "joint": 2, "batched": True}}),
    "k2_jr3b": ("tts", {"T_ms": 1.0, "n_min": 2, "n_max": 2, "n_init": 2}, {"replay": {"every": 1, "size": 32, "stride": 2, "joint": 3, "batched": True}}),
    "k3_jr1b": ("tts", {"T_ms": 1.0, "n_min": 3, "n_max": 3, "n_init": 3}, {"replay": {"every": 1, "size": 32, "stride": 2, "joint": 1, "batched": True}}),
    "k2": ("tts", {"T_ms": 1.0, "n_min": 2, "n_max": 2, "n_init": 2}, {}),
    "k10_rp": ("tts", {"T_ms": 1.0, "n_min": 10, "n_max": 10, "n_init": 10}, {"replay": {"every": 3, "size": 32, "stride": 2}}),
}


def parse_cond(name):
    """kN (N uniform steps), kN_rp (plus keyframe replay), kN_jt (plus joint two-view steps; set replay.every)."""
    import re
    m = re.fullmatch(r"k(\d+)(_rp|_jt)?", name)
    n = int(m.group(1))
    tt = {"T_ms": 1.0, "n_min": n, "n_max": n, "n_init": n}
    tr = {}
    if m.group(2) == "_rp":
        tr = {"replay": {"every": 3, "size": 32, "stride": 2}}
    elif m.group(2) == "_jt":
        tr = {"replay": {"every": 3, "size": 32, "stride": 2, "joint": 1}}
    return "tts", tt, tr


def gpu_relative_cond(name, a, sc, seed):
    """GPU-independent conditions (need --t_rel and a reference time on this GPU).

    ad_jrVb : V replayed views (batched), K adapted by the time controller to T = t_rel * ref_ms.
    auto    : (K, V) chosen from the dev Pareto ranking under the cost model of --gpu_profile, then K adapted.
    ref_ms is the measured frame time of the original system on this GPU: the `orig` result of the same
    scene/seed in --out_dir if it exists, else ref_ms from --gpu_profile.
    """
    if a.t_rel is None:
        raise SystemExit(f"condition {name} needs --t_rel")
    ref = None
    for orig in (a.out_dir / sc / f"orig{a.tag}_seed{seed}.json", a.out_dir / sc / f"orig_seed{seed}.json"):
        if orig.exists():
            ref = json.loads(orig.read_text())["mean_frame_ms"]
            break
    entry = gp.load_profile(a.gpu_profile, a.H, a.W) if a.gpu_profile else None
    if ref is None:
        if entry is None:
            raise SystemExit(f"{name}: no orig result for {sc} seed {seed} and no --gpu_profile for ref_ms")
        ref = entry["ref_ms"]
    T = a.t_rel * ref
    if name == "auto":
        if entry is None:
            raise SystemExit("auto needs --gpu_profile")
        K, V = gp.choose_kv(entry, T)
    else:
        import re
        m = re.fullmatch(r"ad(?:_jr(\d+)b)?", name)
        K, V = 3, int(m.group(1) or 0)
    tt = {"T_rel": a.t_rel, "ref_ms": ref, "n_init": K, "n_min": 1, "n_max": max(2 * K, 4), "adapt_views": bool(a.adapt_views), "v_min": int(a.v_min),
          "adapt_growth": bool(a.adapt_growth)}
    tr = {"replay": {"every": 1, "size": 32, "stride": 2, "joint": V, "batched": True}} if V > 0 else {}
    meta = {"t_rel": a.t_rel, "ref_ms": ref, "T_ms": T, "K_init": K, "V": V}
    return "tts", tt, tr, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", required=True)
    ap.add_argument("--conds", nargs="+", default=list(CONDS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--n_frames", type=int, default=150)
    ap.add_argument("--offset", type=int, default=0, help="start the sequence at this frame (fresh window)")
    ap.add_argument("--set", nargs="*", default=[], help="training overrides, e.g. replay.every=3 replay.size=8")
    ap.add_argument("--cfg", nargs="*", default=[], help="overrides relative to the whole config, e.g. densification.disable_pruning=1")
    ap.add_argument("--tag", default="")
    ap.add_argument("--H", type=int, default=240)
    ap.add_argument("--W", type=int, default=320)
    ap.add_argument("--out_dir", type=Path, default=ROOT / "results" / "controllers" / "retention")
    ap.add_argument("--t_rel", type=float, default=None,
                    help="relative time target for the ad_*/auto conditions: T = t_rel * frame time of `orig` on this GPU "
                         "(run `orig` first in --conds, or give --gpu_profile)")
    ap.add_argument("--gpu_profile", default=None, help="gpu_profile.json from experiments/run/calibrate_gpu.py, or 'auto' for this GPU's default profile")
    ap.add_argument("--stream", action="store_true",
                    help="read frames from disk on access instead of loading the whole sequence to the GPU "
                         "(always on for replicanice_* and tum_fr3_long_office; needed for full sequences)")
    ap.add_argument("--lr_mult", type=float, default=1.0, help="multiply every learning rate of the config (lr sweeps)")
    ap.add_argument("--adapt_views", action="store_true",
                    help="ad_*/auto: also lower the number of replayed views when K is at its minimum and the frame is over target")
    ap.add_argument("--adapt_growth", action="store_true",
                    help="ad_*/auto: stop map growth when K and V are at their floors and the frame is still over target")
    ap.add_argument("--v_min", type=int, default=1, help="with --adapt_views: lowest number of replayed views")
    ap.add_argument("--trace", action="store_true",
                    help="store per-frame time, and every 25 frames the Gaussian count, VRAM and controller step count")
    ap.add_argument("--mem_frac", type=float, default=0.70, help="fraction of GPU memory this process may use")
    ap.add_argument("--dump", action="store_true",
                    help="also write per-frame poses/PSNR, GT+rendered thumbnails and map snapshots for the replay viewer "
                         "(<out_dir>/dump/<scene>_<cond>/, same layout as run_monogs_hybrid.py --dump); poses are ground truth")
    ap.add_argument("--dump_every", type=int, default=1, help="write thumbnails for every k-th frame")
    ap.add_argument("--snap_every", type=int, default=10, help="write a map snapshot every k frames (and the last)")
    ap.add_argument("--cvq_every", type=int, default=10, help="with --dump: CVQ/CUC checkpoint every k frames (re-renders all held-out frames released so far)")
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(a.mem_frac, 0)
    for sc in a.scenes:
        if a.stream or sc.startswith("replicanice_") or sc.startswith("replicahalf_") or sc in ("tum_fr3_long_office", "tum_fr1_room_full"):
            frames, intr = load_sequence(sc, a.offset + a.n_frames + 1, a.H, a.W)
        else:
            frames, intr = load_benchmark_sequence(scene_name=sc, n_frames=a.offset + a.n_frames + 1, H=a.H, W=a.W, device="cuda")
        frames = frames[a.offset:]
        n = len(frames)
        for seed in a.seeds:
            for name in a.conds:
                target = a.out_dir / sc / f"{name}{a.tag}_seed{seed}.json"
                if target.exists():
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                set_seed(seed)
                meta = {}
                if name == "auto" or name.startswith("ad"):
                    cond, tt, tr, meta = gpu_relative_cond(name, a, sc, seed)
                else:
                    cond, tt, tr = CONDS[name] if name in CONDS else parse_cond(name)
                _, cfg = vgg.config_for(cond, seed, 15.0, "cuda", {}, tt)
                cfg["training"].update(copy.deepcopy(tr))
                for kv in a.set:
                    path, val = kv.split("=")
                    node, keys = cfg["training"], path.split(".")
                    for k in keys[:-1]:
                        node = node.setdefault(k, {})
                    try:
                        if "," in val:  # list value, e.g. adam_betas=0.9,0.999
                            node[keys[-1]] = [float(v) for v in val.split(",")]
                        else:
                            node[keys[-1]] = float(val) if "." in val else int(val)
                    except ValueError:
                        node[keys[-1]] = val
                if a.lr_mult != 1.0:
                    cfg["training"]["learning_rate"] = {k: v * a.lr_mult for k, v in cfg["training"]["learning_rate"].items()}
                for kv in a.cfg:
                    path, val = kv.split("=")
                    node, keys = cfg, path.split(".")
                    for k in keys[:-1]:
                        node = node.setdefault(k, {})
                    try:
                        node[keys[-1]] = float(val) if "." in val else int(val)
                    except ValueError:
                        node[keys[-1]] = val
                vgg.STATES.clear(); vgg.TT_STATES.clear()
                pipe = OnlineReconstructionPipeline(config=cfg, device="cuda")
                torch.cuda.reset_peak_memory_stats()
                pipe.initialize(rgb=frames[0]["rgb"], depth=frames[0]["depth"], intrinsics=intr, pose=frames[0]["pose"])
                held, causal, mapped_idx, t_ms, trace = [], [], [], [], []
                dump_dir, dump_rec = None, []
                if a.dump:
                    import cv2
                    from experiments.run.run_monogs_hybrid import write_ply
                    dump_dir = a.out_dir / "dump" / f"{sc}_{name}{a.tag}"
                    (dump_dir / "frames").mkdir(parents=True, exist_ok=True)
                    from experiments.run.replay_metrics import CVQTracker, LPIPSMeter, cvq_auc, final_map_metrics
                    lp, cvq, cvq_pts = LPIPSMeter(), CVQTracker(intr, a.H, a.W), []

                def dump_frame(t, ms):  # after the timers; eval_frame changes no state
                    f = frames[t]
                    out = pipe.eval_frame(rgb=f["rgb"], depth=f["depth"], pose=f["pose"], return_images=True)
                    c2w = np.linalg.inv(f["pose"].cpu().numpy())
                    if t > 0 and t % 5 == 0:   # CVQ: held-out frames add reference samples, all others count as source views
                        cvq.add_heldout(f["rgb"], f["depth"], f["pose"])
                    else:
                        cvq.add_source(f["depth"], f["pose"])
                    if t > 0 and t % a.cvq_every == 0:
                        cvq_pts.append(cvq.checkpoint(pipe, t / (n - 1), t))
                    dump_rec.append({"i": t, "psnr": float(out["psnr"]), "ssim": float(out["ssim"]), "depth_rmse": float(out["depth_rmse_gt_valid"]),
                                     "lpips": lp(out["images"]["rgb_prediction"], f["rgb"]), "held": bool(t > 0 and t % 5 == 0),
                                     "n": int(pipe.gaussian_model.num_gaussians), "track_ms": 0.0, "map_ms": ms,
                                     "c2w": c2w.reshape(-1).tolist(), "gt_c2w": c2w.reshape(-1).tolist()})
                    if t % a.dump_every == 0:
                        for tag, img in (("gt", f["rgb"]), ("pred", out["images"]["rgb_prediction"])):
                            im = (torch.clamp(img.cpu(), 0, 1).numpy() * 255).astype(np.uint8)
                            im = cv2.resize(im, (320, 240), interpolation=cv2.INTER_AREA)
                            cv2.imwrite(str(dump_dir / "frames" / f"{tag}_{t:04d}.jpg"), im[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 82])
                    if t % a.snap_every == 0 or t == n - 1:
                        write_ply(dump_dir / f"map_{t:04d}.ply", pipe.gaussian_model)

                if dump_dir is not None:
                    dump_frame(0, 0.0)
                for t in range(1, n):
                    f = frames[t]
                    if t % 5 == 0:
                        held.append(t)
                        causal.append(float(pipe.eval_frame(rgb=f["rgb"], depth=f["depth"], pose=f["pose"])["psnr"]))
                    else:
                        torch.cuda.synchronize(); t0 = time.perf_counter()
                        pipe.process_frame(rgb=f["rgb"], depth=f["depth"], gt_pose=f["pose"])
                        torch.cuda.synchronize(); t_ms.append(1000 * (time.perf_counter() - t0))
                        mapped_idx.append(t)
                        if a.trace and len(mapped_idx) % 25 == 0:
                            trace.append({"t": t, "N": int(pipe.gaussian_model.num_gaussians),
                                          "vram_mb": torch.cuda.memory_allocated() / 2 ** 20,
                                          "peak_vram_mb": torch.cuda.max_memory_allocated() / 2 ** 20,
                                          "K": float(vgg.TT_STATES[0].n_steps) if vgg.TT_STATES else None,
                                          "V": (vgg.TT_STATES[0].v if vgg.TT_STATES else None),
                                          "cap": (vgg.TT_STATES[0].cap if vgg.TT_STATES else None),
                                          "ms_last25": float(np.mean(t_ms[-25:]))})
                    if dump_dir is not None:
                        dump_frame(t, t_ms[-1] if t % 5 else 0.0)
                ev = lambda t: float(pipe.eval_frame(rgb=frames[t]["rgb"], depth=frames[t]["depth"], pose=frames[t]["pose"])["psnr"])
                final_held = [ev(t) for t in held]
                thirds = [float(np.mean([p for t, p in zip(held, final_held) if lo * n / 3 <= t < (lo + 1) * n / 3] or [np.nan]))
                          for lo in range(3)]
                early = [ev(t) for t in mapped_idx[: len(mapped_idx) // 3]][::3]
                late = [ev(t) for t in mapped_idx[-(len(mapped_idx) // 3):]][::3]
                res = {"scene": sc, "cond": name + a.tag, "seed": seed, "n_frames": n, "n_heldout": len(held),
                       "heldout_causal": float(np.mean(causal)), "heldout_final": float(np.mean(final_held)),
                       "mapped_early_final": float(np.mean(early)), "mapped_late_final": float(np.mean(late)),
                       "N_final": int(pipe.gaussian_model.num_gaussians), "mean_frame_ms": float(np.mean(t_ms[5:])),
                       "peak_vram_mb": float(torch.cuda.max_memory_allocated() / 2 ** 20),
                       "gpu": torch.cuda.get_device_name(0), "H": a.H, "W": a.W, "lr_mult": a.lr_mult,
                       "steps_regime": cfg["training"].get("steps_regime"),
                       "heldout_final_thirds": thirds, **meta}
                if a.trace:
                    res["trace"] = trace
                    res["frame_ms"] = [round(x, 2) for x in t_ms]
                if meta and vgg.TT_STATES:
                    res["K_final"] = float(vgg.TT_STATES[0].n_steps)
                target.write_text(json.dumps(res, indent=1))
                if dump_dir is not None:
                    Kc = [float(intr[0, 0]), float(intr[1, 1]), float(intr[0, 2]), float(intr[1, 2]), int(a.W), int(a.H)]
                    (dump_dir / "trajectory.json").write_text(json.dumps({
                        "scene": sc, "cond": name + a.tag, "K": Kc, "thumb": [320, 240], "holdout_every": 5, "poses": "gt",
                        "fps": 5 if sc.startswith("replica_") else 30, "frames": dump_rec, "cvq": cvq_pts, "final_map": final_map_metrics(cvq, pipe, lp), "cvq_auc": cvq_auc(cvq_pts),
                        "cuc20_last": next((c["cuc"] for c in reversed(cvq_pts) if c["cuc"] is not None), None)}))
                print("DONE", sc, name + a.tag, seed, {k: round(v, 2) for k, v in res.items() if isinstance(v, float)}, flush=True)
                del pipe; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
