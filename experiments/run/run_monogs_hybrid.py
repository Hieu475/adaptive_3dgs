#!/usr/bin/env python3
"""Hybrid system: MonoGS tracker for poses, our mapper for the map.

Needs a MonoGS checkout (https://github.com/muskie82/MonoGS) whose submodules are built in the active
environment, and the TUM data linked at <MonoGS>/datasets/tum. Per frame:
  1. MonoGS tracking: starting from the previous pose, optimize a 6-DoF correction (100 Adam iterations,
     MonoGS photometric+depth loss, MonoGS rasterizer) against the render of OUR current map. Our Gaussians
     are handed over through a thin adapter that exposes the attributes MonoGS' renderer reads.
  2. Our mapper (src.core.pipeline) maps the frame at the estimated pose (original budgeted system, K uniform
     steps, or time-targeted steps).
Frames with index % 5 == 0 (index > 0), the grid on which MonoGS evaluates, are tracked but never mapped; their PSNR
(final map, rendered from the estimated pose, MonoGS' own psnr function) is the held-out quality, as in MonoGS' eval. ATE is the Umeyama-aligned RMSE of the estimated against ground-truth camera centers.

usage (MonoGS env): python experiments/run/run_monogs_hybrid.py --monogs <path> --config <yaml> --cond k3 --n_frames 150
"""
import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--monogs", type=Path, required=True)
    ap.add_argument("--config", required=True, help="MonoGS yaml, relative to the MonoGS checkout")
    ap.add_argument("--conds", nargs="+", default=["orig", "k3"], choices=["orig", "k3", "k6", "k10", "tts60", "k3_rp", "k10_rp", "k3_jr", "k3_jn", "k3_jn8", "k3_jr3b", "orig_iv", "v3c", "v3c_pr", "v3c_prk", "v3c_pr10", "v3c_ba", "v3c_prr", "v3c_prr3"])
    ap.add_argument("--map_gt", action="store_true",
                    help="diagnostic: map with ground-truth poses; the MonoGS tracker still runs on every frame against that map "
                         "(initialized from its own previous estimate) and only its ATE is reported")
    ap.add_argument("--ba_kf_every", type=int, default=4, help="v3c_ba: every k-th mapped frame is a keyframe")
    ap.add_argument("--ba_window", type=int, default=8, help="v3c_ba: keyframes in the bundle-adjustment window")
    ap.add_argument("--ba_iters", type=int, default=30, help="v3c_ba: pose iterations per keyframe")
    ap.add_argument("--t_rel", type=float, default=1.0, help="v3c: frame-time target relative to ref_ms of the GPU profile")
    ap.add_argument("--n_frames", type=int, default=150)
    ap.add_argument("--holdout_every", type=int, default=5, help="frames with index %% holdout_every == 0 (index > 0) are tracked but never mapped")
    ap.add_argument("--track_iters", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", type=Path, default=ROOT / "results" / "baselines" / "monogs_hybrid")
    ap.add_argument("--dump", action="store_true",
                    help="also write per-frame poses/PSNR, GT+rendered thumbnails and map snapshots for the replay viewer "
                         "(<out_dir>/dump/<scene>_<cond>/); timings are unaffected, the extra renders happen outside the timers")
    ap.add_argument("--dump_every", type=int, default=1, help="write thumbnails for every k-th frame")
    ap.add_argument("--snap_every", type=int, default=50, help="write a map snapshot every k frames (and the last)")
    ap.add_argument("--cvq_every", type=int, default=20, help="with --dump: CVQ/CUC checkpoint every k frames (re-renders all held-out frames released so far)")
    return ap.parse_args()


def write_ply(path, gm):
    """3DGS-style binary PLY (SH degree 0, log-scales, logit opacity) from our Gaussian model."""
    C0_ = 0.28209479177387814
    with torch.no_grad():
        pos = gm.positions.detach().float().cpu().numpy()
        col = ((gm.get_colors(None) - 0.5) / C0_).detach().float().cpu().numpy()
        op = gm._opacity.detach().float().reshape(-1).cpu().numpy()
        sc = gm._scaling.detach().float().cpu().numpy()
        q = gm.rotations.detach().float().cpu().numpy()
    n = len(pos)
    names = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    arr = np.concatenate([pos, col, op[:, None], sc, q], axis=1).astype("<f4")
    hdr = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % n + "".join("property float %s\n" % k for k in names) + "end_header\n"
    with open(path, "wb") as f:
        f.write(hdr.encode("ascii"))
        f.write(arr.tobytes())


def main():
    a = parse()
    os.chdir(a.monogs)
    sys.path.insert(0, str(a.monogs))
    sys.path.insert(1, str(ROOT))
    from munch import munchify

    from gaussian_splatting.gaussian_renderer import render
    from gaussian_splatting.utils.graphics_utils import getProjectionMatrix2
    from utils.camera_utils import Camera
    from utils.config_utils import load_config
    from utils.dataset import load_dataset
    from utils.eval_utils import evaluate_evo
    from gaussian_splatting.utils.image_utils import psnr as monogs_psnr
    from utils.pose_utils import update_pose
    from utils.slam_utils import get_loss_tracking

    import experiments.run.run_vgg as vgg  # noqa: E402  (installs the time-target wrapper)
    from src.core.pipeline import OnlineReconstructionPipeline  # noqa: E402
    from src.evaluation.reproducibility import set_seed  # noqa: E402

    C0 = 0.28209479177387814
    cfg = load_config(a.config)
    cfg["Training"]["monocular"] = cfg["Dataset"]["sensor_type"] == "monocular"
    model_params, pipeline_params = munchify(cfg["model_params"]), munchify(cfg["pipeline_params"])
    model_params.sh_degree = 0
    dataset = load_dataset(model_params, model_params.source_path, config=cfg)
    n = min(a.n_frames, len(dataset))
    track_iters = a.track_iters or cfg["Training"]["tracking_itr_num"]
    background = torch.zeros(3, dtype=torch.float32, device="cuda")
    proj = getProjectionMatrix2(znear=0.01, zfar=100.0, fx=dataset.fx, fy=dataset.fy, cx=dataset.cx, cy=dataset.cy,
                                W=dataset.width, H=dataset.height).transpose(0, 1).to("cuda")
    K = torch.tensor([[dataset.fx, 0, dataset.cx], [0, dataset.fy, dataset.cy], [0, 0, 1]], dtype=torch.float32, device="cuda")

    class MapView:
        """The attributes MonoGS' renderer reads, built from our Gaussian model (SH degree 0)."""
        active_sh_degree = 0
        max_sh_degree = 0

        def __init__(self, gm):
            with torch.no_grad():
                rot = gm._rotation
                self.get_xyz = gm.positions.detach()
                self.get_opacity = gm.opacities.detach().reshape(-1, 1)
                self.get_scaling = gm.scales.detach()
                self.get_rotation = (rot / (rot.norm(dim=-1, keepdim=True) + 1e-8)).detach()
                self.get_features = ((gm.get_colors(None) - 0.5) / C0).detach().unsqueeze(1)

    def w2c(cam):
        m = torch.eye(4, device="cuda")
        m[:3, :3], m[:3, 3] = cam.R, cam.T
        return m

    def window_ba(pipe, kfs, iters, lr_rot=3e-3, lr_trans=1e-3):
        """Pose-only bundle adjustment over a window of keyframes against the current map (map frozen), as in
        MonoGS's windowed mapping: photometric L1 + 0.5 depth L1, one SE(3) correction and one Adam per keyframe,
        keyframes flagged 'fixed' (the first one) anchor the gauge. Returns nothing; updates kf['pose'] in place."""
        from src.core.rasterizer import render_multi
        free = [k for k in kfs if not k["fixed"]]
        if not free:
            return
        gm = pipe.gaussian_model
        Hh, Ww = kfs[0]["depth"].shape
        with torch.no_grad():
            idx = torch.where(pipe._in_frustum_union([k["pose"] for k in kfs], Ww, Hh, 0.15))[0]
            means, quats = gm.positions[idx].detach(), gm._rotation[idx].detach()
            scales, cols = torch.exp(gm._scaling[idx]).detach(), gm.get_colors()[idx].detach()
            ops = gm.opacities.squeeze(-1)[idx].detach()
        rgbs = torch.stack([k["rgb"] for k in kfs]); depths = torch.stack([k["depth"] for k in kfs])
        pipe._pose_adam = {kk: v for kk, v in getattr(pipe, "_pose_adam", {}).items() if not str(kk).startswith("ba")}
        cfg_lr = {"lr_rot": lr_rot, "lr_trans": lr_trans}
        for _ in range(iters):
            deltas = [torch.zeros(6, device="cuda", requires_grad=not k["fixed"]) for k in kfs]
            poses = torch.stack([pipe._se3_exp(d) @ k["pose"] if not k["fixed"] else k["pose"] for d, k in zip(deltas, kfs)])
            outs = render_multi(means, None, cols, ops, poses, pipe.intrinsics, Ww, Hh, quats=quats, scales=scales)
            loss = 0.0
            for v, o in enumerate(outs):
                dv = (depths[v] > 0) & (o["alpha"] > 0.5)
                loss = loss + (o["color"] - rgbs[v]).abs().mean() + 0.5 * ((o["depth"] - depths[v]).abs() * dv).sum() / dv.sum().clamp(min=1)
            loss.backward()
            with torch.no_grad():
                for v, (d, k) in enumerate(zip(deltas, kfs)):
                    if k["fixed"] or d.grad is None or not bool(torch.isfinite(d.grad).all()):
                        continue
                    inc = pipe._pose_adam_step(f"ba{k['i']}", d.grad, cfg_lr)
                    k["pose"].copy_(pipe._se3_exp(inc) @ k["pose"])

    def track(pipe, vp, prev):
        """MonoGS tracking iterations against our current map."""
        vp.update_RT(prev.R, prev.T)
        opt = torch.optim.Adam([
            {"params": [vp.cam_rot_delta], "lr": cfg["Training"]["lr"]["cam_rot_delta"]},
            {"params": [vp.cam_trans_delta], "lr": cfg["Training"]["lr"]["cam_trans_delta"]},
            {"params": [vp.exposure_a], "lr": 0.01}, {"params": [vp.exposure_b], "lr": 0.01}])
        view = MapView(pipe.gaussian_model)
        for _ in range(track_iters):
            pkg = render(vp, view, pipeline_params, background)
            opt.zero_grad()
            loss = get_loss_tracking(cfg, pkg["render"], pkg["depth"], pkg["opacity"], vp)
            loss.backward()
            with torch.no_grad():
                opt.step()
                if update_pose(vp):
                    break

    spec = {"orig": ("error_off", {}), "k3": ("tts", {"T_ms": 1.0, "n_min": 3, "n_max": 3, "n_init": 3}),
            "k6": ("tts", {"T_ms": 1.0, "n_min": 6, "n_max": 6, "n_init": 6}),
            "k10": ("tts", {"T_ms": 1.0, "n_min": 10, "n_max": 10, "n_init": 10}), "tts60": ("tts", {"T_ms": 60.0}),
            "k3_rp": ("tts", {"T_ms": 1.0, "n_min": 3, "n_max": 3, "n_init": 3}), "k10_rp": ("tts", {"T_ms": 1.0, "n_min": 10, "n_max": 10, "n_init": 10}),
            "k3_jr": ("tts", {"T_ms": 1.0, "n_min": 3, "n_max": 3, "n_init": 3}),
            "k3_jn": ("tts", {"T_ms": 1.0, "n_min": 3, "n_max": 3, "n_init": 3}), "k3_jn8": ("tts", {"T_ms": 1.0, "n_min": 3, "n_max": 3, "n_init": 3}),
            "k3_jr3b": ("tts", {"T_ms": 1.0, "n_min": 3, "n_max": 3, "n_init": 3}),
            "orig_iv": ("error_off", {})}
    if any(c.startswith("v3c") for c in a.conds):
        # v3c mapper (docs/a): calibrated controller targeting t_rel x the original system's mapping time on this GPU
        # (ref_ms of results/gpu_profiles/<gpu>.json at this resolution), (K, V) from the cost model, adaptive V and growth
        from src.control import gpu_profile as gp
        entry = gp.load_profile("auto", int(cfg["Dataset"]["Calibration"]["height"]), int(cfg["Dataset"]["Calibration"]["width"]))
        T = a.t_rel * entry["ref_ms"]; K0, V0 = gp.choose_kv(entry, T)
        spec["v3c"] = ("tts", {"T_rel": a.t_rel, "ref_ms": entry["ref_ms"], "n_init": K0, "n_min": 1, "n_max": max(2 * K0, 4),
                               "adapt_views": True, "adapt_growth": True, "v_min": 1})
        V3C_REPLAY = {"every": 1, "size": 32, "stride": 2, "joint": V0, "batched": True, "first_step_joint": True}
        spec["v3c_pr"] = spec["v3c_prk"] = spec["v3c_pr10"] = spec["v3c_ba"] = spec["v3c_prr"] = spec["v3c_prr3"] = spec["v3c"]
    a.out_dir.mkdir(parents=True, exist_ok=True)
    scene = Path(cfg["Dataset"]["dataset_path"]).name.replace("rgbd_dataset_freiburg", "fr")
    for name in a.conds:
        target = a.out_dir / f"{scene}_{name}{'_mapgt' if a.map_gt else ''}_seed{a.seed}.json"
        if target.exists():
            continue
        set_seed(a.seed)
        cond, tt = spec[name]
        _, pcfg = vgg.config_for(cond, a.seed, 15.0, "cuda", {}, tt)
        if name == "k3_jr":  # joint replay: steps 2..K optimize the current frame with 2 replayed frames
            pcfg["training"]["replay"] = {"every": 1, "size": 32, "stride": 2, "joint": 2}
        if name == "k3_jr3b":  # joint replay with three replayed views, rendered with the current view in one call
            pcfg["training"]["replay"] = {"every": 1, "size": 32, "stride": 2, "joint": 3, "batched": True}
        if name in ("k3_jn", "k3_jn8"):  # joint replay over a pose-proximity keyframe window
            pcfg["training"]["replay"] = {"every": 1, "size": 32, "stride": 2, "joint": 2, "near": 4 if name == "k3_jn" else 8}
        if name.endswith("_rp"):  # keyframe replay, constants chosen on the development scenes
            pcfg["training"]["replay"] = {"every": 3, "size": 32, "stride": 2}
        if name in ("orig_iv", "v3c", "v3c_pr", "v3c_prk", "v3c_pr10", "v3c_ba", "v3c_prr", "v3c_prr3"):  # pruning fix + larger cap (shared base fix for long sequences)
            pcfg["densification"]["prune_mode"] = "in_view"; pcfg["gaussian"]["max_gaussians"] = 2000000
        if name in ("v3c", "v3c_pr", "v3c_prk", "v3c_pr10", "v3c_ba", "v3c_prr", "v3c_prr3"):
            pcfg["training"]["replay"] = dict(V3C_REPLAY); pcfg["training"]["visible_subset"] = True
            pcfg["rendering"]["frustum_cull"] = True
            pcfg["rendering"]["native_quats"] = True; pcfg["training"]["adam_masked"] = True
        if name == "v3c_pr":  # refine the current and replayed camera poses jointly with the map
            pcfg["training"]["pose_refine"] = {"lr_rot": 3e-3, "lr_trans": 1e-3}
        if name == "v3c_prk":  # replayed (stored keyframe) poses only, 10x smaller steps
            pcfg["training"]["pose_refine"] = {"lr_rot": 3e-4, "lr_trans": 1e-4, "current": False}
        if name == "v3c_pr10":  # current and replayed poses, 10x smaller steps
            pcfg["training"]["pose_refine"] = {"lr_rot": 3e-4, "lr_trans": 1e-4}
        if name == "v3c_prr":   # current + replayed poses, gradient-proportional steps (shared running RMS)
            pcfg["training"]["pose_refine"] = {"opt": "rms", "lr_rot": 3e-4, "lr_trans": 1e-4}
        if name == "v3c_prr3":  # same, 3x larger
            pcfg["training"]["pose_refine"] = {"opt": "rms", "lr_rot": 1e-3, "lr_trans": 3e-4}
        pipe = OnlineReconstructionPipeline(config=pcfg, device="cuda")
        vgg.STATES.clear(); vgg.TT_STATES.clear()
        cams, est, gt, held, mapped_psnr, held_psnr, t_trk, t_map, held_idx = [], [], [], [], [], [], [], [], []
        kfs, n_mapped, t_ba = [], 0, []
        dump_dir, dump_rec = None, []
        if a.dump:
            import cv2
            dump_dir = a.out_dir / "dump" / f"{scene}_{name}"
            (dump_dir / "frames").mkdir(parents=True, exist_ok=True)
            from experiments.run.replay_metrics import CVQTracker, LPIPSMeter, cvq_auc, final_map_metrics
            lp, cvq, cvq_pts = LPIPSMeter(), CVQTracker(K, dataset.height, dataset.width), []
        for i in range(n):
            vp = Camera.init_from_dataset(dataset, i, proj)
            vp.compute_grad_mask(cfg)
            rgb = vp.original_image.permute(1, 2, 0).contiguous().cuda()
            depth = torch.from_numpy(vp.depth).float().cuda()
            if i == 0:
                vp.update_RT(vp.R_gt, vp.T_gt)
                pipe.initialize(rgb=rgb, depth=depth, intrinsics=K, pose=w2c(vp))
                if name == "v3c_ba":
                    kfs.append({"i": 0, "rgb": rgb, "depth": depth, "pose": w2c(vp).detach().clone(), "fixed": True, "vp": vp, "fc": None})
            else:
                torch.cuda.synchronize(); t0 = time.perf_counter()
                track(pipe, vp, cams[-1])
                torch.cuda.synchronize(); t1 = time.perf_counter()
                pose = w2c(vp).detach()
                if a.map_gt:   # tracker estimate kept in vp (ATE); the map uses the ground-truth pose
                    pose = torch.eye(4, device="cuda"); pose[:3, :3], pose[:3, 3] = vp.R_gt, vp.T_gt
                if i % a.holdout_every == 0:
                    held_idx.append((i, pose.clone()))
                    held_psnr.append(float(pipe.eval_frame(rgb=rgb, depth=depth, pose=pose)["psnr"]))
                else:
                    m = pipe.process_frame(rgb=rgb, depth=depth, gt_pose=pose)
                    mapped_psnr.append(float(m["psnr"]))
                    if pcfg["training"].get("pose_refine"):  # the mapper refined this camera: hand it back to the tracker
                        P = pipe.current_pose.detach()
                        vp.update_RT(P[:3, :3].clone(), P[:3, 3].clone())
                    n_mapped += 1
                    if name == "v3c_ba" and n_mapped % a.ba_kf_every == 0:
                        tb0 = time.perf_counter()
                        kfs.append({"i": i, "rgb": rgb, "depth": depth, "pose": pose.clone(), "fixed": False, "vp": vp,
                                    "fc": pipe.frame_count})
                        win = [kfs[0]] + kfs[-a.ba_window:] if len(kfs) > a.ba_window else list(kfs)
                        window_ba(pipe, win, a.ba_iters)
                        refs = getattr(pipe, "_replay_pose_ref", {})
                        for k in win:   # hand the refined poses to the tracker, the replay reservoir and the trajectory
                            if k["fixed"]:
                                continue
                            k["vp"].update_RT(k["pose"][:3, :3].clone(), k["pose"][:3, 3].clone())
                            if k["fc"] in refs:
                                refs[k["fc"]].copy_(k["pose"])
                            if k["i"] < len(est):   # the current frame's entry is appended below from its camera
                                est[k["i"]] = np.linalg.inv(k["pose"].cpu().numpy())
                        torch.cuda.synchronize(); t_ba.append(time.perf_counter() - tb0)
                torch.cuda.synchronize(); t2 = time.perf_counter()
                t_trk.append(t1 - t0); t_map.append(t2 - t1)
            cams.append(vp)
            est.append(np.linalg.inv(w2c(vp).cpu().numpy()))
            gt_pose = np.eye(4); gt_pose[:3, :3] = vp.R_gt.cpu().numpy(); gt_pose[:3, 3] = vp.T_gt.cpu().numpy()
            gt.append(np.linalg.inv(gt_pose))
            if dump_dir is not None:  # replay-viewer dump; after the timers, eval_frame changes no state
                out = pipe.eval_frame(rgb=rgb, depth=depth, pose=w2c(vp).detach(), return_images=True)
                rec = {"i": i, "psnr": float(out["psnr"]), "ssim": float(out["ssim"]), "depth_rmse": float(out["depth_rmse_gt_valid"]),
                       "lpips": lp(out["images"]["rgb_prediction"], rgb), "held": bool(i > 0 and i % a.holdout_every == 0),
                       "n": int(pipe.gaussian_model.num_gaussians), "track_ms": 1000 * t_trk[-1] if t_trk else 0.0,
                       "map_ms": 1000 * t_map[-1] if t_map else 0.0, "c2w": est[-1].reshape(-1).tolist(), "gt_c2w": gt[-1].reshape(-1).tolist()}
                dump_rec.append(rec)
                # The map lives in the tracker's frame: a ground-truth pose is off by the raw tracking error (here ~8 cm / 1.3 deg,
                # ~12 px at 1 m), so CVQ and the final-map metrics use the estimated pose of every frame (MonoGS' own protocol).
                gt_w2c = w2c(vp).detach().float()
                if i > 0 and i % a.holdout_every == 0:
                    cvq.add_heldout(rgb, depth, gt_w2c)
                else:
                    cvq.add_source(depth, gt_w2c)
                if i > 0 and i % a.cvq_every == 0:
                    cvq_pts.append(cvq.checkpoint(pipe, i / (n - 1), i))
                if i % a.dump_every == 0:
                    for tag, img in (("gt", rgb), ("pred", out["images"]["rgb_prediction"])):
                        im = (torch.clamp(img.cpu(), 0, 1).numpy() * 255).astype(np.uint8)
                        im = cv2.resize(im, (320, 240), interpolation=cv2.INTER_AREA)
                        cv2.imwrite(str(dump_dir / "frames" / f"{tag}_{i:04d}.jpg"), im[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 82])
                if i % a.snap_every == 0 or i == n - 1:
                    write_ply(dump_dir / f"map_{i:04d}.ply", pipe.gaussian_model)
            vp.clean()
        final_psnr = []
        for i, pose in held_idx:  # final map on the held-out frames, MonoGS' psnr with its pixel mask
            gt_img, _, _ = dataset[i]
            gt_img = gt_img.cuda()
            gt_depth = torch.from_numpy(dataset[i][1]).float().cuda()
            out = pipe.eval_frame(rgb=gt_img.permute(1, 2, 0).contiguous(), depth=gt_depth, pose=pose, return_images=True)
            img = torch.clamp(out["images"]["rgb_prediction"].permute(2, 0, 1).cuda(), 0.0, 1.0)
            mask = gt_img > 0
            final_psnr.append(float(monogs_psnr(img[mask].unsqueeze(0), gt_img[mask].unsqueeze(0))))
        plot_dir = a.out_dir / "plots"; plot_dir.mkdir(exist_ok=True)
        ate_all = evaluate_evo(gt, est, str(plot_dir), f"{scene}_{name}_all")
        ate_5 = evaluate_evo(gt[::5], est[::5], str(plot_dir), f"{scene}_{name}_every5")
        res = {"scene": scene, "cond": name + ("_mapgt" if a.map_gt else ""), "seed": a.seed, "n_frames": n, "track_iters": track_iters,
               "ba_ms_per_frame": (1000 * sum(t_ba) / max(1, n - 1)) if t_ba else 0.0,
               "ate_all_m": float(ate_all), "ate_every5_m": float(ate_5),
               "mapped_psnr": float(np.mean(mapped_psnr)), "heldout_psnr": float(np.mean(held_psnr)),
               "heldout_final_psnr": float(np.mean(final_psnr)),
               "track_ms": 1000 * float(np.mean(t_trk)), "map_ms": 1000 * float(np.mean(t_map)),
               "N_final": int(pipe.gaussian_model.num_gaussians), "n_heldout": len(held_psnr)}
        target.write_text(json.dumps(res, indent=1))
        if dump_dir is not None:
            K_ = [float(dataset.fx), float(dataset.fy), float(dataset.cx), float(dataset.cy), int(dataset.width), int(dataset.height)]
            (dump_dir / "trajectory.json").write_text(json.dumps({"scene": scene, "cond": name, "K": K_, "thumb": [320, 240],
                                                                  "holdout_every": a.holdout_every, "frames": dump_rec, "eval_poses": "estimated", "final_map": final_map_metrics(cvq, pipe, lp),
                                                                  "cvq": cvq_pts, "cvq_auc": cvq_auc(cvq_pts),
                                                                  "cuc20_last": next((c["cuc"] for c in reversed(cvq_pts) if c["cuc"] is not None), None)}))
        print("DONE", json.dumps(res), flush=True)
        del pipe; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
