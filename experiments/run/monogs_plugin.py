"""Our mapper as a plug-in rendering map inside MonoGS (docs/a, P5: MappingBackend with on_poses_updated).

MonoGS runs unchanged (its tracking, keyframe management and windowed map+pose optimization provide the poses). In the
frontend process, after each frame is tracked, the frame and its estimated pose are handed to our v3c mapper; when the
MonoGS backend refines keyframe poses (sync_backend), the refined poses are written into our replay reservoir. Every
`holdout_every`-th frame is never mapped by us and is used for evaluation at the end, rendered from MonoGS's final pose
of that frame (the same frames MonoGS itself evaluates, minus its keyframes).

Enabled in the patched MonoGS frontend with MONOGS_A3DGS=1; results go to $MONOGS_A3DGS_OUT/<scene>.json.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _w2c(cam):
    m = torch.eye(4, device="cuda")
    m[:3, :3], m[:3, 3] = cam.R, cam.T
    return m


class A3DGSPlugin:
    def __init__(self, H, W, fx, fy, cx, cy, scene, holdout_every=5, t_rel=1.0, seed=42):
        import experiments.run.run_vgg as vgg   # installs the time-target wrapper
        from src.core.pipeline import OnlineReconstructionPipeline
        from src.control import gpu_profile as gp
        from src.evaluation.reproducibility import set_seed
        set_seed(seed)
        self.scene, self.holdout_every = scene, holdout_every
        self.K = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float32, device="cuda")
        entry = gp.load_profile("auto", H, W)
        T = t_rel * entry["ref_ms"]
        K0, V0 = gp.choose_kv(entry, T)
        tt = {"T_rel": t_rel, "ref_ms": entry["ref_ms"], "n_init": K0, "n_min": 1, "n_max": max(2 * K0, 4),
              "adapt_views": True, "adapt_growth": True, "v_min": 1}
        _, cfg = vgg.config_for("tts", seed, 15.0, "cuda", {}, tt)
        cfg["training"]["replay"] = {"every": 1, "size": 32, "stride": 2, "joint": V0, "batched": True, "first_step_joint": True}
        cfg["training"]["visible_subset"] = True
        cfg["training"]["adam_masked"] = True
        cfg["rendering"]["frustum_cull"] = True
        cfg["rendering"]["native_quats"] = True
        cfg["densification"]["prune_mode"] = "in_view"
        # shares the GPU with MonoGS's two processes: cap the map (rooms reach ~1M standalone) and no per-process fraction
        cfg["gaussian"]["max_gaussians"] = int(os.environ.get("A3DGS_MAX_GAUSSIANS", 1000000))
        cfg.setdefault("system", {})["max_vram_fraction"] = None
        vgg.STATES.clear(); vgg.TT_STATES.clear()
        self.pipe = OnlineReconstructionPipeline(config=cfg, device="cuda")
        self.frame_of = {}          # MonoGS frame index -> our pipeline frame_count (mapped frames)
        self.held = {}              # MonoGS frame index -> (rgb, depth) of held-out frames
        self.t_map, self.n_updates, self.initialized = [], 0, False

    @staticmethod
    def _rgbd(cam):
        rgb = cam.original_image.permute(1, 2, 0).contiguous().cuda()
        depth = torch.from_numpy(cam.depth).float().cuda()
        return rgb, depth

    def on_frame(self, idx, cam):
        """Called after MonoGS has tracked frame idx (cam.R, cam.T are its estimate)."""
        rgb, depth = self._rgbd(cam)
        if not self.initialized:
            self.pipe.initialize(rgb=rgb, depth=depth, intrinsics=self.K, pose=_w2c(cam).detach())
            self.initialized = True
            return
        if idx > 0 and idx % self.holdout_every == 0:
            # kept in host memory: ~400 held-out frames would otherwise hold ~1.3 GB of the GPU shared with MonoGS
            self.held[idx] = (rgb.cpu(), depth.cpu())
            return
        torch.cuda.synchronize(); t0 = time.perf_counter()
        self.pipe.process_frame(rgb=rgb, depth=depth, gt_pose=_w2c(cam).detach())
        torch.cuda.synchronize(); self.t_map.append(time.perf_counter() - t0)
        self.frame_of[idx] = self.pipe.frame_count
        self.peak_mb = max(getattr(self, "peak_mb", 0.0), torch.cuda.max_memory_allocated() / 2 ** 20)
        if len(self.t_map) % 20 == 0:
            # the GPU is shared with MonoGS's backend (~3.5 GB late in a run): hand cached-but-unused blocks back
            # (~0.4 GB at frame 1400) so a late allocation in our optimizer does not OOM the frontend
            torch.cuda.empty_cache()
        if idx % 100 == 1:   # progress line: the launcher's watchdog and post-mortems of OOMs/hangs read it
            free, total = torch.cuda.mem_get_info()
            print(f"A3DGS_PROGRESS frame={idx} N={int(self.pipe.gaussian_model.num_gaussians)} "
                  f"alloc_mb={torch.cuda.memory_allocated() / 2 ** 20:.0f} peak_mb={self.peak_mb:.0f} "
                  f"gpu_free_mb={free / 2 ** 20:.0f}/{total / 2 ** 20:.0f} "
                  f"map_ms={1000 * float(np.mean(self.t_map[-100:])):.1f}", flush=True)

    def on_poses_updated(self, cameras, kf_indices):
        """MonoGS refined keyframe poses: overwrite the poses of the corresponding stored replay frames."""
        if self.pipe is None:
            return
        refs = getattr(self.pipe, "_replay_pose_ref", {})
        with torch.no_grad():
            for k in kf_indices:
                fc = self.frame_of.get(k)
                if fc is not None and fc in refs and k in cameras:
                    refs[fc].copy_(_w2c(cameras[k]))
                    self.n_updates += 1

    def finalize(self, cameras, out_dir, extra=None, kf_indices=None):
        """Never raises (a failure here must not cost MonoGS's own evaluation of a 1-2 h run); always frees our GPU
        memory before MonoGS's eval_rendering / color refinement run in this and the backend process."""
        try:
            return self._finalize(cameras, out_dir, extra, kf_indices)
        except Exception as e:   # noqa: BLE001
            import traceback
            traceback.print_exc()
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            (Path(out_dir) / f"{self.scene}.error.txt").write_text(traceback.format_exc())
            print("A3DGS_PLUGIN_FAILED", repr(e), flush=True)
            return None
        finally:
            self.release()

    def release(self):
        """Drop the map, optimizer state and replay reservoir from the GPU."""
        self.pipe, self.held = None, {}
        import gc
        gc.collect()
        torch.cuda.empty_cache()

    def _finalize(self, cameras, out_dir, extra=None, kf_indices=None):
        """Our metric on all held-out frames, plus MonoGS's own metric (utils/eval_utils.eval_rendering) on MonoGS's
        evaluation frames: every 5th frame that is not a MonoGS keyframe, render clamped to [0,1], PSNR over the
        pixels/channels with gt > 0. Both maps are then scored by the same function on the same frames."""
        psnrs, monogs_style, ms_frames = [], [], []
        kf = set(kf_indices or [])
        with torch.no_grad():
            for idx, (rgb, depth) in sorted(self.held.items()):
                if idx in cameras:
                    out = self.pipe.eval_frame(rgb=rgb.cuda(), depth=depth.cuda(), pose=_w2c(cameras[idx]).detach(),
                                               return_images=True)
                    psnrs.append(float(out["psnr"]))
                    if idx not in kf:
                        # eval_frame returns images on the CPU; keep both operands on the same device
                        img = torch.clamp(out["images"]["rgb_prediction"], 0.0, 1.0).permute(2, 0, 1).cpu()
                        gt = rgb.cpu().permute(2, 0, 1)
                        m = gt > 0
                        mse = ((img[m] - gt[m]) ** 2).mean()
                        monogs_style.append(float(20 * torch.log10(1.0 / torch.sqrt(mse))))
                        ms_frames.append(idx)
        res = {"scene": self.scene, "n_heldout": len(psnrs), "heldout_final_psnr": float(np.mean(psnrs)) if psnrs else None,
               "monogs_metric_psnr": float(np.mean(monogs_style)) if monogs_style else None,
               "monogs_metric_n_frames": len(ms_frames),
               "map_ms_per_mapped_frame": 1000 * float(np.mean(self.t_map)) if self.t_map else None,
               "map_s_total": float(np.sum(self.t_map)), "n_mapped": len(self.t_map),
               "N_final": int(self.pipe.gaussian_model.num_gaussians), "kf_pose_updates": self.n_updates,
               "peak_vram_mb_frontend": getattr(self, "peak_mb", None), **(extra or {})}
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / f"{self.scene}.json").write_text(json.dumps(res, indent=1))
        print("A3DGS_PLUGIN", json.dumps(res), flush=True)
        return res
