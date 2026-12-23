"""Our v3c mapper as a passive rendering map inside SplaTAM (docs/a, P5), same idea as monogs_plugin.py.

SplaTAM runs unchanged (its tracker renders from its own isotropic map and provides the poses; its own mapping keeps
running). After each frame is tracked, the frame and its estimated pose go to our mapper; every `holdout_every`-th
frame is tracked but never mapped by either map (protocol mode (a)). At the end both maps are scored on the held-out
frames at SplaTAM's own estimated poses with SplaTAM protocol's formulas (valid-depth PSNR and gt>0 PSNR), so the two
numbers in `protocol_a3dgs.json` are directly comparable.

Enabled in scripts/splatam_protocol.py with A3DGS_PLUGIN=1.
"""
import json
import time

import numpy as np
import torch

from experiments.run.monogs_plugin import A3DGSPlugin, _w2c  # noqa: F401  (shared setup: v3c config, auto (K, V))


class SplaTAMPlugin(A3DGSPlugin):
    def __init__(self, H, W, intrinsics, scene, holdout_every=5, t_rel=1.0, seed=42):
        K = intrinsics.detach().cpu().numpy() if torch.is_tensor(intrinsics) else np.asarray(intrinsics)
        super().__init__(H, W, float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]), scene,
                         holdout_every=holdout_every, t_rel=t_rel, seed=seed)

    def on_frame_raw(self, idx, rgb, depth, w2c):
        """rgb: HxWx3 in [0,1], depth: HxW in metres, w2c: 4x4 estimate of the pose of frame idx (cuda tensors)."""
        rgb, depth, w2c = rgb.contiguous().float(), depth.contiguous().float(), w2c.detach().float()
        if not self.initialized:
            self.pipe.initialize(rgb=rgb, depth=depth, intrinsics=self.K, pose=w2c)
            self.initialized = True
            return
        if idx > 0 and idx % self.holdout_every == 0:
            self.held[idx] = (rgb.cpu(), depth.cpu())
            return
        torch.cuda.synchronize(); t0 = time.perf_counter()
        self.pipe.process_frame(rgb=rgb, depth=depth, gt_pose=w2c)
        torch.cuda.synchronize(); self.t_map.append(time.perf_counter() - t0)
        self.frame_of[idx] = self.pipe.frame_count
        self.peak_mb = max(getattr(self, "peak_mb", 0.0), torch.cuda.max_memory_allocated() / 2 ** 20)

    def evaluate(self, est_w2c):
        """est_w2c: list of 4x4 estimated poses indexed by frame. Returns SplaTAM-protocol PSNRs of our map."""
        ps_valid, ps_all = [], []
        with torch.no_grad():
            for idx, (rgb, depth) in sorted(self.held.items()):
                out = self.pipe.eval_frame(rgb=rgb.cuda(), depth=depth.cuda(), pose=est_w2c[idx].detach(),
                                           return_images=True)
                im = torch.clamp(out["images"]["rgb_prediction"], 0.0, 1.0)       # HxWx3, cpu
                vm = (depth > 0).unsqueeze(-1).float()
                mse = lambda a, b: ((a - b) ** 2).mean()                           # noqa: E731
                ps_valid.append(float(-10 * torch.log10(mse(im * vm, rgb * vm))))
                gm = rgb > 0
                ps_all.append(float(-10 * torch.log10(mse(im[gm], rgb[gm]))))
        return {"ours_heldout_psnr_validdepth": float(np.mean(ps_valid)), "ours_heldout_psnr_gt": float(np.mean(ps_all)),
                "n_heldout": len(ps_valid), "ours_map_ms_per_mapped_frame": 1000 * float(np.mean(self.t_map)),
                "ours_map_s_total": float(np.sum(self.t_map)), "ours_n_mapped": len(self.t_map),
                "ours_N_final": int(self.pipe.gaussian_model.num_gaussians),
                "ours_peak_vram_mb": getattr(self, "peak_mb", None)}
