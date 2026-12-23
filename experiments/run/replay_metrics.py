"""Extra per-frame and regional metrics for the replay dumps (run_monogs_hybrid.py / run_retention.py --dump).

* LPIPSMeter: LPIPS with the AlexNet backbone (the usual choice; the ELiGSiR paper does not state which one it uses).
* CVQTracker: Causal Visible Quality, Causal Usable Coverage (CUC@Q) and CVQ-AUC as defined in the ELiGSiR paper
  (Sec. V-B, "Regional quality"), re-implemented from that text:
    - the scene is partitioned into fixed 0.5 m world-space cells;
    - held-out frames give each cell a fixed set of reference samples (pixel, reference depth, ground-truth pose);
    - a cell is *eligible* once its surface was seen from >= 2 distinct source (mapped) views, and *measurable* when it has
      >= 300 reference samples from >= 2 held-out views released so far; M(t) = eligible and measurable cells;
    - cell PSNR q_c = -10 log10(max(MSE_c, 1e-12)) on RGB in [0, 1]; CVQ(t) = mean q_c over M(t);
      CUC@Q(t) = fraction of M(t) with q_c >= Q (Q = 20 dB); CVQ-AUC integrates CVQ over progress p = released / total frames.
  Choices the paper text leaves open (ours): reference samples are every `stride`-th pixel with valid depth; evaluation
  checkpoints are every `cvq_every` frames (the paper renders every 100 optimizer updates); at a checkpoint every held-out
  frame released so far is re-rendered with the current map from its ground-truth pose; p_min / p_max are the first and
  last checkpoint at which M(t) is non-empty.
"""
import numpy as np
import torch


class LPIPSMeter:
    def __init__(self, device="cuda"):
        self.device = device
        try:
            import lpips
            self.net = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
            for p in self.net.parameters():
                p.requires_grad_(False)
        except Exception as e:  # missing package or weights: report NaN instead of failing the run
            print("[replay_metrics] LPIPS unavailable:", e, flush=True)
            self.net = None

    @torch.no_grad()
    def __call__(self, pred_hwc, gt_hwc):
        if self.net is None:
            return float("nan")
        f = lambda x: x.permute(2, 0, 1)[None].to(self.device).float().clamp(0, 1) * 2 - 1
        return float(self.net(f(pred_hwc), f(gt_hwc)).item())


class CVQTracker:
    def __init__(self, K, H, W, cell=0.5, stride=4, min_views=2, min_samples=300, Q=20.0, device="cuda"):
        self.K = [float(K[0][0]), float(K[1][1]), float(K[0][2]), float(K[1][2])]
        self.H, self.W, self.cell, self.stride = int(H), int(W), float(cell), int(stride)
        self.min_views, self.min_samples, self.Q, self.device = int(min_views), int(min_samples), float(Q), device
        ys, xs = torch.meshgrid(torch.arange(0, self.H, self.stride), torch.arange(0, self.W, self.stride), indexing="ij")
        self.xs, self.ys = xs.reshape(-1).float().to(device), ys.reshape(-1).float().to(device)
        self.src_views = {}        # cell key -> number of distinct source views that saw it
        self.cell_id = {}          # cell key -> compact id (cells that hold reference samples)
        self.ref_samples = []      # per compact id: number of reference samples
        self.ref_views = []        # per compact id: number of held-out views contributing
        self.cell_key = []         # per compact id: key
        self.held = []             # dicts with the stored reference frame and its sample -> cell mapping

    def _keys(self, depth, w2c):
        """Cell keys (int64) of the back-projected, strided, valid-depth pixels; also the flat sample indices."""
        d = depth[::self.stride, ::self.stride].reshape(-1).float()
        valid = torch.isfinite(d) & (d > 0)
        z = d[valid]
        fx, fy, cx, cy = self.K
        cam = torch.stack([(self.xs[valid] - cx) / fx * z, (self.ys[valid] - cy) / fy 
                           * z, z, torch.ones_like(z)])
        world = (torch.linalg.inv(w2c.float().to(self.device)) @ cam)[:3].T
        ijk = torch.floor(world / self.cell).long() + 512
        return (ijk[:, 0] << 20) + (ijk[:, 1] << 10) + ijk[:, 2], valid.nonzero().squeeze(-1)

    def add_source(self, depth, w2c):
        """A frame used for mapping: its cells gain one distinct source view."""
        keys, _ = self._keys(depth.to(self.device), w2c)
        for k in torch.unique(keys).tolist():
            self.src_views[k] = self.src_views.get(k, 0) + 1

    def add_heldout(self, rgb, depth, w2c):
        """A held-out frame (released now): stores it and registers its reference samples."""
        depth = depth.to(self.device)
        keys, sidx = self._keys(depth, w2c)
        uk, inv, cnt = torch.unique(keys, return_inverse=True, return_counts=True)
        ids = []
        for k, c in zip(uk.tolist(), cnt.tolist()):
            i = self.cell_id.get(k)
            if i is None:
                i = len(self.cell_key); self.cell_id[k] = i
                self.cell_key.append(k); self.ref_samples.append(0); self.ref_views.append(0)
            self.ref_samples[i] += c; self.ref_views[i] += 1; ids.append(i)
        ids = torch.tensor(ids, device=self.device)[inv]            # compact id per valid sample
        rgb_u8 = (rgb.detach().clamp(0, 1) * 255).round().to(torch.uint8).to(self.device)
        self.held.append({"rgb": rgb_u8, "depth": depth.float(), "w2c": w2c.float().to(self.device), "sidx": sidx, "ids": ids})

    @torch.no_grad()
    def checkpoint(self, pipe, progress, frame):
        """Re-render every released held-out frame with the current map and evaluate the measurable cells."""
        n = len(self.cell_key)
        if not self.held or n == 0:
            return {"frame": frame, "p": progress, "cells": 0, "cvq": None, "cuc": None}
        sq = torch.zeros(n, device=self.device)
        for h in self.held:
            out = pipe.eval_frame(rgb=h["rgb"].float() / 255.0, depth=h["depth"], pose=h["w2c"], return_images=True)
            pred = out["images"]["rgb_prediction"].to(self.device).float().clamp(0, 1)
            err = ((pred - h["rgb"].float() / 255.0) ** 2).mean(-1)[::self.stride, ::self.stride].reshape(-1)
            sq.index_add_(0, h["ids"], err[h["sidx"]])
        ns = torch.tensor(self.ref_samples, device=self.device, dtype=torch.float32)
        nv = torch.tensor(self.ref_views, device=self.device)
        src = torch.tensor([self.src_views.get(k, 0) for k in self.cell_key], device=self.device)
        m = (ns >= self.min_samples) & (nv >= 2) & (src >= self.min_views)       # M(t)
        if not bool(m.any()):
            return {"frame": frame, "p": progress, "cells": 0, "cvq": None, "cuc": None}
        q = -10.0 * torch.log10((sq[m] / ns[m]).clamp_min(1e-12))
        return {"frame": frame, "p": progress, "cells": int(m.sum()), "cvq": float(q.mean()), "cuc": float((q >= self.Q).float().mean())}


def final_map_metrics(tracker, pipe, lpips_meter):
    """Final map on every held-out frame, rendered from its ground-truth pose (the 'final-map reconstruction' protocol):
    mean masked PSNR, SSIM, depth RMSE and LPIPS."""
    rows = []
    with torch.no_grad():
        for h in tracker.held:
            rgb = h["rgb"].float() / 255.0
            out = pipe.eval_frame(rgb=rgb, depth=h["depth"], pose=h["w2c"], return_images=True)
            rows.append([float(out["psnr"]), float(out["ssim"]), float(out["depth_rmse_gt_valid"]),
                         lpips_meter(out["images"]["rgb_prediction"], rgb)])
    a = np.array(rows, dtype=float)
    return {"n": len(rows), **{k: float(np.nanmean(a[:, i])) for i, k in enumerate(["psnr", "ssim", "depth_rmse", "lpips"])}}


def cvq_auc(points):
    """Trapezoidal mean of CVQ over progress between the first and last checkpoint with a defined CVQ."""
    pts = [(c["p"], c["cvq"]) for c in points if c["cvq"] is not None]
    if len(pts) < 2:
        return None
    p, v = np.array(pts).T
    return float(np.sum((p[1:] - p[:-1]) * (v[1:] + v[:-1]) / 2) / (p[-1] - p[0]))
