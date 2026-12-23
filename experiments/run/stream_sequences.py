"""Lazy (streamed) frame sequences for long runs.

load_benchmark_sequence() puts every frame on the GPU up front. That is fine for the 100-150 frame windows
used so far but not for full sequences: Replica (NICE-SLAM) is 2000 frames at 1200x680 (~26 GB as fp32) and
long TUM sequences are 2500+ frames. LazySequence reads one frame from disk when it is indexed and returns
GPU tensors, so memory no longer grows with sequence length (on a 6 GB laptop and on a rented GPU alike).

Per-frame processing is identical to load_benchmark_sequence (checked by test_equivalence below):
  - tum_*        : same TUM reader, depth hygiene, resize and W2C conversion.
  - replicanice_*: NICE-SLAM Replica (datasets/Replica_nice/<scene>/results/frame*.jpg, depth*.png, traj.txt
                   with C2W rows); depth scale 6553.5, fx=fy=600, cx=599.5, cy=339.5 at 1200x680; pose = inv(C2W).
"""
import sys
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

REPLICA_NICE = ROOT / "datasets" / "Replica_nice"
TUM_EXTRA = {  # sequences not in load_benchmark_sequence's scene map
    "tum_fr3_long_office": ("datasets/TUM/rgbd_dataset_freiburg3_long_office_household", "freiburg3"),
    # full 1362-frame sequence; datasets/TUM/rgbd_dataset_freiburg1_room is a 250-frame subsampled copy used by the
    # frozen test protocol (tum_fr1_room) and must stay as it is
    "tum_fr1_room_full": ("datasets/TUM/rgbd_dataset_freiburg1_room_full", "freiburg1"),
}


class LazySequence:
    """List-like sequence of frames; frames are loaded on access. Supports len(), [int] and [slice]."""

    def __init__(self, loaders: List[Callable[[], Dict]]):
        self._loaders = loaders

    def __len__(self):
        return len(self._loaders)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return LazySequence(self._loaders[i])
        return self._loaders[i]()


def _tum_frame(dataset, i, H, W, dev):
    """Exactly the per-frame body of load_benchmark_sequence's TUM branch."""
    import cv2
    item = dataset[i]
    rgb = item["rgb"].unsqueeze(0).permute(0, 3, 1, 2)
    d_raw = item["depth"].squeeze().numpy()
    try:
        _rgx = cv2.Sobel(d_raw.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
        _rgy = cv2.Sobel(d_raw.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
        raw_invalid = float(1.0 - (((d_raw >= 0.4) & (d_raw <= 4.0))).mean())
        raw_holes = float(((d_raw == 0) | ~np.isfinite(d_raw)).mean())
        raw_edge = float((np.sqrt(_rgx * _rgx + _rgy * _rgy) > 0.20).mean())
    except Exception:
        raw_invalid, raw_holes, raw_edge = 0.3, 0.25, 0.05
    valid_raw = (d_raw >= 0.4) & (d_raw <= 4.0)
    near_valid = cv2.dilate(valid_raw.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    small_holes = ((d_raw == 0) | (d_raw < 0.4)) & near_valid
    if np.any(small_holes):
        d_filled = cv2.inpaint(d_raw.astype(np.float32), small_holes.astype(np.uint8), inpaintRadius=4, flags=cv2.INPAINT_TELEA)
    else:
        d_filled = d_raw
    valid_range = (d_filled >= 0.4) & (d_filled <= 4.0)
    sobelx = cv2.Sobel(d_filled, cv2.CV_32F, 1, 0, ksize=3)
    sobely = cv2.Sobel(d_filled, cv2.CV_32F, 0, 1, ksize=3)
    edge_mask = np.sqrt(sobelx ** 2 + sobely ** 2) > 0.20
    edge_dilated = cv2.dilate(edge_mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))) > 0
    d_clean = d_filled.copy()
    d_clean[~(valid_range & (~edge_dilated))] = 0.0
    depth = torch.from_numpy(d_clean).unsqueeze(0).unsqueeze(0)
    rgb_scaled = torch.nn.functional.interpolate(rgb, size=(H, W), mode="bilinear", align_corners=False).squeeze(0).permute(1, 2, 0)
    depth_scaled = torch.nn.functional.interpolate(depth, size=(H, W), mode="nearest").squeeze(0).squeeze(0)
    return {"frame_id": i, "rgb": rgb_scaled.to(dev), "depth": depth_scaled.to(dev),
            "pose": torch.inverse(item["pose"]).to(dev),
            "raw_invalid": raw_invalid, "raw_holes": raw_holes, "raw_edge": raw_edge}


def _tum(scene, n_frames, H, W, dev):
    from datasets.tum_dataset import TUMDataset
    from src.utility import closed_loop_runtime as clr
    import inspect
    src = inspect.getsource(clr.load_benchmark_sequence)
    if scene in TUM_EXTRA:
        rel, cam = TUM_EXTRA[scene]
    else:  # reuse the scene map of load_benchmark_sequence so names stay identical
        import ast
        node = next(n for n in ast.walk(ast.parse(src.strip())) if isinstance(n, ast.Assign)
                    and getattr(n.targets[0], "id", "") == "scene_map")
        rel, cam = ast.literal_eval(node.value)[scene]
    ds = TUMDataset(str(ROOT / rel), max_frames=n_frames, camera=cam)
    sx, sy = W / 640.0, H / 480.0
    K = torch.tensor([[ds.fx * sx, 0.0, ds.cx * sx], [0.0, ds.fy * sy, ds.cy * sy], [0.0, 0.0, 1.0]], dtype=torch.float32, device=dev)
    n = min(n_frames, len(ds))
    return LazySequence([lambda i=i: _tum_frame(ds, i, H, W, dev) for i in range(n)]), K


def _replica_nice(scene, n_frames, H, W, dev):
    import cv2
    if scene.startswith("replicahalf_"):
        # half-resolution copy (experiments/make/make_replica_half.py), identical input to the external systems
        d = ROOT / "datasets" / "Replica_nice_half" / scene.replace("replicahalf_", "")
        native_w, native_h = 600.0, 340.0
    else:
        d = REPLICA_NICE / scene.replace("replicanice_", "")
        if not d.exists():  # the NICE-SLAM zip unpacks into a top-level Replica/ folder
            d = REPLICA_NICE / "Replica" / scene.replace("replicanice_", "")
        native_w, native_h = 1200.0, 680.0
    if not (d / "traj.txt").exists():
        raise FileNotFoundError(f"{d}/traj.txt not found (scripts/fetch/download_replica.sh datasets/Replica_nice)")
    c2w = np.loadtxt(d / "traj.txt").reshape(-1, 4, 4)
    rgbs = sorted((d / "results").glob("frame*.jpg"))
    depths = sorted((d / "results").glob("depth*.png"))
    n = min(n_frames, len(rgbs), len(depths), len(c2w))
    sx, sy = W / native_w, H / native_h
    kx, ky = W / 1200.0, H / 680.0   # intrinsics are those of the 1200x680 camera for both copies
    K = torch.tensor([[600.0 * kx, 0.0, 599.5 * kx], [0.0, 600.0 * ky, 339.5 * ky], [0.0, 0.0, 1.0]], dtype=torch.float32, device=dev)

    def load(i):
        bgr, dep = cv2.imread(str(rgbs[i])), cv2.imread(str(depths[i]), cv2.IMREAD_UNCHANGED)
        if bgr is None or dep is None:
            raise FileNotFoundError(f"cannot read frame {i} of {d}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = torch.from_numpy(rgb).float().div_(255.0).permute(2, 0, 1).unsqueeze(0)
        depth = torch.from_numpy(dep.astype(np.float32) / 6553.5)
        rgb = torch.nn.functional.interpolate(rgb, size=(H, W), mode="bilinear", align_corners=False).squeeze(0).permute(1, 2, 0)
        depth = torch.nn.functional.interpolate(depth[None, None], size=(H, W), mode="nearest")[0, 0]
        w2c = torch.from_numpy(np.linalg.inv(c2w[i])).float()
        return {"frame_id": i, "rgb": rgb.to(dev), "depth": depth.to(dev), "pose": w2c.to(dev)}

    return LazySequence([lambda i=i: load(i) for i in range(n)]), K


def load_sequence(scene_name, n_frames, H, W, device="cuda", lazy=True):
    """Drop-in for load_benchmark_sequence; lazy for tum_* and replicanice_*, eager otherwise."""
    dev = torch.device(device if torch.cuda.is_available() and device == "cuda" else "cpu")
    if scene_name.startswith("replicanice_") or scene_name.startswith("replicahalf_"):
        return _replica_nice(scene_name, n_frames, H, W, dev)
    if scene_name.startswith("tum_") and (lazy or scene_name in TUM_EXTRA):
        return _tum(scene_name, n_frames, H, W, dev)
    from src.utility.closed_loop_runtime import load_benchmark_sequence
    return load_benchmark_sequence(scene_name=scene_name, n_frames=n_frames, H=H, W=W, device=device)


def test_equivalence(scene="tum_fr1_desk", n=12, H=240, W=320):
    from src.utility.closed_loop_runtime import load_benchmark_sequence
    eager, K1 = load_benchmark_sequence(scene_name=scene, n_frames=n, H=H, W=W, device="cuda")
    lazy, K2 = load_sequence(scene, n, H, W)
    assert len(eager) == len(lazy) and torch.equal(K1, K2)
    for i in range(len(eager)):
        a, b = eager[i], lazy[i]
        for k in ("rgb", "depth", "pose"):
            assert torch.equal(a[k], b[k]), (i, k)
    print(f"OK: lazy == eager for {scene}, {len(eager)} frames")


if __name__ == "__main__":
    test_equivalence()
