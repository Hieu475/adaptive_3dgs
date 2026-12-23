#!/usr/bin/env python3
"""Check the replicanice_* loader (experiments/run/stream_sequences.py) against the local sparse Replica copy.

datasets/Replica/<scene> holds 100 frames sampled from the same 2000-frame NICE-SLAM sequence (meta.json lists
their frame ids) with images, depth.npy, extrinsics.npy (world-to-camera) and intrinsics.npy. For each of those
frames the NICE-SLAM loader must give the same pose, intrinsics, image and depth (up to resize/compression).

    python experiments/checks/check_replica_nice_loader.py [--scenes room0 office2]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from experiments.run.stream_sequences import load_sequence  # noqa: E402


def check(scene):
    loc = ROOT / "datasets" / "Replica" / scene
    ids = [int(f.split("_")[1]) for f in json.loads((loc / "meta.json").read_text())["frame_ids"]]
    ext = np.load(loc / "extrinsics.npy")
    if ids == list(range(len(ids))):
        # some local copies (room1, room2, office2) renumber their 120 frames 0..119 although they are sampled
        # every ~16.7 frames of the NICE sequence: recover the source index by the nearest identical pose
        d = ROOT / "datasets" / "Replica_nice" / "Replica" / scene
        if not d.exists():
            d = ROOT / "datasets" / "Replica_nice" / scene
        w2c = np.linalg.inv(np.loadtxt(d / "traj.txt").reshape(-1, 4, 4))
        ids = [int(np.abs(w2c - e).reshape(len(w2c), -1).max(1).argmin()) for e in ext]
        print(f"{scene}: local frame ids are renumbered; matched to NICE frames {ids[:4]} ... {ids[-1]}")
    intr = np.load(loc / "intrinsics.npy")
    depth_loc = np.load(loc / "depth.npy", mmap_mode="r")
    imgs = sorted((loc / "images").glob("*.jpg"))
    seq, K = load_sequence(f"replicanice_{scene}", max(ids) + 1, 680, 1200)
    Kn = K.cpu().numpy()
    print(f"{scene}: {len(seq)} NICE frames; local copy {len(ids)} frames; K diff {np.abs(Kn - intr[0]).max():.2e}")
    import cv2
    rot, trans, dmed, dvalid, rgbd = [], [], [], [], []
    for j in range(0, len(ids), 10):
        f = seq[ids[j]]
        P = f["pose"].cpu().numpy()
        rot.append(np.abs(P[:3, :3] - ext[j][:3, :3]).max())
        trans.append(np.abs(P[:3, 3] - ext[j][:3, 3]).max())
        dn = f["depth"].cpu().numpy()
        dl = np.asarray(depth_loc[j], dtype=np.float32)
        m = (dl > 0) & (dn > 0)
        dmed.append(float(np.median(np.abs(dn[m] - dl[m]))) if m.any() else float("nan"))
        dvalid.append(float(m.mean()))
        rl = cv2.cvtColor(cv2.imread(str(imgs[j])), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgbd.append(float(np.abs(f["rgb"].cpu().numpy() - rl).mean()))
    print(f"  pose: max |R diff| {max(rot):.2e}, max |t diff| {max(trans):.2e} m")
    print(f"  depth: median |diff| {np.nanmax(dmed):.4f} m (worst frame), valid overlap {min(dvalid):.2f}")
    print(f"  rgb: mean |diff| {max(rgbd):.4f} (0..1 scale, jpeg re-encoding gives ~0.01)")
    ok = max(rot) < 1e-3 and max(trans) < 1e-3 and np.nanmax(dmed) < 0.01 and max(rgbd) < 0.03
    print("  OK" if ok else "  MISMATCH")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", default=["room0", "office2"])
    a = ap.parse_args()
    res = [check(s) for s in a.scenes]
    sys.exit(0 if all(res) else 1)


if __name__ == "__main__":
    main()
