#!/usr/bin/env python3
"""Half-resolution copy of the NICE-SLAM Replica sequences (1200x680 -> 600x340) for same-input comparisons
with external systems (MonoGS reads frame*.jpg / depth*.png / traj.txt from disk).

RGB: area-average 2x2 (cv2.INTER_AREA, = bilinear at an exact factor of 2), saved as JPEG quality 100.
Depth: nearest (every second pixel, as torch 'nearest' in our loader), saved as 16-bit PNG (same scale 6553.5).
Intrinsics for 600x340: fx=fy=300, cx=299.75, cy=169.75.

    python experiments/make/make_replica_half.py [--scenes room0 office0 ...]
"""
import argparse
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent.parent
SRC = ROOT / "datasets" / "Replica_nice" / "Replica"
DST = ROOT / "datasets" / "Replica_nice_half"


def one(args):
    src, dst = args
    if src.name.startswith("frame"):
        im = cv2.imread(str(src))
        cv2.imwrite(str(dst), cv2.resize(im, (600, 340), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 100])
    else:
        d = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
        cv2.imwrite(str(dst), d[::2, ::2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", default=["room0", "room1", "room2", "office0", "office1", "office2", "office3", "office4"])
    a = ap.parse_args()
    for sc in a.scenes:
        out = DST / sc / "results"; out.mkdir(parents=True, exist_ok=True)
        shutil.copy(SRC / sc / "traj.txt", DST / sc / "traj.txt")
        jobs = [(f, out / f.name) for f in sorted((SRC / sc / "results").iterdir()) if not (out / f.name).exists()]
        with ProcessPoolExecutor(8) as ex:
            list(ex.map(one, jobs, chunksize=64))
        print(sc, len(list(out.iterdir())), "files", flush=True)


if __name__ == "__main__":
    main()
