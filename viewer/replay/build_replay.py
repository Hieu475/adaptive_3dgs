#!/usr/bin/env python3
"""Package a --dump run of run_monogs_hybrid.py for the replay viewer.

    python viewer/replay/build_replay.py results/baselines/monogs_replay/dump/fr1_desk_k3_jr3b
    python -m http.server 8800 --directory viewer/replay     # then open http://127.0.0.1:8800
    # optional: --sog path/to/splat-transform   (npm i @playcanvas/splat-transform) converts the snapshots to .sog

Copies trajectory.json, frames/ and the map_*.ply snapshots into viewer/replay/data/<run>/, writes a meta.json
(snapshot frame list, summary numbers) and refreshes data/index.json, which the page uses for its run selector.
"""
import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
COND = {"orig": "original mapper", "k3_jr3b": "joint replay (3 replayed views, batched)",
        "orig_iv": "original mapper (pruning fix)",
        "auto_iv": "v3c: calibrated controller + joint replay (same frame time as original)"}


def clean(x):
    """NaN/inf -> None, recursively (Python writes NaN, which JavaScript's JSON.parse rejects)."""
    if isinstance(x, float):
        return x if np.isfinite(x) else None
    if isinstance(x, list):
        return [clean(v) for v in x]
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    return x


def scene_label(scene):
    if scene.startswith("replicanice_"):
        return "Replica " + scene[len("replicanice_"):] + " full 2000 frames (GT poses)"
    if scene.startswith("replica_"):
        return "Replica " + scene[len("replica_"):] + " (GT poses)"
    if scene.startswith("tum_"):   # TUM run with ground-truth poses (no tracker)
        return "TUM " + scene[4:].replace("_", "/", 1) + " (GT poses)"
    return "TUM " + scene.replace("_", "/", 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump_dir", type=Path)
    ap.add_argument("--name", default=None, help="run id shown in the page (default: dump dir name)")
    ap.add_argument("--label", default=None)
    ap.add_argument("--sog", default=None, metavar="SPLAT_TRANSFORM",
                    help="path of the @playcanvas/splat-transform binary: convert the PLY snapshots to .sog (about 5x smaller)")
    a = ap.parse_args()

    name = a.name or a.dump_dir.name
    out = HERE / "data" / name
    (out / "frames").mkdir(parents=True, exist_ok=True)
    traj = clean(json.loads((a.dump_dir / "trajectory.json").read_text()))
    (out / "trajectory.json").write_text(json.dumps(traj, allow_nan=False))   # NaN is not valid JSON for the page
    for f in (a.dump_dir / "frames").glob("*.jpg"):
        shutil.copy2(f, out / "frames" / f.name)
    snaps = []
    for f in sorted(a.dump_dir.glob("map_*.ply")):
        m = re.search(r"map_(\d+)\.ply", f.name)
        assert m, f.name
        if a.sog:
            dst = out / (f.stem + ".sog")
            subprocess.run([a.sog, "-w", str(f), str(dst)], check=True, capture_output=True)
        else:
            dst = out / f.name
            shutil.copy2(f, dst)
        snaps.append({"frame": int(m.group(1)), "file": dst.name, "bytes": dst.stat().st_size})

    fr = traj["frames"]
    held = [r["psnr"] for r in fr if r["held"]]
    def hmean(k):  # mean over the held-out frames (at the time they arrived), ignoring missing values
        v = [r[k] for r in fr if r["held"] and r.get(k) is not None]
        return float(np.mean(v)) if v else None
    metrics = {"psnr": hmean("psnr"), "ssim": hmean("ssim"), "lpips": hmean("lpips"), "depth_rmse": hmean("depth_rmse"),
               "cvq_auc": traj.get("cvq_auc"), "cuc20": traj.get("cuc20_last"),
               **{"final_" + k: v for k, v in (traj.get("final_map") or {}).items() if k != "n"}}
    est = np.array([r["c2w"] for r in fr]).reshape(-1, 4, 4)[:, :3, 3]
    gt = np.array([r["gt_c2w"] for r in fr]).reshape(-1, 4, 4)[:, :3, 3]
    ate = float(np.sqrt(np.mean(np.sum((est - gt) ** 2, axis=1))))  # unaligned; the paper reports Umeyama-aligned ATE
    meta = {"name": name, "label": a.label or f"{scene_label(traj['scene'])} · {COND.get(traj['cond'], traj['cond'])}", "metrics": metrics, "poses": traj.get("poses", "tracked"), "fps": traj.get("fps", 30), "scene": traj["scene"], "cond": traj["cond"],
            "n_frames": len(fr), "snapshots": snaps, "heldout_mean_psnr": float(np.mean(held)) if held else None,
            "final_gaussians": fr[-1]["n"], "mean_track_ms": float(np.mean([r["track_ms"] for r in fr[1:]])),
            "mean_map_ms": float(np.mean([r["map_ms"] for r in fr[1:]])), "raw_rmse_m": ate}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))

    runs = sorted(p.parent.name for p in (HERE / "data").glob("*/meta.json"))
    (HERE / "data" / "index.json").write_text(json.dumps(
        [{"name": r, "label": (m := json.loads((HERE / "data" / r / "meta.json").read_text()))["label"], "scene": m["scene"], "cond": m["cond"]}
         for r in runs], indent=1))
    mb = sum(s["bytes"] for s in snaps) / 1e6
    print(f"{name}: {len(fr)} frames, {len(snaps)} snapshots ({mb:.0f} MB), held-out mean {meta['heldout_mean_psnr']:.2f} dB")


if __name__ == "__main__":
    main()
