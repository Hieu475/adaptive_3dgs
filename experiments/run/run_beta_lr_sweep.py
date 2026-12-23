#!/usr/bin/env python3
"""Beta grid with a learning-rate sweep and 3 seeds (tab C, C.1b follow-up). Development scenes only.

Stage 1: for each (beta1, beta2) x {K=2, K=10} x {no replay, 2 batched replay views}, sweep lr_mult in
         {0.25, 0.5, 1, 2} on seed 42 (lr_mult=1 runs already exist from run_beta_replay_dev*.sh).
Stage 2: pick the lr_mult with the best mean final-map held-out PSNR (seed 42) per cell, run seeds 43, 44 at it.
Summary: results/controllers/beta_replay_dev/summary_lr_sweep.json + printed table (3-seed mean and the
         unbiased 2-seed mean over seeds 43/44, since the lr was chosen on seed 42).

    python experiments/run/run_beta_lr_sweep.py            # runs everything (resumes: finished runs are skipped)
    python experiments/run/run_beta_lr_sweep.py --summary  # table only
"""
import argparse
import glob
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "results" / "controllers" / "beta_replay_dev"
SCENES = ["tum_fr1_desk", "tum_fr3_structure_texture_near", "replica_room1", "replica_office2"]
BETAS = ["0.5,0.8", "0.5,0.999", "0.0,0.8", "0.9,0.999", "0.9,0.8"]
LRS = [0.25, 0.5, 1.0, 2.0]
REPLAY = ["replay.every=1", "replay.size=32", "replay.stride=2", "replay.joint=2", "replay.batched=1"]
CELLS = [("k2", "k2", []), ("k2_jr2b", "k2_jr2b", []), ("k10", "k10", []), ("k10_jr2b", "k10", REPLAY)]


def tag(cell, b, lr):
    """Tag/cond naming compatible with the lr_mult=1 runs of run_beta_replay_dev*.sh."""
    bt = "_b" + b.replace(",", "_") + ("" if lr == 1.0 else f"_lr{lr:g}")
    if cell == "k10_jr2b":
        return "k10", "_jr2b" + bt
    return cell, bt


def run(cell, b, lr, seeds):
    cond, t = tag(cell, b, lr)
    extra = dict((c[0], c[2]) for c in CELLS)[cell]
    cmd = [sys.executable, "experiments/run/run_retention.py", "--scenes", *SCENES, "--conds", cond,
           "--seeds", *map(str, seeds), "--n_frames", "150", "--H", "240", "--W", "320",
           "--set", f"adam_betas={b}", *extra, "--tag", t, "--lr_mult", str(lr), "--out_dir", str(OUT)]
    print(" ".join(cmd[1:]), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)


def results():
    r = defaultdict(dict)  # (cond_name) -> {(scene, seed): psnr}
    for f in glob.glob(str(OUT / "*" / "*.json")):
        d = json.loads(Path(f).read_text())
        if "heldout_final" in d:
            r[d["cond"]][(d["scene"], d["seed"])] = d["heldout_final"]
    return r


def cell_mean(r, cell, b, lr, seeds):
    cond, t = tag(cell, b, lr)
    d = r.get(cond + t, {})
    vals = [d[(s, sd)] for s in SCENES for sd in seeds if (s, sd) in d]
    return (sum(vals) / len(vals), len(vals)) if vals else (None, 0)


def best_lr(r, cell, b):
    scored = [(cell_mean(r, cell, b, lr, [42])[0], lr) for lr in LRS]
    scored = [x for x in scored if x[0] is not None]
    return max(scored)[1] if len(scored) == len(LRS) else None


def summary():
    r = results()
    out = {}
    print(f"{'betas':10s} " + " ".join(f"{c[0]:>24s}" for c in CELLS))
    print(f"{'':10s} " + " ".join(f"{'lr*  3-seed  (43,44)':>24s}" for _ in CELLS))
    for b in BETAS:
        line = f"{b:10s} "
        for cell, *_ in CELLS:
            lr = best_lr(r, cell, b)
            if lr is None:
                line += f"{'(incomplete)':>24s} "
                continue
            m3, n3 = cell_mean(r, cell, b, lr, [42, 43, 44])
            m2, n2 = cell_mean(r, cell, b, lr, [43, 44])
            sweep = {str(l): cell_mean(r, cell, b, l, [42])[0] for l in LRS}
            out[f"{cell}|{b}"] = {"best_lr_mult": lr, "mean_3seed": m3, "n_3seed": n3, "mean_seeds_43_44": m2, "n_43_44": n2,
                                  "seed42_by_lr": sweep}
            edge = "!" if lr in (LRS[0], LRS[-1]) else " "
            line += f"{lr:>4g}{edge} {m3:6.2f}({n3:2d}) {m2 if m2 else float('nan'):6.2f} "
        print(line)
    print("lr* = lr_mult chosen on seed 42; '!' = best at the edge of the sweep (widen it); (n) = runs averaged")
    (OUT / "summary_lr_sweep.json").write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if not a.summary:
        for cell, *_ in CELLS:          # stage 1
            for b in BETAS:
                for lr in LRS:
                    run(cell, b, lr, [42])
        r = results()
        for cell, *_ in CELLS:          # stage 2
            for b in BETAS:
                run(cell, b, best_lr(r, cell, b), [43, 44])
    summary()


if __name__ == "__main__":
    main()
