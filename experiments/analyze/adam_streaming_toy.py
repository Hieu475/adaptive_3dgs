#!/usr/bin/env python3
"""Toy model for tab C (C-H1): Adam on a streaming objective with a sawtooth gradient.

Each "frame" brings a new target: many independent scalar parameters x_i must track targets t_i(f) that drift
between frames (random walk, step sigma) and K Adam steps are taken per frame on 0.5*(x - t)^2. The gradient
is large at the start of a frame and shrinks within it (sawtooth). We measure the residual |x - t| at the end
of each frame (what a mapper leaves behind) for a grid of (beta1, beta2), with the learning rate tuned per
cell on a log grid, and report how much worse the default (0.9, 0.999) is than short memory.

CPU only, ~1 min.   python experiments/analyze/adam_streaming_toy.py [--K 3] [--frames 400]
"""
import argparse
import itertools

import numpy as np


def run(beta1, beta2, lr, K, frames, sigma, n=2000, eps=1e-8, seed=0, decay=None):
    rng = np.random.default_rng(seed)
    t = np.zeros(n)
    x = np.zeros(n)
    m = np.zeros(n)
    v = np.zeros(n)
    step = 0
    res = []
    for f in range(frames):
        t = t + sigma * rng.standard_normal(n) * (1.0 + 4.0 * (f == 0))
        for k in range(K):
            g = x - t
            step += 1
            m = beta1 * m + (1 - beta1) * g
            v = beta2 * v + (1 - beta2) * g * g
            mh = m / (1 - beta1 ** step)
            vh = v / (1 - beta2 ** step)
            scale = 1.0 if decay is None else decay[0] + (decay[1] - decay[0]) * k / max(1, K - 1)
            x = x - lr * scale * mh / (np.sqrt(vh) + eps)
        if f >= frames // 4:  # skip warm-up
            res.append(np.sqrt(np.mean((x - t) ** 2)))
    return float(np.mean(res))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, nargs="+", default=[2, 3, 10])
    ap.add_argument("--frames", type=int, default=400)
    ap.add_argument("--sigma", type=float, default=0.05)
    a = ap.parse_args()
    b1s = [0.0, 0.5, 0.9]
    b2s = [0.5, 0.8, 0.9, 0.95, 0.99, 0.999]
    lrs = np.geomspace(1e-3, 0.3, 15)
    for K in a.K:
        print(f"\nK={K}: end-of-frame RMS residual (lower is better), lr tuned per cell; ratio to best cell")
        table = {}
        for b1, b2 in itertools.product(b1s, b2s):
            best = min((run(b1, b2, lr, K, a.frames, a.sigma), lr) for lr in lrs)
            table[(b1, b2)] = best
        bestval = min(v[0] for v in table.values())
        print("beta1\\beta2 " + " ".join(f"{b2:>8}" for b2 in b2s))
        for b1 in b1s:
            print(f"{b1:>11} " + " ".join(f"{table[(b1, b2)][0] / bestval:8.2f}" for b2 in b2s))
        d, s = table[(0.9, 0.999)][0], table[(0.5, 0.8)][0]
        print(f"default (0.9,0.999) / short (0.5,0.8) = {d / s:.2f}x residual")


if __name__ == "__main__":
    main()
