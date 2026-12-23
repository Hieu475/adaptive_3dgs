#!/usr/bin/env python3
"""Resumable job queue for runs on a rented GPU (docs/a, A.4 "Chuẩn bị thuê").

    python experiments/run/run_queue.py configs/run_queue_final.yaml --plan --usd_per_hour 0.8   # GPU-hours and cost
    python experiments/run/run_queue.py configs/run_queue_final.yaml                             # run (resumes)
    python experiments/run/run_queue.py configs/run_queue_final.yaml --only calib tum_ours        # subset by id prefix

Queue file (YAML):
    sync: "rsync -a results/ me@home:adaptive_3dgs/results/"   # optional, run after every finished job
    jobs:
      - id: calib_640
        est_hours: 0.1
        env: a3dgs                     # optional conda env (conda run -n <env>)
        cmd: python experiments/run/calibrate_gpu.py --H 480 --W 640

A job is done when results/queue/<id>.done exists, so a killed or preempted machine resumes where it stopped.
Each job's output goes to results/queue/<id>.log. Commands run from the repository root.
"""
import argparse
import json
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
QDIR = ROOT / "results" / "queue"


def load(path):
    q = yaml.safe_load(Path(path).read_text())
    ids = [j["id"] for j in q["jobs"]]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise SystemExit(f"duplicate job ids: {sorted(dup)}")
    return q


def selected(q, only):
    return [j for j in q["jobs"] if not only or any(j["id"].startswith(p) for p in only)]


def plan(jobs, usd_per_hour):
    todo = [j for j in jobs if not (QDIR / f"{j['id']}.done").exists()]
    hours = sum(float(j.get("est_hours", 0)) for j in todo)
    print(f"{len(jobs)} jobs, {len(jobs) - len(todo)} done, {len(todo)} to run, est. {hours:.1f} GPU-hours"
          + (f", ~{hours * usd_per_hour:.0f} USD at {usd_per_hour}/h" if usd_per_hour else ""))
    for j in todo:
        print(f"  {j['id']:40s} {float(j.get('est_hours', 0)):6.2f} h")


def run(jobs, sync, stop_on_fail):
    QDIR.mkdir(parents=True, exist_ok=True)
    for j in jobs:
        done = QDIR / f"{j['id']}.done"
        if done.exists():
            continue
        cmd = j["cmd"]
        if j.get("env"):
            cmd = f"conda run --no-capture-output -n {shlex.quote(j['env'])} {cmd}"
        print(f"[{datetime.now():%H:%M:%S}] START {j['id']}: {cmd}", flush=True)
        t0 = time.time()
        with open(QDIR / f"{j['id']}.log", "a") as log:
            log.write(f"\n=== {datetime.now().isoformat()} {cmd}\n"); log.flush()
            rc = subprocess.call(cmd, shell=True, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        hours = (time.time() - t0) / 3600
        status = {"id": j["id"], "rc": rc, "hours": hours, "est_hours": j.get("est_hours"), "end": datetime.now().isoformat()}
        with open(QDIR / "history.jsonl", "a") as h:
            h.write(json.dumps(status) + "\n")
        if rc == 0:
            done.write_text(json.dumps(status))
            print(f"  done in {hours:.2f} h (est {j.get('est_hours', '?')})", flush=True)
        else:
            print(f"  FAILED rc={rc}, see {QDIR / (j['id'] + '.log')}", flush=True)
            if stop_on_fail:
                sys.exit(rc)
        if sync:
            subprocess.call(sync, shell=True, cwd=ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("queue", type=Path)
    ap.add_argument("--plan", action="store_true", help="only print remaining jobs and estimated GPU-hours")
    ap.add_argument("--usd_per_hour", type=float, default=0.0)
    ap.add_argument("--only", nargs="*", default=[], help="job id prefixes to run")
    ap.add_argument("--stop_on_fail", action="store_true")
    a = ap.parse_args()
    q = load(a.queue)
    jobs = selected(q, a.only)
    if a.plan:
        plan(jobs, a.usd_per_hour)
    else:
        run(jobs, q.get("sync"), a.stop_on_fail)


if __name__ == "__main__":
    main()
