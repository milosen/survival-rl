"""Run one node's share of a study manifest: one single-threaded training process per core.

Called inside the container by cluster/study.sbatch (array task i runs manifest lines
[i*per_node, (i+1)*per_node)). Each run gets its own directory <out>/<run_id>/ with meta.json,
stdout.log, the TensorBoard logs (runs/...) and a DONE marker on success. Runs that are already
DONE are skipped; unfinished ones (e.g. killed at the time limit) are wiped and restarted.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--manifest", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--index", type=int, required=True)
parser.add_argument("--per-node", type=int, required=True)
parser.add_argument("--workers", type=int, default=os.cpu_count())
parser.add_argument("--repo", default="/workspace", help="repo root; relative --config paths resolve against it")
args = parser.parse_args()
repo = Path(args.repo).resolve()

lines = Path(args.manifest).read_text().splitlines()
runs = [json.loads(l) for l in lines[args.index * args.per_node:(args.index + 1) * args.per_node]]
env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
           PYTHONUNBUFFERED="1", PYTHONFAULTHANDLER="1")  # a native crash still leaves a Python traceback


def run(r):
    d = Path(args.out) / r["run_id"]
    if (d / "DONE").exists():
        return r["run_id"], "skipped"
    if d.exists():
        shutil.rmtree(d)  # partial run from an earlier, interrupted job
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps(r, indent=1))
    run_args = list(r["args"])
    if "--config" in run_args:  # runs execute in their own directory
        i = run_args.index("--config") + 1
        run_args[i] = str(repo / run_args[i])
    t0 = time.time()
    with open(d / "stdout.log", "w") as log:
        rc = subprocess.run([sys.executable, str(repo / r.get("script", "mdpo.py")), *run_args, "--no-cuda"], cwd=d, env=env,
                            stdout=log, stderr=subprocess.STDOUT).returncode
    status = "DONE" if rc == 0 else "FAILED"
    (d / status).write_text(f"rc={rc} seconds={time.time() - t0:.0f}\n")
    return r["run_id"], f"{status} rc={rc} {time.time() - t0:.0f}s"


print(f"node {args.index}: {len(runs)} runs, {args.workers} workers", flush=True)
with ThreadPoolExecutor(args.workers) as ex:
    for run_id, status in ex.map(run, runs):
        print(f"{run_id}: {status}", flush=True)
