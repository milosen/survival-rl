"""Expand a study spec (cluster/studies/<name>.yaml) into a run manifest (cluster/manifests/<name>.jsonl).

Each manifest line is one training run: {"run_id", "group", "script", "env_id", "seed", "params", "args"}.

Per group: `script` (training script relative to the repo, default mdpo.py), `steps_arg` (its step-count
argument, default total_timesteps; vt_mpo.py uses total_training_steps), optional `config` (a preset for
scripts with --config), `params` (fixed arguments) and `grid` (swept arguments). Spec-level `env_params`
({env_id: {arg: value}}) adds per-task arguments (e.g. a task's evaluation environment); a group-level
`env_params` adds them for that group only.
Run ids are deterministic, so resubmitting a study skips runs that already finished.

Usage:
    uv run python cluster/make_manifest.py cluster/studies/stage1.yaml
"""

import itertools
import json
import math
import sys
from pathlib import Path

import yaml


def fmt(v):
    return f"{v:g}" if isinstance(v, float) else str(v)


def short_env(env_id):
    return env_id.replace("dm_control/", "dmc-").replace("safety_gymnasium/", "").replace("/", "-")


def expand(spec):
    runs = []
    # seed-major order: all configurations of seed 1 come first, so partial results are usable early
    for seed in spec["seeds"]:
        for env_id in spec["envs"]:
            for group in spec["groups"]:
                grid = group.get("grid", {})
                keys = list(grid)
                for values in itertools.product(*(grid[k] for k in keys)) if keys else [()]:
                    params = {**group.get("params", {}), **spec.get("env_params", {}).get(env_id, {}),
                              **group.get("env_params", {}).get(env_id, {}), **dict(zip(keys, values))}
                    cfg = "_".join(f"{k}{fmt(v)}" for k, v in zip(keys, values))
                    name = f"{group['name']}-{cfg}" if keys else group["name"]
                    steps_flag = "--" + group.get("steps_arg", "total_timesteps").replace("_", "-")
                    args = (["--config", group["config"]] if "config" in group else []) + [
                        "--env-id", env_id, "--seed", str(seed), steps_flag, str(spec["total_timesteps"]),
                        "--exp-name", name]
                    for k, v in params.items():
                        flag = "--" + k.replace("_", "-")
                        if isinstance(v, bool):
                            args.append(flag if v else "--no-" + k.replace("_", "-"))
                        elif isinstance(v, (list, tuple)):  # list-valued options become repeated values
                            args += [flag, *map(fmt, v)]
                        else:
                            args += [flag, fmt(v)]
                    runs.append({"run_id": f"{short_env(env_id)}/{name}/s{seed}", "group": group["name"],
                                 "script": group.get("script", "mdpo.py"),
                                 "config": name, "env_id": env_id, "seed": seed, "params": params, "args": args})
    return runs


def main():
    spec_path = Path(sys.argv[1])
    spec = yaml.safe_load(spec_path.read_text())
    runs = expand(spec)
    assert len({r["run_id"] for r in runs}) == len(runs), "duplicate run ids"

    out = Path(__file__).parent / "manifests" / f"{spec['name']}.jsonl"
    out.parent.mkdir(exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in runs))

    per_node_max = spec.get("runs_per_node", 72)
    n_nodes = math.ceil(len(runs) / per_node_max)
    per_node = math.ceil(len(runs) / n_nodes)  # balance runs across nodes
    (out.with_suffix(".nodes")).write_text(f"{n_nodes} {per_node}\n")
    groups = {g["name"]: sum(r["group"] == g["name"] for r in runs) for g in spec["groups"]}
    resources = " ".join(f"{k}={spec[k]}" for k in ("cpus_per_task", "mem") if k in spec) or "full node"
    print(f"{out}: {len(runs)} runs {groups} -> {n_nodes} array task(s) x {per_node} runs ({resources}), "
          f"time {spec.get('time')}")


if __name__ == "__main__":
    main()
