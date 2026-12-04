# survival-rl

Survival processes for safe reinforcement learning: the code of the Chapter 3 experiments of the
dissertation *Beyond the Reward Hypothesis: Reinforcement Learning and Control as Probabilistic Inference
with General Utilities and Constraints* (Nikola Milosevic, Universität Leipzig).

The chapter builds on the paper on survival-discounted hazards (SDH). This repository is a new
implementation for the thesis: SDH-MPO (an MPO with survival-discounted rewards and a survival dual),
the Lagrangian baselines, and the Safety-Gymnasium and stabilize-avoid environments. The Chapter 5
experiments are in [mdaif-experiments](https://github.com/milosen/mdaif-experiments). The C-TRPO and
C3PO experiments of Chapter 4 are in [ctrpo](https://github.com/milosen/ctrpo) and
[c3po](https://github.com/milosen/c3po).

## What reproduces what

| Thesis | Code | Notes |
|---|---|---|
| Ch. 3, state-wise Safety Gymnasium, stabilize-avoid, budgeted Safety Gymnasium | `sdh/vt_mpo.py` (Survival Lagrangian, SDH-MPO), `sdh/survival_dual.py`, `baselines/` (Lagrangian, state-wise Lagrangian), `envs/` | Studies `cluster/studies/{statewise_5m,stabilize_avoid_5m,budget25_5m}.yaml`, run on SLURM with `cluster/` (see `docs/SDH_MPO.md`, `docs/MPO_LAGRANGIAN.md`). Figures and tables: `cluster/plot_thesis.py`. |
| Ch. 3, musculoskeletal control (Hyfydy) | not included | Designed and run by L. Franz (co-author of the chapter's paper) in the DEP-RL code base with the Hyfydy simulator. |
| Ch. 3 and 4, task renderings (Safety-Gymnasium tasks, stabilize-avoid state spaces) | `envs/render_tasks.py` | `MUJOCO_GL=glfw uv run --extra safety --extra stabilize-avoid python envs/render_tasks.py`, writes into `figures/`. |
| Ch. 4, aggregate comparison of C-TRPO and C3PO | `crl/aggregate/` | Reads the published aggregates exactly from the vector figures of the two papers (`source/`, `extract.py`) and writes the pgfplots figure `aggregate.tex` (`make_figure.py`). |

## Setup

The code is managed with [uv](https://docs.astral.sh/uv/) and runs on Python 3.12:

```bash
uv sync --extra mpo --extra safety --extra stabilize-avoid
uv run python sdh/vt_mpo.py --help
```

`--extra safety` installs safety-gymnasium 1.0.0, `--extra stabilize-avoid` the task code of
[efppo](https://github.com/mit-realm/efppo) and the F-16 dynamics of
[jax-f16](https://github.com/mit-realm/jax-f16) at pinned commits.

## Cluster

`cluster/` holds the SLURM array jobs and the Apptainer image used for the studies (written for the
MPCDF Raven cluster; host and paths are environment overrides in the scripts):

```bash
bash cluster/build.sh                              # on a login node: the Apptainer image
cluster/submit.sh cluster/studies/statewise_5m.yaml  # from the laptop: manifest, sync, sbatch
cluster/fetch.sh statewise_5m                      # results into results/statewise_5m/
uv run python cluster/plot_thesis.py statewise_5m
```

## License

MIT, see [LICENSE](LICENSE). `envs/render_tasks.py` downloads the F-16 mesh of
[AeroBench](https://github.com/stanleybak/AeroBenchVVPython) (GPL-3.0) on first use; the mesh is not
part of this repository.
