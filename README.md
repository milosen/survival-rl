# survival-rl

Survival processes for safe reinforcement learning: the code of the Chapter 3 experiments of the
dissertation *Beyond the Reward Hypothesis: Reinforcement Learning and Control as Probabilistic Inference
with General Utilities and Constraints* (Nikola Milosevic, Universität Leipzig).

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
