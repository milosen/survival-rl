"""Print-ready (LaTeX-typeset) figures of the final 5M comparisons, for the thesis.

Two kinds of figure per study (results/<study>/, fetched with cluster/fetch.sh):
  - timeseries: one row per task, one column per metric; mean ± s.e. over seeds of each (method, level), a
    5-evaluation rolling mean; the safety schedule's warm-up and ramp shaded. Studies with more than
    `--rows-per-page` tasks are split over several figures (…_timeseries_1.pdf, _2.pdf, ...).
  - frontier: test return against test violation-free (or episode cost, for budget studies) averaged over the
    last 500k transitions, one panel per task, one line per method through its constraint levels.
An entry with `studies` combines several studies into one figure, one level per study (e.g. the fixed-η ablation
at two λ_T), and also writes a LaTeX results table (…_table.tex).
Only finished runs (DONE marker) are used unless --include-running. Sized for a 6.3 in text width at 9 pt;
text is typeset by LaTeX (needs a TeX installation; --no-usetex falls back to mathtext with Computer Modern).

Usage:
    uv run python cluster/plot_thesis.py statewise_5m [budget25_5m stabilize_avoid_5m] [--out results/compare/thesis]
"""

import argparse
import glob
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator  # noqa: E402

TEXT_WIDTH = 6.3  # inches
ROW_HEIGHT = 1.3  # inches per task row of the timeseries
METHODS = {  # config prefix -> (label, color, marker); checked in this order (the state-wise prefix first)
    "mpo_lagrangian_statewise": (r"State-wise Lagrangian", "#2f9e57", "^"),
    "mpo_lagrangian": (r"Lagrangian", "#d9622b", "s"),
    "sdh_mpo": (r"Survival Lagrangian", "#2a6fdb", "o"),
    "sdh_sac": (r"Survival Lagrangian (SAC)", "#8e44ad", "D"),
}
LEGEND_ORDER = ["sdh_mpo", "sdh_sac", "mpo_lagrangian", "mpo_lagrangian_statewise"]
LEVEL_STYLES = ["-", "--", ":"]
# per study: metrics of the timeseries, frontier x-axis, schedule (warm-up, ramp) fractions, level symbol, targets
STUDIES = {
    "statewise_5m": dict(
        metrics=[("test/mean_return", "test return"), ("test/violation_free", "test violation-free share"),
                 ("test/cost/episode", "test cost / episode"),
                 ("training/cumulative_violations", "cum.\\ training violations")],
        frontier_x=("test/violation_free", "test violation-free share"), level=r"p^*", targets="violation_free"),
    "statewise_5m_survival": dict(  # statewise_5m with VT-MPO's dual quantity: the training violation-free share
        source="statewise_5m",
        metrics=[("test/mean_return", "test return"), ("test/cost/episode", "test cost / episode"),
                 ("sdh/violation_free", r"survival $\Pr(N = 0)$")],
        level=r"p^*", targets="violation_free", exclude=["mpo_lagrangian_statewise"]),
    "stabilize_avoid_5m": dict(
        metrics=[("test/mean_return", "test return"), ("test/violation_free", "test violation-free share"),
                 ("test/stabilize_avoid", "test stabilize-avoid success"),
                 ("training/cumulative_violations", "cum.\\ training violations")],
        frontier_x=("test/violation_free", "test violation-free share"), level=r"p^*", targets="violation_free"),
    "budget25_5m": dict(
        metrics=[("test/mean_return", "test return"), ("test/cost/episode", "test cost / episode"),
                 ("sdh/step_survival", r"$1 - $ violations / $H$")],
        frontier_x=("test/cost/episode", "test cost / episode"), level="D", targets="budget", budget=25.0),
    "budget25_sac_5m": dict(  # the Survival Lagrangian with a SAC learner, drawn beside the budget25_5m methods
        metrics=[("test/mean_return", "test return"), ("test/cost/episode", "test cost / episode"),
                 ("sdh/step_survival", r"$1 - $ violations / $H$")],
        frontier_x=("test/cost/episode", "test cost / episode"), level="D", targets="budget", budget=25.0,
        include=["budget25_5m"]),
    "budget25_fixed_eta01_1m": dict(
        metrics=[("test/mean_return", "test return"), ("test/cost/episode", "test cost / episode"),
                 ("training/cumulative_violations", "cum.\\ training violations")],
        level="D", targets="budget", budget=25.0, schedule=(0.0, 0.5, 1.0), reference="budget25_5m",
        label=r"Survival Lagrangian, fixed $\eta = 0.1$"),
    "budget25_fixed_eta01_lambda09_1m": dict(
        metrics=[("test/mean_return", "test return"), ("test/cost/episode", "test cost / episode"),
                 ("training/cumulative_violations", "cum.\\ training violations")],
        level="D", targets="budget", budget=25.0, schedule=(0.0, 0.5, 1.0), reference="budget25_5m",
        label=r"Survival Lagrangian, fixed $\eta = 0.1$, $\lambda_T = 0.9$"),
    "budget25_fixed_eta01_lambda_1m": dict(
        studies={"budget25_fixed_eta01_1m": 0.2, "budget25_fixed_eta01_lambda09_1m": 0.9},
        metrics=[("test/mean_return", "test return"), ("test/cost/episode", "test cost / episode"),
                 ("training/cumulative_violations", "cum.\\ training violations")],
        level=r"\lambda_T", level_colors={0.2: "#93b7ef", 0.9: "#2a6fdb"}, targets="budget", budget=25.0,
        schedule=(0.0, 0.5, 1.0), reference="budget25_5m", label=r"Survival Lagrangian, fixed $\eta = 0.1$"),
}
WARMUP, RAMP = 0.25, 0.4


def setup(usetex):
    plt.rcParams.update({
        "text.usetex": usetex, "font.family": "serif", "font.serif": ["Computer Modern Roman"],
        "mathtext.fontset": "cm", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.linewidth": 0.4,
        "xtick.major.width": 0.4, "ytick.major.width": 0.4, "lines.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })
    if usetex:
        plt.rcParams["text.latex.preamble"] = r"\usepackage{amsmath}"


def tex(s, usetex):
    return s if usetex else s.replace("\\ ", " ")


def task_name(env_id):
    name = env_id.split("/")[-1]
    name = re.sub(r"^Safety|^StabilizeAvoid-", "", name)
    return re.sub(r"-v\d+$", "", name)


def load(study, include_running):
    runs = []
    for m in glob.glob(f"results/{study}/**/meta.json", recursive=True):
        run_dir = Path(m).parent
        if not include_running and not (run_dir / "DONE").exists():
            continue
        csvs = glob.glob(str(run_dir / "**/log.csv"), recursive=True)
        if not csvs:
            continue
        meta = json.loads(Path(m).read_text())
        cfg = meta["config"]
        method = next(k for k in METHODS if cfg.startswith(k))
        level = re.search(r"(\d+(?:\.\d+)?)$", cfg.split("-", 1)[1]) if "-" in cfg else None
        df = pd.read_csv(csvs[0])
        steps = meta.get("params", {}).get("epoch_steps", 2500) * meta.get("params", {}).get("num_envs", 16)
        df.index = (df.index + 1) * steps / 1e6  # M transitions
        runs.append(dict(task=task_name(meta["env_id"]), method=method,
                         level=float(level.group(1)) if level else None, df=df))
    if not runs:
        raise SystemExit(f"no finished runs in results/{study}")
    horizons = {}  # the task's time limit: its longest test episode over all runs
    for r in runs:
        horizons[r["task"]] = max(horizons.get(r["task"], 0), r["df"]["test/mean_episode_len"].max())
    for r in runs:
        if "sdh/violations" in r["df"]:  # 1 - E[N]/H; E[N] <= N* (the budget dual) iff >= 1 - N*/H
            r["df"]["sdh/step_survival"] = 1 - r["df"]["sdh/violations"] / horizons[r["task"]]
            r["df"]["sdh/step_survival_target"] = 1 - r["df"]["sdh/n_star"] / horizons[r["task"]]
    return runs


def series_keys(runs):
    keys = sorted({(r["method"], r["level"]) for r in runs}, key=lambda k: (list(METHODS).index(k[0]), k[1] or 0))
    levels = sorted({k[1] for k in keys if k[1] is not None})
    return keys, levels


def k_formatter(v, _):
    return f"{v / 1e3:g}k" if abs(v) >= 1e3 else f"{v:g}"


def final_values(study):
    """(task, method, column) -> mean over the seeds of the last 500k transitions of each finished run."""
    values = {}
    for r in load(study, False):
        last = r["df"][r["df"].index > r["df"].index.max() - 0.5]
        for col in last:
            values.setdefault((r["task"], r["method"], col), []).append(last[col].mean())
    return {k: float(np.mean(v)) for k, v in values.items()}


def timeseries(study, runs, spec, out, rows_per_page, usetex):
    tasks = sorted({r["task"] for r in runs})
    warmup, ramp, length = spec.get("schedule", (WARMUP, RAMP, 5))
    reference = final_values(spec["reference"]) if "reference" in spec else {}
    keys, levels = series_keys(runs)
    metrics = spec["metrics"]
    pages = [tasks[i:i + rows_per_page] for i in range(0, len(tasks), rows_per_page)]
    for page_no, page in enumerate(pages, 1):
        fig, axes = plt.subplots(len(page), len(metrics), figsize=(TEXT_WIDTH, ROW_HEIGHT * len(page) + 0.6),
                                 sharex=True, squeeze=False)
        for i, task in enumerate(page):
            for j, (col, title) in enumerate(metrics):
                ax = axes[i, j]
                ax.axvspan(0, warmup * length, color="0.9", lw=0, zorder=0)
                ax.axvspan(warmup * length, (warmup + ramp) * length, color="0.96", lw=0, zorder=0)
                for method, level in keys:
                    sel = [r["df"][col].rolling(5, min_periods=1).mean() for r in runs
                           if r["task"] == task and r["method"] == method and r["level"] == level and col in r["df"]]
                    if not sel:
                        continue
                    frame = pd.concat(sel, axis=1)
                    mu, se = frame.mean(1), frame.sem(1).fillna(0)
                    _, color, _ = METHODS[method]
                    ls = LEVEL_STYLES[levels.index(level)] if level is not None else "-"
                    if level in spec.get("level_colors", {}):  # levels by shade, so dashes stay free for references
                        color, ls = spec["level_colors"][level], "-"
                    ax.plot(mu.index, mu, color=color, ls=ls, lw=0.8, zorder=3)
                    ax.fill_between(mu.index, mu - se, mu + se, color=color, alpha=0.12, lw=0, zorder=2)
                if not col.startswith("training/cumulative"):  # where the reference study's runs ended
                    for method in LEGEND_ORDER:
                        if (task, method, col) in reference:
                            ax.axhline(reference[task, method, col], color=METHODS[method][1], ls="--", lw=0.6, zorder=1)
                if col == "test/violation_free" and spec["targets"] == "violation_free":
                    for p in levels:
                        ax.axhline(1 - p, color="0.45", ls=(0, (1, 2)), lw=0.6, zorder=1)
                if col == "sdh/violation_free" and spec["targets"] == "violation_free":  # the dual's target 1 - p*
                    for p in levels:
                        ax.axhline(1 - p, color=METHODS["sdh_mpo"][1], ls=(0, (1, 2)), lw=0.8, zorder=1)
                if col == "test/cost/episode":
                    if spec["targets"] == "budget":
                        ax.axhline(spec["budget"], color="0.45", ls=(0, (1, 2)), lw=0.6, zorder=1)
                    else:
                        ax.set_yscale("symlog", linthresh=1)
                if col == "sdh/step_survival":  # the dual's target 1 - N*/H
                    target = [r["df"]["sdh/step_survival_target"].rolling(5, min_periods=1).mean() for r in runs
                              if r["task"] == task and "sdh/step_survival_target" in r["df"]]
                    if target:
                        target = pd.concat(target, axis=1).mean(1)
                        ax.plot(target.index, target, color=METHODS["sdh_mpo"][1], ls=(0, (1, 2)), lw=0.8, zorder=1)
                if col.startswith("training/cumulative"):
                    ax.yaxis.set_major_formatter(FuncFormatter(k_formatter))
                if ax.get_yscale() == "linear":
                    ax.yaxis.set_major_locator(MaxNLocator(4))
                ax.xaxis.set_major_locator(MaxNLocator(5, integer=length > 1))
                ax.grid(alpha=0.25, lw=0.5)
                ax.tick_params(length=2.5, pad=2)
                if i == 0:
                    ax.set_title(tex(title, usetex), pad=4)
                if j == 0:
                    ax.set_ylabel(task, fontsize=9)
                if i == len(page) - 1:
                    ax.set_xlabel(tex("transitions (M)", usetex))
        if "level_colors" in spec:
            handles = [Line2D([], [], color=spec["level_colors"][p], lw=1.0,
                              label=f"{spec.get('label', '')}, ${spec['level']} = {p:g}$") for p in levels]
        else:
            handles = [Line2D([], [], color=METHODS[m][1], lw=1.0, label=spec.get("label", METHODS[m][0]))
                       for m in LEGEND_ORDER if any(k[0] == m for k in keys)]
        if reference:
            handles += [Line2D([], [], color=METHODS[m][1], ls="--", lw=0.6, label=f"{METHODS[m][0]}, end of 5M")
                        for m in LEGEND_ORDER if any(k[1] == m for k in reference)]
        handles += [Line2D([], [], color="0.25", ls=LEVEL_STYLES[n], lw=0.8, label=f"${spec['level']} = {p:g}$")
                    for n, p in enumerate(levels) if "level_colors" not in spec]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=min(len(handles), 3),
                   frameon=False, handlelength=2.2, columnspacing=1.2)
        fig.align_ylabels(axes[:, 0])
        fig.tight_layout(h_pad=0.6, w_pad=0.5)
        suffix = f"_{page_no}" if len(pages) > 1 else ""
        path = out / f"{study}_timeseries{suffix}.pdf"
        fig.savefig(path)
        fig.savefig(path.with_suffix(".png"), dpi=200)
        plt.close(fig)
        print(f"[plot_thesis] {path}")


def frontier(study, runs, spec, out, usetex):
    tasks = sorted({r["task"] for r in runs})
    keys, levels = series_keys(runs)
    xcol, xlabel = spec["frontier_x"]
    rows = []
    for r in runs:
        df = r["df"]
        last = df[df.index > df.index.max() - 0.5]
        rows.append(dict(task=r["task"], method=r["method"], level=r["level"],
                         x=last[xcol].mean(), y=last["test/mean_return"].mean()))
    d = pd.DataFrame(rows)
    g = d.groupby(["task", "method", "level"], dropna=False).agg(
        x=("x", "mean"), y=("y", "mean"), x_se=("x", "sem"), y_se=("y", "sem")).reset_index()
    ncol = min(4, len(tasks))
    nrow = int(np.ceil(len(tasks) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(TEXT_WIDTH, 1.9 * nrow + 0.5), squeeze=False)
    for ax, task in zip(axes.flat, tasks):
        for method, (_, color, marker) in METHODS.items():
            h = g[(g.task == task) & (g.method == method)].sort_values("level")
            if h.empty:
                continue
            ax.errorbar(h.x, h.y, xerr=h.x_se.fillna(0), yerr=h.y_se.fillna(0), fmt=marker + "-", color=color, ms=4,
                        lw=1.2, capsize=1.5, elinewidth=0.7)
            for _, r in h.iterrows():  # level labels on SDH only (the baselines' levels mostly coincide)
                if method == "sdh_mpo" and not np.isnan(r.level):
                    ax.annotate(f"{r.level:g}", (r.x, r.y), textcoords="offset points", xytext=(3, 3), fontsize=7)
        if spec["targets"] == "violation_free":
            for p in levels:
                ax.axvline(1 - p, color="0.45", ls=(0, (1, 2)), lw=0.8)
        else:
            ax.axvline(spec["budget"], color="0.45", ls=(0, (1, 2)), lw=0.8)
        ax.set_title(task, pad=3)
        ax.grid(alpha=0.25, lw=0.5)
        ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.tick_params(length=2.5, pad=2)
    for ax in axes.flat[len(tasks):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel(tex(xlabel, usetex))
    for ax in axes[:, 0]:
        ax.set_ylabel(tex("test return", usetex))
    handles = [Line2D([], [], color=METHODS[m][1], marker=METHODS[m][2], ms=4, lw=1.2, label=METHODS[m][0])
               for m in LEGEND_ORDER if any(k[0] == m for k in keys)]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(handles), frameon=False)
    fig.tight_layout(h_pad=0.8, w_pad=0.6)
    path = out / f"{study}_frontier.pdf"
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)
    print(f"[plot_thesis] {path}")


def results_table(study, runs, spec, out):
    """LaTeX table (booktabs) per task and level: test return and episode cost over the last 500k transitions,
    and the training violations of the whole run; mean ± s.e. over seeds. Costs above the budget get a dagger."""
    rows = []
    for r in runs:
        df = r["df"]
        last = df[df.index > df.index.max() - 0.5]
        rows.append(dict(task=r["task"], level=r["level"], ret=last["test/mean_return"].mean(),
                         cost=last["test/cost/episode"].mean(),
                         viol=df["training/cumulative_violations"].dropna().iloc[-1] / 1e3))
    g = pd.DataFrame(rows).groupby(["task", "level"]).agg(["mean", "sem"])
    levels = sorted({r["level"] for r in runs})

    def cell(task, level, col, digits, budget=None):
        m, se = g.loc[(task, level), (col, "mean")], g.loc[(task, level), (col, "sem")]
        mark = r"$^\dagger$" if budget is not None and m > budget else ""
        return f"${m:.{digits}f} \\pm {se:.{digits}f}${mark}"

    def digits(v):
        return 0 if abs(v) >= 100 else 1

    head = " & ".join(rf"\multicolumn{{3}}{{c}}{{${spec['level']} = {p:g}$}}" for p in levels)
    rules = " ".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(levels)))
    sub = " & ".join(["return & cost & viol.\\ (k)"] * len(levels))
    lines = [r"\begin{tabular}{l" + "rrr" * len(levels) + "}", r"\toprule",
             rf" & {head} \\", rules, rf"Task & {sub} \\", r"\midrule"]
    for task in sorted({r["task"] for r in runs}):
        cells = []
        for p in levels:
            ret = g.loc[(task, p), ("ret", "mean")]
            cells += [cell(task, p, "ret", digits(ret)), cell(task, p, "cost", 1, spec["budget"]),
                      cell(task, p, "viol", 1)]
        lines.append(f"{task} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path = out / f"{study}_table.tex"
    path.write_text("\n".join(lines) + "\n")
    print(f"[plot_thesis] {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("studies", nargs="+", choices=list(STUDIES))
    parser.add_argument("--out", default="results/compare/thesis")
    parser.add_argument("--rows-per-page", type=int, default=4)
    parser.add_argument("--include-running", action="store_true")
    parser.add_argument("--no-usetex", action="store_true")
    args = parser.parse_args()
    setup(not args.no_usetex)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for study in args.studies:
        spec = STUDIES[study]
        if "studies" in spec:  # one level per study
            runs = [dict(r, level=level) for name, level in spec["studies"].items()
                    for r in load(name, args.include_running)]
            results_table(study, runs, spec, out)
        else:
            runs = load(spec.get("source", study), args.include_running)
            runs += [r for name in spec.get("include", []) for r in load(name, args.include_running)]
        runs = [r for r in runs if r["method"] not in spec.get("exclude", [])]  # methods left out of the figure
        timeseries(study, runs, STUDIES[study], out, args.rows_per_page, not args.no_usetex)
        if "frontier_x" in STUDIES[study]:
            frontier(study, runs, STUDIES[study], out, not args.no_usetex)


if __name__ == "__main__":
    main()
