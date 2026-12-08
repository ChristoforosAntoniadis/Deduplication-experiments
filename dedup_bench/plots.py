"""
Draw the results charts.

Input: the ``result.json`` files under ``reports/results/`` written by
``dedup_bench.experiment``, read with ``report.load_runs``.

Output: in ``reports/figures/``, each with one panel per dataset and every
point the mean over seeds (the numbers are in ``reports/tables/``):

- ``scores.png``: B-cubed and pairwise F1 of every method
- ``label_curve.png``: B-cubed F1 of the active learner by label budget, with
  gradient boosting on every train label as the reference
- ``cost.png``: B-cubed F1 against the runtime of tuning plus test
"""

from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.figure import Figure
import pandas as pd
import typer

from dedup_bench.config import FIGURES_DIR, RESULTS_DIR
from dedup_bench.report import load_runs

ACTIVE = "active_learning.random_forest label_budget="
REFERENCE = "supervised.hist_gradient_boosting"

# Method -> (name shown, labels it trains on), in the order of the score chart.
# The active learner is shown at its largest budget; label_curve.png has the rest.
METHODS = {
    "baselines.exact_key": ("Exact match", "none"),
    "graph_clustering.connected_components": ("Connected components", "none"),
    "graph_clustering.center": ("Center", "none"),
    "graph_clustering.merge_center": ("Merge-Center", "none"),
    "graph_clustering.markov": ("Markov", "none"),
    "graph_clustering.leiden_cpm": ("Leiden", "none"),
    "graph_clustering.hierarchical": ("Hierarchical", "none"),
    "embedding_clustering.hdbscan": ("Embedding HDBSCAN", "none"),
    "embedding_clustering.agglomerative": ("Embedding agglomerative", "none"),
    "probabilistic.splink": ("Splink", "none"),
    "probabilistic.recordlinkage_ecm": ("ECM", "none"),
    f"{ACTIVE}500": ("Active learning (500 labels)", "500 pairs"),
    "supervised.random_forest": ("Random forest", "all train pairs"),
    REFERENCE: ("Gradient boosting", "all train pairs"),
}

DATASETS = {
    "febrl3": "Febrl 3",
    "restaurants": "Restaurants",
    "abt_buy": "Abt-Buy",
    "cora": "Cora",
    "pricerunner": "PriceRunner",
    "skroutz": "Skroutz",
}

app = typer.Typer()

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
LABEL_STYLES = {"none": (BLUE, "o"), "500 pairs": (ORANGE, "s"), "all train pairs": (AQUA, "D")}


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    """
    Mean and standard deviation over seeds of the plotted columns.

    Parameters
    ----------
    runs : pd.DataFrame
        As returned by ``report.load_runs``.

    Returns
    -------
    pd.DataFrame, shape (n_datasets * n_methods, 6)
        Columns (``b_cubed_f1`` | ``pairwise_f1`` | ``seconds_total``,
        ``mean`` | ``std``), indexed by dataset and method.

    Notes
    -----
    Processing:
    1. Group by dataset and method; the sample standard deviation of a single
       seed is 0.
    """
    metrics = ["b_cubed_f1", "pairwise_f1", "seconds_total"]
    return runs.groupby(["dataset", "method"])[metrics].agg(["mean", "std"]).fillna(0.0)


def panels(datasets: list[str], title: str, height: float, **share: bool) -> tuple[Figure, list]:
    """
    An empty figure with one titled panel per dataset, three to a row.

    Parameters
    ----------
    datasets : list of str
        Datasets to draw.
    title : str
        Figure title.
    height : float
        Height of one row of panels, in inches.
    **share : bool
        ``sharex`` / ``sharey`` for ``Figure.subplots``.

    Returns
    -------
    figure : Figure
        Built without pyplot, so drawing needs no display.
    axes : list of Axes
        One per dataset, in order.

    Notes
    -----
    Processing:
    1. Lay out the panels and remove the unused ones.
    2. Style each: title, hairline grid behind the marks, no box.
    3. Number the x axis of the last panel of each column, which a shared axis
       leaves out when the panel below was removed.
    """
    rows = -(-len(datasets) // 3)
    figure = Figure(figsize=(13, height * rows + 0.9), layout="constrained", facecolor="white")
    figure.suptitle(title, x=0.01, ha="left", fontsize=14, color=INK)
    axes = list(figure.subplots(rows, 3, squeeze=False, **share).flat)
    for ax in axes[len(datasets) :]:
        ax.remove()
    for ax, dataset in zip(axes, datasets):
        ax.set_title(DATASETS.get(dataset, dataset), loc="left", fontsize=11, color=INK)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, length=0, labelsize=9)
        ax.spines[:].set_visible(False)
    axes = axes[: len(datasets)]
    for ax in axes[-3:]:
        ax.tick_params(labelbottom=True)
    return figure, axes


def add_legend(figure: Figure, ax: Axes) -> None:
    """
    One legend below all panels, from the labelled marks of one of them.

    Parameters
    ----------
    figure : Figure
        The figure.
    ax : Axes
        A panel holding every series.

    Returns
    -------
    None

    Notes
    -----
    Processing:
    1. Collect the panel's handles and place them in one row.
    """
    handles, labels = ax.get_legend_handles_labels()
    figure.legend(
        handles, labels, loc="outside lower left", ncols=len(labels), frameon=False, labelcolor=INK
    )


def label_x(axes: list[Axes], text: str) -> None:
    """
    Title the x axis of the bottom panels.

    Parameters
    ----------
    axes : list of Axes
        The figure's panels, three to a row.
    text : str
        Axis title.

    Returns
    -------
    None

    Notes
    -----
    Processing:
    1. Label the last panel of each column.
    """
    for ax in axes[-3:]:
        ax.set_xlabel(text, fontsize=10, color=MUTED)


def plot_scores(stats: pd.DataFrame, datasets: list[str]) -> Figure:
    """
    B-cubed and pairwise F1 of every method, one panel per dataset.

    Parameters
    ----------
    stats : pd.DataFrame
        As returned by ``summarise``.
    datasets : list of str
        Datasets to draw.

    Returns
    -------
    Figure

    Notes
    -----
    Processing:
    1. Give each method a row, the first at the top, with one dot per metric
       and a bar of one standard deviation each way.
    2. Write "no result" in the rows without a run.
    """
    title = "Test F1 by method (mean ± standard deviation over seeds)"
    figure, axes = panels(datasets, title, 4.2, sharex=True, sharey=True)
    for ax, dataset in zip(axes, datasets):
        rows = stats.loc[dataset].reindex(METHODS)
        for metric, name, color, marker, offset in (
            ("b_cubed_f1", "B-cubed F1", BLUE, "o", -0.14),
            ("pairwise_f1", "Pairwise F1", ORANGE, "s", 0.14),
        ):
            ax.errorbar(
                rows[metric]["mean"], [i + offset for i in range(len(rows))],
                xerr=rows[metric]["std"], fmt=marker, color=color, markersize=6, elinewidth=1.2,
                label=name,
            )  # fmt: skip
        for i, missing in enumerate(rows["b_cubed_f1"]["mean"].isna()):
            if missing:
                ax.text(0.02, i, "no result", va="center", fontsize=8, color=MUTED)
        ax.set_yticks(range(len(METHODS)), [name for name, _ in METHODS.values()])
    axes[0].set_xlim(0, 1.03)
    axes[0].set_ylim(len(METHODS) - 0.5, -0.5)
    add_legend(figure, axes[0])
    return figure


def plot_label_curve(stats: pd.DataFrame, datasets: list[str]) -> Figure:
    """
    B-cubed F1 of the active learner by label budget, one panel per dataset.

    Parameters
    ----------
    stats : pd.DataFrame
        As returned by ``summarise``.
    datasets : list of str
        Datasets to draw.

    Returns
    -------
    Figure

    Notes
    -----
    Processing:
    1. Read the budgets from the method names and draw the mean with a band of
       one standard deviation each way, cut at 1.
    2. Add the score of ``REFERENCE`` as a horizontal line.
    3. Mark every budget of any dataset on the shared x axis.
    """
    title = "Active learning: test B-cubed F1 by number of labelled pairs (band: ± 1 sd)"
    figure, axes = panels(datasets, title, 2.9, sharex=True, sharey=True)
    for ax, dataset in zip(axes, datasets):
        scores = stats.loc[dataset]["b_cubed_f1"]
        curve = scores[scores.index.str.startswith(ACTIVE)]
        curve = curve.set_axis(curve.index.str.removeprefix(ACTIVE).astype(int)).sort_index()
        low, high = curve["mean"] - curve["std"], (curve["mean"] + curve["std"]).clip(upper=1)
        ax.fill_between(curve.index, low, high, color=BLUE, alpha=0.1, linewidth=0)
        ax.plot(curve.index, curve["mean"], "o-", color=BLUE, linewidth=2, label="Active learning")
        if REFERENCE in scores.index:
            ax.axhline(
                scores.loc[REFERENCE, "mean"], color=ORANGE, linewidth=2,
                label="Gradient boosting on all train pairs",
            )  # fmt: skip
        ax.set_xscale("log")
        ax.minorticks_off()
    methods = stats.index.unique("method")
    budgets = sorted(int(m.removeprefix(ACTIVE)) for m in methods if m.startswith(ACTIVE))
    axes[0].set_xticks(budgets, [str(budget) for budget in budgets])
    label_x(axes, "Labelled pairs (log scale)")
    add_legend(figure, axes[0])
    return figure


def plot_cost(stats: pd.DataFrame, datasets: list[str]) -> Figure:
    """
    B-cubed F1 against runtime, one panel per dataset.

    Parameters
    ----------
    stats : pd.DataFrame
        As returned by ``summarise``.
    datasets : list of str
        Datasets to draw.

    Returns
    -------
    Figure

    Notes
    -----
    Processing:
    1. Draw one mark per method, styled by the labels it trains on.
    2. Name the best method of each panel: the fastest of those with the
       highest score to three decimals.
    """
    title = "Test B-cubed F1 against runtime per seed (tuning and test); best method named"
    figure, axes = panels(datasets, title, 3.3)
    for ax, dataset in zip(axes, datasets):
        rows = stats.loc[dataset].reindex(METHODS).dropna()
        points = pd.DataFrame(
            {"seconds": rows["seconds_total"]["mean"], "f1": rows["b_cubed_f1"]["mean"]}
        )
        needs = points.index.map(lambda method: METHODS[method][1])
        for need, (color, marker) in LABEL_STYLES.items():
            group = points[needs == need]
            ax.plot(
                group["seconds"], group["f1"], marker, color=color, markersize=8,
                markeredgecolor="white", label=f"Training labels: {need}",
            )  # fmt: skip
        ax.set_xscale("log")
        ax.minorticks_off()
        ax.xaxis.set_major_formatter("{x:g}")
        ax.margins(x=0.12, y=0.18)
        best = points[points["f1"].round(3) == points["f1"].round(3).max()]["seconds"].idxmin()
        seconds, f1 = points.loc[best]
        # Write towards the panel's middle: left of marks past the centre of the log axis.
        past_centre = seconds**2 > points["seconds"].min() * points["seconds"].max()
        ax.annotate(
            METHODS[best][0], (seconds, f1), xytext=(0, 8), textcoords="offset points",
            ha="right" if past_centre else "left", fontsize=9, color=INK,
        )  # fmt: skip
    label_x(axes, "Seconds (log scale)")
    add_legend(figure, axes[0])
    return figure


CHARTS = {"scores": plot_scores, "label_curve": plot_label_curve, "cost": plot_cost}


@app.command()
def main(results_dir: Path = RESULTS_DIR, figures_dir: Path = FIGURES_DIR) -> None:
    """
    Draw every chart from the saved results.

    \f
    Parameters
    ----------
    results_dir : Path
        Where the runs' ``result.json`` files are.
    figures_dir : Path
        Where the charts go.

    Returns
    -------
    None
        Writes ``<chart>.png`` for each of ``CHARTS``.

    Notes
    -----
    Processing:
    1. Load and summarise the runs.
    2. Draw the datasets that have results, in the order of ``DATASETS``.
    """
    stats = summarise(load_runs(results_dir))
    found = stats.index.unique("dataset")
    datasets = [d for d in DATASETS if d in found]
    figures_dir.mkdir(parents=True, exist_ok=True)
    for name, draw in CHARTS.items():
        draw(stats, datasets).savefig(figures_dir / f"{name}.png", dpi=150)


if __name__ == "__main__":
    app()
