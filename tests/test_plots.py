import json
from pathlib import Path

import pandas as pd
import pytest

from dedup_bench import experiment, plots


def runs_frame() -> pd.DataFrame:
    rows = [
        ("cora", "graph_clustering.center", 0, 0.5, 0.2, 10.0),
        ("cora", "graph_clustering.center", 1, 0.7, 0.4, 30.0),
        ("cora", f"{plots.ACTIVE}25", 0, 0.6, 0.3, 5.0),
        ("cora", f"{plots.ACTIVE}500", 0, 0.9, 0.8, 50.0),
        ("cora", f"{plots.ACTIVE}100", 0, 0.8, 0.7, 20.0),
        ("cora", plots.REFERENCE, 0, 0.95, 0.9, 100.0),
    ]
    columns = ["dataset", "method", "seed", "b_cubed_f1", "pairwise_f1", "seconds_total"]
    return pd.DataFrame(rows, columns=columns)


def test_every_benchmark_method_has_a_row() -> None:
    plotted = {name.split(" ")[0] for name in plots.METHODS}
    assert plotted == set(experiment.METHODS)
    budgets = [setting["label_budget"] for setting in experiment.factor_settings(
        "active_learning.random_forest"
    )]  # fmt: skip
    assert f"{plots.ACTIVE}{max(budgets)}" in plots.METHODS


def test_summarise_hand_computed() -> None:
    stats = plots.summarise(runs_frame())
    center = stats.loc[("cora", "graph_clustering.center")]
    # 0.5 and 0.7: mean 0.6, sample standard deviation sqrt(0.02) = 0.1414.
    assert center["b_cubed_f1"].tolist() == pytest.approx([0.6, 0.02**0.5])
    assert center["seconds_total", "mean"] == 20.0
    assert stats.loc[("cora", plots.REFERENCE)]["b_cubed_f1", "std"] == 0.0


def test_label_curve_orders_budgets_by_value() -> None:
    figure = plots.plot_label_curve(plots.summarise(runs_frame()), ["cora"])
    curve = figure.axes[0].lines[0]
    assert curve.get_xdata().tolist() == [25, 100, 500]
    assert curve.get_ydata().tolist() == [0.6, 0.8, 0.9]


def test_label_curve_keeps_its_axis_when_a_dataset_has_no_active_learning() -> None:
    cora = runs_frame()
    others = [cora[cora["method"] == plots.REFERENCE].assign(dataset=d) for d in "abcd"]
    stats = plots.summarise(pd.concat([cora, *others]))
    figure = plots.plot_label_curve(stats, ["cora", *"abcd"])
    figure.draw_without_rendering()
    for ax in figure.axes:
        assert ax.get_xticks().tolist() == [25, 100, 500]
    # Five panels: the third has none below it, so it must number its own axis.
    numbered = [ax.xaxis.get_major_ticks()[0].label1.get_visible() for ax in figure.axes]
    assert numbered == [False, False, True, True, True]


def test_main_writes_every_chart(tmp_path: Path) -> None:
    for run in runs_frame().to_dict("records"):
        method, _, budget = run["method"].partition(" label_budget=")
        result = {
            "dataset": run["dataset"],
            "method": method,
            "seed": run["seed"],
            "fixed": {"label_budget": int(budget)} if budget else {},
            "test": {k: run[k] for k in ("b_cubed_f1", "pairwise_f1")},
            "seconds_total": run["seconds_total"],
            "peak_mb": 1,
            "git_commit": "abc",
            "git_dirty": False,
        }
        folder = tmp_path / "results" / f"{method}{budget}" / str(run["seed"])
        folder.mkdir(parents=True)
        (folder / "result.json").write_text(json.dumps(result), "utf-8")
    plots.main(tmp_path / "results", tmp_path / "figures")
    written = {path.name for path in (tmp_path / "figures").iterdir()}
    assert written == {"scores.png", "label_curve.png", "cost.png"}
