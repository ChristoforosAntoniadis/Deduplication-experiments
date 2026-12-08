"""
Smoke test: run every method of the benchmark once on small datasets.

This checks that the environment works (compiled dependencies, model
downloads, library APIs) with the code the benchmark itself uses. It is not a
benchmark: nothing is tuned, each hyperparameter is the middle candidate of
its list or range in ``configs/models.json``. The embedding methods run once
per embedding model, because the models load with different libraries.

Input: prepared datasets (``make data``), by default Febrl 3 and the
restaurants. Their candidate pairs for ``SEED`` are built if missing.

Output: a table on the console with the runtime, peak memory, number of
clusters and test scores of every dataset and method. The exit code is 1 if
any method failed. Every method runs in its own Python process, so its memory
is released before the next one starts and a crash does not stop the others.
"""

from dataclasses import replace
import json
import subprocess
import sys
import time
from typing import Annotated, Any

from loguru import logger
import pandas as pd
import typer

from dedup_bench.blocking.candidates import build_candidates, candidates_dir
from dedup_bench.config import MODELS_CONFIG
from dedup_bench.experiment import METHODS, PeakMemory, evaluate_clusters, load_splits
from dedup_bench.tuning import candidates, parse_space

app = typer.Typer()

SEED = 0
DATASETS = ("febrl3", "restaurants")


def middle_settings(method: str) -> list[dict[str, Any]]:
    """
    The middle candidate of each of a method's hyperparameters, per embedding model.

    Parameters
    ----------
    method : str
        Key of ``METHODS``.

    Returns
    -------
    list of dict
        Hyperparameter to value; for an even number of candidates, the later
        of the two in the middle. One dict per ``model_name`` for methods that
        have one, otherwise a single dict.

    Notes
    -----
    Processing:
    1. Expand each list or range of the method's search space and index its
       midpoint.
    2. Repeat the setting for every ``model_name``.
    """
    section, model = method.split(".")
    space = parse_space(json.loads(MODELS_CONFIG.read_text("utf-8"))[section][model])
    options = {name: candidates(spec) for name, spec in space.items()}
    middle = {name: values[len(values) // 2] for name, values in options.items()}
    if "model_name" not in options:
        return [middle]
    return [{**middle, "model_name": name} for name in options["model_name"]]


@app.command()
def check(
    dataset: Annotated[str, typer.Argument(help="Dataset to run on.")],
    method: Annotated[str, typer.Argument(help="Method, as <section>.<model>.")],
) -> None:
    """
    Run one method in this process and print its scores as JSON (used by ``run``).

    \f
    Parameters
    ----------
    dataset : str
        Dataset name.
    method : str
        Key of ``METHODS``.

    Returns
    -------
    None
        Prints one JSON object as the last line.

    Notes
    -----
    Processing:
    1. Run the method on the test split with each of ``middle_settings``.
    2. Print the runtime and peak memory of all of them, and the cluster count
       and F1 scores of the last.
    """
    splits = load_splits(dataset, SEED)
    test = splits["test"]
    start = time.perf_counter()
    with PeakMemory() as memory:
        for setting in middle_settings(method):
            prediction = METHODS[method](splits["train"], replace(test, truth=None), setting, SEED)
    seconds = time.perf_counter() - start
    scores = evaluate_clusters(prediction.clusters.astype(str), test.truth)
    row = {
        "seconds": round(seconds, 1),
        "peak_mb": round(memory.peak_mb),
        "n_clusters": scores["n_clusters"],
        "b_cubed_f1": round(scores["b_cubed_f1"], 3),
        "pairwise_f1": round(scores["pairwise_f1"], 3),
    }
    print("\n" + json.dumps(row), flush=True)


def run_isolated(dataset: str, method: str, timeout: float) -> dict[str, Any]:
    """
    Run ``check`` in a fresh Python process.

    Parameters
    ----------
    dataset, method : str
        See ``check``.
    timeout : float
        Seconds after which the process is killed.

    Returns
    -------
    dict
        The row ``check`` printed plus ``status``: ``ok``, or why it failed.

    Notes
    -----
    Processing:
    1. Run the command; its log goes to the console, its output is captured.
    2. Parse the last line, or report the timeout or exit code.
    """
    command = [sys.executable, "-m", "dedup_bench.smoke", "check", dataset, method]
    try:
        done = subprocess.run(
            command, stdout=subprocess.PIPE, encoding="utf-8", timeout=timeout, check=False
        )
    except subprocess.TimeoutExpired:
        return {"status": f"FAILED: timed out after {timeout:.0f} s"}
    if done.returncode:
        return {"status": f"FAILED: exit code {done.returncode}"}
    return {**json.loads(done.stdout.splitlines()[-1]), "status": "ok"}


@app.command()
def run(
    datasets: Annotated[
        list[str] | None, typer.Argument(help="Datasets (default: febrl3 restaurants).")
    ] = None,
    methods: Annotated[
        list[str] | None, typer.Option("--method", help="Methods (repeatable; default: all).")
    ] = None,
    timeout: Annotated[float, typer.Option(help="Seconds allowed per method.")] = 1800,
) -> None:
    """
    Run every method once, each in its own process, and print a results table.

    \f
    Parameters
    ----------
    datasets : list of str or None
        Datasets; None means ``DATASETS``.
    methods : list of str or None
        Keys of ``METHODS``; None means all.
    timeout : float, default 1800
        Seconds allowed per method before it is killed.

    Returns
    -------
    None
        Prints one row per dataset and method.

    Raises
    ------
    typer.Exit
        With code 1 if any method failed.

    Notes
    -----
    Processing:
    1. Build the missing candidate pairs of each dataset.
    2. Run every method with ``run_isolated`` and print the table.
    """
    rows = []
    for dataset in datasets or DATASETS:
        if not (candidates_dir(dataset, SEED) / "blocking.json").exists():
            build_candidates(dataset, SEED)
        for method in methods or METHODS:
            logger.info(f"{dataset}: {method}")
            row = run_isolated(dataset, method, timeout)
            rows.append({"dataset": dataset, "method": method, **row})
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    if (table["status"] != "ok").any():
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
