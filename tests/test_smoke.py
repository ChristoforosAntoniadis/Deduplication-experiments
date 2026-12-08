import pytest
import typer

from dedup_bench import smoke


def test_middle_settings_resolve_lists_and_ranges() -> None:
    # The threshold range 0.3 to 0.95 in steps of 0.05 has 14 points; the later
    # middle one is the 8th, 0.65.
    settings = smoke.middle_settings("graph_clustering.connected_components")
    assert settings == [{"threshold": pytest.approx(0.65)}]
    assert smoke.middle_settings("baselines.exact_key") == [{"token_sort": True}]


@pytest.mark.parametrize("model", ["hdbscan", "agglomerative"])
def test_middle_settings_cover_both_embedding_libraries(model: str) -> None:
    settings = smoke.middle_settings(f"embedding_clustering.{model}")
    assert {s["model_name"].split("/")[0] for s in settings} == {
        "sentence-transformers",
        "minishlab",
    }


def test_run_isolated_reports_a_crash() -> None:
    assert smoke.run_isolated("no_such_dataset", "baselines.exact_key", 120) == {
        "status": "FAILED: exit code 1"
    }


@pytest.mark.parametrize("status, fails", [("ok", False), ("FAILED: exit code 1", True)])
def test_run_fails_if_any_method_failed(
    monkeypatch: pytest.MonkeyPatch, status: str, fails: bool
) -> None:
    monkeypatch.setattr(smoke, "build_candidates", lambda dataset, seed: None)
    monkeypatch.setattr(
        smoke, "run_isolated", lambda d, m, t: {"status": status if m == "b" else "ok"}
    )
    if fails:
        with pytest.raises(typer.Exit) as stopped:
            smoke.run(["d"], ["a", "b"], 1)
        assert stopped.value.exit_code == 1
    else:
        smoke.run(["d"], ["a", "b"], 1)
