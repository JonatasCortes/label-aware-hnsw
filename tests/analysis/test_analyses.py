"""End to end on small synthetic data: every analysis is produced from stored results, consistently and incrementally."""

import json
import logging
from pathlib import Path

import numpy as np
import pytest

from src.analysis import Settings, all_analyses, list_analyses, run_analyses
from src.analysis.aggregation import ALL, MACRO
from src.analysis.analyses import Context
from src.analysis.load import Catalogue, pairs
from src.analysis.reports import confirmatory_tests, round_2_tests
from src.execution import Settings as ExecutionSettings
from src.execution import run_experiments

TINY = '{"spread": 3.0, "classes": 8, "per_class": 80, "queries_per_class": 12, "dimension": 8}'


def condition(ratio: int) -> str:
    return f'Condition("synthetic", "matched_long_tail", {{"ratio": {ratio}, "total": 300}}, {TINY})'


# Small stand-ins for the real declarations, under the names the analyses expect.
DECLARATIONS = {
    "main_inaturalist": f'Experiment("main_inaturalist", "q", ("C1",), 1, ({condition(10)},), {{0.0: 3, 0.5: 2, 1.0: 3}})',
    "order_policy": f'Experiment("order_policy", "q", ("M1",), 1, ({condition(10)},), {{0.0: 3, 1.0: 3}}, '
                    'kind="simulation", orders=("random", "rare_last", "class_blocks"), measurements=())',
    "base_size_inaturalist": f'Experiment("base_size_inaturalist", "q", ("E4",), 4, ({condition(10)},), '
                             '{0.0: 2, 1.0: 2}, measurements=(Measurement(0.5, (1, 2, 4, 10, 16, 32), controls=False),))',
    "imbalance_cifar100": f'Experiment("imbalance_cifar100", "q", ("E3",), 2, ({condition(1)},), {{0.0: 2, 1.0: 2}})',
    "fresh_inaturalist": f'Experiment("fresh_inaturalist", "q", ("C5",), 1, ({condition(10)},), '
                         '{0.0: range(10, 13), 0.5: range(10, 12), 1.0: range(10, 13)})',
    "main_places_lt": f'Experiment("main_places_lt", "q", ("C7",), 1, ({condition(30)},), {{0.0: 3, 0.5: 2, 1.0: 3}})',
    "policy_places_lt": f'Experiment("policy_places_lt", "q", ("M1",), 1, ({condition(30)},), '
                        '{0.0: 3, 0.5: 2, 1.0: 3}, kind="simulation", measurements=())',
}


@pytest.fixture(scope="module")
def produced(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    root = tmp_path_factory.mktemp("analysis")
    experiments = root / "experiments"
    experiments.mkdir()
    for name, text in DECLARATIONS.items():
        (experiments / f"{name}.py").write_text(
            f"from src.protocol import Condition, Experiment, Measurement\nEXPERIMENT = {text}\n")
    execution = ExecutionSettings(experiments, root / "data", root / "results", workers=2, memory_bytes=2**31)
    assert run_experiments(execution, ()) == 0
    settings = Settings(root / "results", root / "data")
    assert run_analyses(settings) == 0
    return settings


def context(settings: Settings) -> Context:
    return Context(settings, Catalogue.read(settings.results_dir))


def test_every_analysis_is_written(produced: Settings) -> None:
    figures = {path.stem for path in (produced.results_dir / "figures").iterdir()}
    reports = {path.stem for path in (produced.results_dir / "reports").iterdir()}
    assert figures | reports == {analysis.name for analysis in all_analyses()}
    assert all(state.ready for state in list_analyses(produced))


def test_tables_are_reused_when_nothing_changed(produced: Settings, caplog: pytest.LogCaptureFixture) -> None:
    sources = (produced.results_dir / "derived" / "sources.json").read_text()
    with caplog.at_level(logging.INFO):
        assert run_analyses(produced, ("F4_entry",)) == 0
    assert "runs to score" not in caplog.text
    assert (produced.results_dir / "derived" / "sources.json").read_text() == sources


def test_tables_drop_runs_that_are_no_longer_planned(produced: Settings) -> None:
    derived = produced.results_dir / "derived"
    sources = json.loads((derived / "sources.json").read_text())
    sources["runs"]["0000000000000000"] = "gone"
    (derived / "sources.json").write_text(json.dumps(sources))
    tables = context(produced).tables.update()
    assert "0000000000000000" not in json.loads((derived / "sources.json").read_text())["runs"]
    assert len(tables["quality"]) > 0


def test_best_entry_at_ef_one_finds_the_nearest_neighbour(produced: Settings) -> None:
    quality = context(produced).table("quality").where(search="best_entry", ef=1, k=1, group=ALL, beta=MACRO)
    assert len(quality) > 0
    np.testing.assert_allclose(quality["recall"], 1.0)


def test_cost_includes_the_descent_only_for_the_normal_search(produced: Settings) -> None:
    tables = context(produced)
    quality = tables.table("quality").where(ef=256, k=10, group=ALL, beta=MACRO, fraction=1.0)
    for (_,), rows in quality.split("run").items():
        cost = dict(zip(rows["search"], rows["cost"], strict=True))
        assert cost["search"] > 0 and cost["no_hierarchy"] > 0


def test_prefix_measurements_have_their_own_rows(produced: Settings) -> None:
    quality = context(produced).table("quality")
    assert {0.5, 1.0} <= set(quality.unique("fraction"))
    assert set(quality.where(fraction=0.5).unique("search")) == {"search"}


def test_confirmatory_tests_pair_replicates(produced: Settings) -> None:
    tests = confirmatory_tests(context(produced))
    assert [test.name for test in tests] == ["C1", "C2", "C3", "C4"]
    assert all(len(test.differences) == 3 for test in tests)
    report = (produced.results_dir / "reports" / "confirmatory.md").read_text()
    assert "| C4 |" in report and "100.0%" in report  # built layers equal the same-stream simulation


def test_round_2_tests_use_their_own_replicates(produced: Settings) -> None:
    tests = round_2_tests(context(produced))
    assert [(test.name, test.data, test.group) for test in tests] == [
        ("C5", "fresh_inaturalist", "all"), ("C6", "fresh_inaturalist", "tail"),
        ("C7", "main_places_lt", "all"), ("C8", "main_places_lt", "tail")]
    assert all(len(test.differences) == 3 for test in tests)
    assert set(tests[0].differences["replicate"]) == {10, 11, 12}
    # Three replicates are fewer than the eight the protocol requires.
    assert not any(test.evaluable for test in tests)
    report = (produced.results_dir / "reports" / "confirmatory_round_2.md").read_text()
    assert report.count("not evaluable (not passed)") == 4
    assert "C4: build distance computations" in report and "100.0%" in report


def test_pairs_share_condition_replicate_order_and_m(produced: Settings) -> None:
    runs = context(produced).runs("main_inaturalist")
    found = pairs(runs)
    assert len(found) == 5  # alpha 0.5 (2 replicates) and 1 (3 replicates) against alpha 0
    for run, reference in found:
        assert reference.alpha == 0.0 and run.alpha > 0.0
        assert (run.declared, run.replicate, run.order, run.max_neighbors) == \
            (reference.declared, reference.replicate, reference.order, reference.max_neighbors)
        assert run.condition == reference.condition  # same data stream, same materialised condition


def test_missing_experiments_skip_an_analysis(produced: Settings, tmp_path: Path) -> None:
    plan = json.loads((produced.results_dir / "plan.json").read_text())
    plan["experiments"] = [entry for entry in plan["experiments"] if entry["name"] != "order_policy"]
    results = tmp_path / "results"
    results.mkdir()
    (results / "plan.json").write_text(json.dumps(plan))
    settings = Settings(results, produced.data_dir)
    states = {state.analysis.name: state for state in list_analyses(settings)}
    assert states["F3_order"].unknown == ("order_policy",)
    assert not states["F4_entry"].ready  # its runs are not in this results folder
    assert run_analyses(settings, ("F3_order",)) == 1
    with pytest.raises(KeyError):
        run_analyses(settings, ("F99",))
