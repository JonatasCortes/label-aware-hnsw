"""End to end on small synthetic data: jobs run once, results are consistent, and old results are never mixed in."""

import json
from pathlib import Path

import numpy as np
import pytest

from src.datasets import Dataset, Selection
from src.execution import Settings, list_status, load_arrays, read_manifest, run_experiments
from src.execution.conditions import MISSING_ID, condition_identity, exact_neighbors
from src.execution.plan import merge_measurements
from src.execution.plan import RunJob
from src.execution.scheduler import _run_builds, plan_all  # pyright: ignore[reportPrivateUsage]
from src.execution.storage import CONDITIONS, JOBS, job_directory
from src.protocol import Measurement
from tests.execution import workers

DECLARATION = '''from src.protocol import Condition, Experiment, Measurement
TINY = {{"spread": 3.0, "classes": 6, "per_class": 70, "queries_per_class": 10, "dimension": 8}}
EXPERIMENT = Experiment(
    "{name}", "q", ("E1",), {priority},
    (Condition("synthetic", "matched_long_tail", {{"ratio": 10, "total": 200}}, TINY),),
    {replicates}, kind="{kind}", max_neighbors=(4,), orders={orders},
    measurements={measurements}, pilot={pilot})
'''


def declare(directory: Path, name: str, priority: int = 1, replicates: str = "{0.0: 2, 1.0: 2}",
            kind: str = "index", orders: str = '("random",)', pilot: str = "()",
            measurements: str = "(Measurement(0.5, (1, 4), controls=False), Measurement(1.0, (1, 4, 16)))") -> None:
    (directory / f"{name}.py").write_text(DECLARATION.format(
        name=name, priority=priority, replicates=replicates, kind=kind, orders=orders,
        measurements=measurements if kind == "index" else "()", pilot=pilot))


@pytest.fixture(scope="module")
def finished(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    root = tmp_path_factory.mktemp("execution")
    experiments = root / "experiments"
    experiments.mkdir()
    declare(experiments, "builds", pilot="(0.0,)")
    declare(experiments, "prefix_only", priority=2, replicates="{0.0: 1}",
            measurements="(Measurement(0.5, (2,), controls=False),)")
    declare(experiments, "simulations", kind="simulation", orders='("random", "class_blocks")')
    settings = Settings(experiments, root / "data", root / "results", workers=2, memory_bytes=2**31)
    assert run_experiments(settings, ()) == 0
    return settings


def build_outputs(settings: Settings, alpha: float, replicate: int) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    plan = plan_all(settings)
    run = next(run for run in plan.runs if run.is_build and run.spec.alpha == alpha
               and run.spec.replicate == replicate)
    directory = job_directory(settings.results_dir, JOBS, run.identity)
    manifest = read_manifest(directory)
    assert manifest is not None
    return load_arrays(directory), manifest


def condition_outputs(settings: Settings, replicate: int) -> dict[str, np.ndarray]:
    run = next(run for run in plan_all(settings).runs if run.spec.replicate == replicate)
    return load_arrays(job_directory(settings.results_dir, CONDITIONS, run.condition.identity))


def test_every_job_completes_once(finished: Settings) -> None:
    statuses = {entry.experiment.name: (entry.done, entry.runs) for entry in list_status(finished)}
    assert statuses == {"builds": (4, 4), "prefix_only": (1, 1), "simulations": (8, 8)}
    assert run_experiments(finished, ()) == 0
    assert len(list((finished.results_dir / JOBS).iterdir())) == 12


def test_measurements_of_shared_builds_are_united(finished: Settings) -> None:
    arrays, manifest = build_outputs(finished, 0.0, 0)
    fractions = [m["fraction"] for m in manifest["spec"]["measurements"]]  # type: ignore[index]
    assert fractions == [0.5, 1.0]
    assert manifest["spec"]["measurements"][0]["ef_grid"] == [1, 2, 4]  # type: ignore[index]
    assert "m0_search_ids" in arrays and "m0_no_hierarchy_ids" not in arrays
    assert "m1_best_entry_ids" in arrays and "m1_exact_ids" not in arrays


def test_answers_are_consistent_with_the_exact_ones(finished: Settings) -> None:
    arrays, _ = build_outputs(finished, 1.0, 1)
    condition = condition_outputs(finished, 1)
    exact_ids, exact_distances = condition["exact_ids"], condition["exact_distances"]
    best = arrays["m1_best_entry_ids"][0, :, 0]
    np.testing.assert_array_equal(best, exact_ids[:, 0])
    assert not any(key.endswith("_distances") and "exact" not in key and "entry_distances" not in key
                   for key in arrays)
    entry_distances = arrays["m1_entry_distances"]
    assert (entry_distances >= exact_distances[:, 0]).all()
    found = arrays["m1_search_ids"][-1]
    recall = np.mean([len(set(row) & set(true[:10])) / 10 for row, true in zip(found, exact_ids)])
    assert recall > 0.9
    inserted = set(arrays["node_ids"][:len(arrays["m0_top_layers"])].tolist())
    assert set(arrays["m0_exact_ids"].ravel().tolist()) - {MISSING_ID} <= inserted
    assert set(arrays["m0_search_ids"].ravel().tolist()) - {MISSING_ID} <= inserted


def test_ids_are_in_dataset_numbering(finished: Settings) -> None:
    arrays, _ = build_outputs(finished, 0.0, 0)
    base_ids = condition_outputs(finished, 0)["base_ids"]
    np.testing.assert_array_equal(np.sort(arrays["node_ids"]), base_ids)
    np.testing.assert_array_equal(arrays["node_ids"], base_ids[arrays["permutation"]])
    assert set(arrays["m1_search_ids"].ravel().tolist()) - {MISSING_ID} <= set(base_ids.tolist())


def test_simulation_draws_the_same_layers_as_the_build(finished: Settings) -> None:
    arrays, _ = build_outputs(finished, 1.0, 0)
    simulation = next(run for run in plan_all(finished).runs if not run.is_build
                      and run.spec.alpha == 1.0 and run.spec.replicate == 0 and run.spec.order == "random")
    promoted = load_arrays(job_directory(finished.results_dir, JOBS, simulation.identity))["promoted"]
    top_layers = arrays["m1_top_layers"]
    assert promoted.shape[1] == max(1, int(top_layers.max()))
    for layer in range(1, int(top_layers.max()) + 1):
        assert int((top_layers >= layer).sum()) == int(promoted[:, layer - 1].sum())


def test_alphas_of_a_replicate_share_data_and_order(finished: Settings) -> None:
    zero, zero_manifest = build_outputs(finished, 0.0, 1)
    one, one_manifest = build_outputs(finished, 1.0, 1)
    np.testing.assert_array_equal(zero["node_ids"], one["node_ids"])
    assert zero_manifest["seeds"] == one_manifest["seeds"]
    assert zero_manifest["condition_identity"] == one_manifest["condition_identity"]


def test_stale_results_stop_the_run(finished: Settings) -> None:
    run = next(run for run in plan_all(finished).runs if run.is_build)
    manifest_path = job_directory(finished.results_dir, JOBS, run.identity) / "manifest.json"
    original = manifest_path.read_text()
    manifest = json.loads(original)
    manifest["fingerprint"] = "older"
    manifest_path.write_text(json.dumps(manifest))
    try:
        with pytest.raises(RuntimeError, match="stale"):
            run_experiments(finished, ())
    finally:
        manifest_path.write_text(original)


def test_pilot_selects_only_pilot_builds(finished: Settings) -> None:
    pilots = plan_all(finished).pilot_runs(["builds"])
    assert [(run.spec.alpha, run.spec.replicate) for run in pilots] == [(0.0, 0)]


def test_measurements_merge_by_fraction() -> None:
    merged = merge_measurements([Measurement(1.0, (1, 4), False), Measurement(0.5, (2,), False),
                                 Measurement(1.0, (2, 4), True)])
    assert merged == (Measurement(0.5, (2,), False), Measurement(1.0, (1, 2, 4), True))


def test_exact_neighbors_sort_all_distances_and_break_ties_by_id() -> None:
    generator = np.random.default_rng(0)
    base = generator.normal(size=(300, 6)).astype(np.float32)
    base[150] = base[20]
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    queries = np.vstack([base[20], generator.normal(size=(9, 6))]).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    ids, distances = exact_neighbors(base, queries, 12)
    reference = 1.0 - queries.astype(np.float64) @ base.astype(np.float64).T
    expected = np.lexsort((np.broadcast_to(np.arange(300), reference.shape), reference), axis=1)[:, :12]
    np.testing.assert_array_equal(ids, expected)
    assert ids[0, 0] == 20 and ids[0, 1] == 150
    assert (np.diff(distances, axis=1) >= 0).all()


def test_condition_identity_follows_content_only() -> None:
    labels = np.arange(10, dtype=np.int64)
    dataset = Dataset("d", np.zeros((10, 2), np.float32), labels, labels >= 8, "abc")
    first = condition_identity(dataset, Selection(np.arange(8, dtype=np.int32), np.array([8, 9], np.int32)))
    same = condition_identity(dataset, dataset.split())
    other = condition_identity(dataset, Selection(np.arange(7, dtype=np.int32), np.array([8, 9], np.int32)))
    assert first == same != other


@pytest.fixture
def planned(tmp_path: Path) -> tuple[Settings, list[RunJob]]:
    experiments = tmp_path / "experiments"
    experiments.mkdir()
    declare(experiments, "builds")
    settings = Settings(experiments, tmp_path / "data", tmp_path / "results", workers=2, memory_bytes=2**31)
    settings.results_dir.mkdir()
    return settings, [run for run in plan_all(settings).runs if run.is_build]


def test_builds_of_a_dead_worker_run_again(planned: tuple[Settings, list[RunJob]]) -> None:
    settings, runs = planned
    assert _run_builds(settings, runs, workers.die_on_first_attempt) == 0
    assert len(list(settings.results_dir.glob("attempted_*"))) == len(runs)


def test_a_build_that_always_kills_its_worker_fails(planned: tuple[Settings, list[RunJob]]) -> None:
    settings, runs = planned
    assert _run_builds(settings, runs[:1], workers.always_die) == 1
