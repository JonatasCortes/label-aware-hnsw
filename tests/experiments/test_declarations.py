"""The declarations in ``experiments/`` are the plan of PLANNING.md §5.6, and every name they use exists."""

from pathlib import Path
from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray

from src.datasets import Dataset, order_names, source, source_names, transform, transform_names
from src.protocol import Condition, Experiment, load_experiments

DECLARATIONS = Path(__file__).resolve().parents[2] / "experiments"
CALIBRATION_SEED = 900_001


@pytest.fixture(scope="module")
def experiments() -> dict[str, Experiment]:
    return {experiment.name: experiment for experiment in load_experiments(DECLARATIONS)}


def test_the_plan_is_declared_in_priority_order(experiments: dict[str, Experiment]) -> None:
    assert [experiment.name for experiment in load_experiments(DECLARATIONS)] == [
        "main_inaturalist", "order_policy", "imbalance_cifar100", "separation_synthetic",
        "base_size_inaturalist", "classes_inaturalist", "order_index", "sensitivity_m"]
    builds = {name: len(experiment.builds()) for name, experiment in experiments.items()}
    assert builds == {"main_inaturalist": 35, "imbalance_cifar100": 150, "separation_synthetic": 100,
                      "classes_inaturalist": 45, "base_size_inaturalist": 10, "order_policy": 0,
                      "order_index": 12, "sensitivity_m": 12}
    assert len(experiments["order_policy"].simulations()) == 450
    assert [name for name, experiment in experiments.items() if experiment.droppable] == ["sensitivity_m"]


def test_base_size_adds_no_build(experiments: dict[str, Experiment]) -> None:
    main = {build.build_key for build in experiments["main_inaturalist"].builds()}
    assert {build.build_key for build in experiments["base_size_inaturalist"].builds()} <= main
    unique = {build.build_key for experiment in experiments.values() for build in experiment.builds()}
    assert len(unique) == 354


def test_every_name_is_registered(experiments: dict[str, Experiment]) -> None:
    for experiment in experiments.values():
        assert set(experiment.orders) <= set(order_names()), experiment.name
        for condition in experiment.conditions:
            assert condition.dataset in source_names(), experiment.name
            assert condition.transform in transform_names(), experiment.name


def stand_in(condition: Condition) -> Dataset:
    """A dataset the condition's transformation accepts: the real generator, or labels only."""
    generator = np.random.default_rng(0)
    if condition.dataset == "synthetic":
        return source("synthetic").load(Path(), generator, **condition.dataset_params)
    classes = 4000 if condition.transform == "stratified_classes" else 100
    labels = np.concatenate([np.repeat(np.arange(classes), 500), np.repeat(np.arange(classes), 3)])
    is_query = np.arange(len(labels)) >= classes * 500
    return Dataset(condition.dataset, np.zeros((len(labels), 1), np.float32), labels.astype(np.int64),
                   is_query, "stand-in")


def test_every_transformation_accepts_its_parameters(experiments: dict[str, Experiment]) -> None:
    conditions = {condition for experiment in experiments.values() for condition in experiment.conditions}
    for condition in conditions:
        selection = transform(condition.transform)(stand_in(condition), np.random.default_rng(1),
                                                   **condition.transform_params)
        assert len(selection.base_ids) > 0 and len(selection.query_ids) > 0, condition.label


def macro_purity(spread: float) -> float:
    """Macro normalised purity@10 of exact cosine search on the ratio-100 base (PLANNING.md §5.2)."""
    generator = np.random.default_rng(CALIBRATION_SEED)
    dataset = source("synthetic").load(Path(), generator, spread=spread)
    selection = transform("matched_long_tail")(dataset, generator, ratio=100, total=10_899)
    base = dataset.vectors[selection.base_ids]
    queries = dataset.vectors[selection.query_ids]
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    top = np.argpartition(-(queries @ base.T), 10, axis=1)[:, :10]
    base_labels = dataset.labels[selection.base_ids]
    query_labels = dataset.labels[selection.query_ids]
    same = (base_labels[top] == query_labels[:, np.newaxis]).sum(axis=1)
    purity: NDArray[np.float64] = same / np.minimum(10, np.bincount(base_labels)[query_labels])
    # bincount with weights has no typed overload in NumPy's stubs.
    per_class = cast(NDArray[np.float64], np.bincount(query_labels, weights=purity)) / np.bincount(query_labels)
    return float(np.mean(per_class))


def test_synthetic_spreads_reach_the_target_separations(experiments: dict[str, Experiment]) -> None:
    spreads = [condition.dataset_params["spread"]
               for condition in experiments["separation_synthetic"].conditions]
    assert macro_purity(spreads[0]) == pytest.approx(0.90, abs=0.03)
    assert macro_purity(spreads[1]) == pytest.approx(0.35, abs=0.03)
