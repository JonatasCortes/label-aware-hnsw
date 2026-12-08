"""The level policy matches its mathematical specification."""

import math

import numpy as np
import pytest

from src.core import LabelAwarePolicy
from src.core.types import IdArray, Labels


def reference_layers(labels: Labels, alpha: float, max_neighbors: int, seed: int) -> IdArray:
    """Plain-Python implementation of the formula, recomputing every sum."""
    uniform = np.random.default_rng(seed).random(len(labels))
    counts: dict[int, int] = {}
    layers: list[int] = []
    for inserted, (label, sample) in enumerate(zip(labels.tolist(), uniform), start=1):
        counts[label] = counts.get(label, 0) + 1
        power_sum = sum(count ** (1.0 - alpha) for count in counts.values())
        boost = inserted / power_sum * counts[label] ** (-alpha)
        height = (-math.log(1.0 - sample) + math.log(boost)) / math.log(max_neighbors)
        layers.append(max(0, math.floor(height)))
    return np.asarray(layers, dtype=np.int32)


def imbalanced_labels(count: int, classes: int, seed: int) -> Labels:
    """Labels with geometrically decreasing class frequencies, shuffled."""
    weights = 0.7 ** np.arange(classes)
    generator = np.random.default_rng(seed)
    return generator.choice(classes, size=count, p=weights / weights.sum()).astype(np.int64)


def test_alpha_zero_is_the_original_hnsw() -> None:
    labels = imbalanced_labels(5000, 12, seed=1)
    layers = LabelAwarePolicy(16, 0.0, seed=5).assign_top_layers(labels)
    uniform = np.random.default_rng(5).random(len(labels))
    expected = np.floor(-np.log(1.0 - uniform) / math.log(16)).astype(np.int32)
    np.testing.assert_array_equal(layers, expected)


@pytest.mark.parametrize("alpha", [0.3, 1.0])
@pytest.mark.parametrize("max_neighbors", [4, 16])
def test_kernel_matches_reference(alpha: float, max_neighbors: int) -> None:
    labels = imbalanced_labels(3000, 15, seed=2)
    layers = LabelAwarePolicy(max_neighbors, alpha, seed=9).assign_top_layers(labels)
    np.testing.assert_array_equal(
        layers, reference_layers(labels, alpha, max_neighbors, seed=9))


def test_batches_give_the_same_layers_as_one_call() -> None:
    labels = imbalanced_labels(4000, 10, seed=3)
    whole = LabelAwarePolicy(16, 0.7, seed=4).assign_top_layers(labels)
    policy = LabelAwarePolicy(16, 0.7, seed=4)
    parts = [policy.assign_top_layers(labels[start:stop])
             for start, stop in [(0, 1), (1, 1000), (1000, 1000), (1000, 4000)]]
    np.testing.assert_array_equal(np.concatenate(parts), whole)


def test_label_values_do_not_matter() -> None:
    labels = imbalanced_labels(3000, 8, seed=6)
    renamed = np.array([1000, -3, 77, 5, 42, 9, 8, 123456], dtype=np.int64)[labels]
    first = LabelAwarePolicy(16, 1.0, seed=2).assign_top_layers(labels)
    second = LabelAwarePolicy(16, 1.0, seed=2).assign_top_layers(renamed)
    np.testing.assert_array_equal(first, second)


def test_promotion_follows_the_formula_in_random_order() -> None:
    sizes = np.array([120_000, 60_000, 15_000, 5_000])
    labels = np.random.default_rng(0).permutation(
        np.repeat(np.arange(len(sizes)), sizes)).astype(np.int64)
    layers = LabelAwarePolicy(16, 1.0, seed=11).assign_top_layers(labels)
    boost = sizes.mean() / sizes
    expected = np.minimum(1.0, boost / 16)
    for label, size in enumerate(sizes):
        observed = float(np.mean(layers[labels == label] >= 1))
        spread = math.sqrt(expected[label] * (1 - expected[label]) / size)
        assert abs(observed - expected[label]) < 5 * spread + 0.005


def test_layer_sizes_follow_the_formula_with_capping() -> None:
    labels = imbalanced_labels(200_000, 20, seed=8)
    sizes = np.bincount(labels).astype(np.float64)
    for alpha in (0.0, 0.5, 1.0):
        layers = LabelAwarePolicy(16, alpha, seed=12).assign_top_layers(labels)
        promoted = int(np.sum(layers >= 1))
        boost = sizes ** (-alpha) * sizes.sum() / np.sum(sizes ** (1.0 - alpha))
        expected = float(np.sum(sizes * np.minimum(1.0, boost / 16)))
        assert expected <= 200_000 / 16 + 1e-6
        assert abs(promoted - expected) < 5 * math.sqrt(expected)


@pytest.mark.parametrize(("max_neighbors", "alpha"), [(1, 0.5), (16, -0.1), (16, 1.1)])
def test_rejects_invalid_parameters(max_neighbors: int, alpha: float) -> None:
    with pytest.raises(ValueError):
        LabelAwarePolicy(max_neighbors, alpha)
