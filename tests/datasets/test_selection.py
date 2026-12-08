"""Transformations and insertion orders follow their definitions in the plan."""

import numpy as np
import pytest

from src.datasets import Dataset, order, order_names, tail_classes, transform, transform_names
from src.datasets.dataset import random_ranks_within_class


def make_dataset(base_sizes: list[int], queries_per_class: int = 2) -> Dataset:
    """Dataset with the given base size per class and a few queries per class."""
    classes = np.arange(len(base_sizes))
    labels = np.concatenate([np.repeat(classes, base_sizes),
                             np.repeat(classes, queries_per_class)]).astype(np.int64)
    is_query = np.arange(len(labels)) >= sum(base_sizes)
    vectors = np.zeros((len(labels), 2), dtype=np.float32)
    return Dataset("test", vectors, labels, is_query, "test")


def test_names_are_registered() -> None:
    assert set(transform_names()) == {"all", "stratified_classes", "matched_long_tail"}
    assert set(order_names()) == {"random", "rare_last", "class_blocks"}
    with pytest.raises(KeyError, match="registered"):
        transform("missing")


def test_all_keeps_the_split() -> None:
    dataset = make_dataset([3, 5])
    selection = transform("all")(dataset, np.random.default_rng(0))
    np.testing.assert_array_equal(selection.base_ids, np.arange(8))
    np.testing.assert_array_equal(selection.query_ids, np.arange(8, 12))


@pytest.mark.parametrize(("ratio", "largest", "total"), [(100, 500, 10_899), (10, 278, 10_907), (1, 109, 10_900)])
def test_matched_long_tail_reproduces_the_planned_sizes(ratio: float, largest: int, total: int) -> None:
    dataset = make_dataset([500] * 100, queries_per_class=100)
    selection = transform("matched_long_tail")(dataset, np.random.default_rng(1), ratio=ratio, total=10_899)
    sizes = np.bincount(dataset.labels[selection.base_ids], minlength=100)
    assert len(selection.base_ids) == total
    assert sizes.max() == largest
    assert sizes.max() / sizes.min() == pytest.approx(ratio, rel=0.15)
    assert len(selection.query_ids) == 10_000
    assert not dataset.is_query[selection.base_ids].any()


def test_matched_long_tail_ranks_classes_at_random() -> None:
    dataset = make_dataset([500] * 100)
    largest = [int(np.argmax(np.bincount(dataset.labels[transform("matched_long_tail")(
        dataset, np.random.default_rng(seed), ratio=100, total=10_899).base_ids])))
        for seed in range(5)]
    assert len(set(largest)) > 1


def test_stratified_classes_draws_one_class_per_size_stratum() -> None:
    sizes = list(range(1, 101))
    dataset = make_dataset(sizes)
    selection = transform("stratified_classes")(dataset, np.random.default_rng(2), count=10)
    chosen = np.unique(dataset.labels[selection.base_ids])
    assert len(chosen) == 10
    np.testing.assert_array_equal(chosen // 10, np.arange(10))
    assert len(selection.base_ids) == sum(sizes[int(c)] for c in chosen)
    np.testing.assert_array_equal(np.unique(dataset.labels[selection.query_ids]), chosen)
    with pytest.raises(ValueError):
        transform("stratified_classes")(dataset, np.random.default_rng(2), count=101)


def test_tail_is_at_or_below_the_25th_percentile() -> None:
    labels = np.repeat(np.arange(8), [1, 2, 2, 3, 5, 8, 13, 21]).astype(np.int64)
    np.testing.assert_array_equal(tail_classes(labels), [0, 1, 2])


def test_random_ranks_cover_each_class() -> None:
    labels = np.array([4, 1, 4, 4, 1, 9], dtype=np.int64)
    ranks = random_ranks_within_class(labels, np.random.default_rng(3))
    for label in (1, 4, 9):
        count = int(np.count_nonzero(labels == label))
        assert sorted(ranks[labels == label].tolist()) == list(range(count))


@pytest.mark.parametrize("name", ["random", "rare_last", "class_blocks"])
def test_orders_are_reproducible_permutations(name: str) -> None:
    labels = np.random.default_rng(4).integers(0, 30, 2000).astype(np.int64)
    first = order(name)(labels, np.random.default_rng(5))
    second = order(name)(labels, np.random.default_rng(5))
    np.testing.assert_array_equal(np.sort(first), np.arange(len(labels)))
    np.testing.assert_array_equal(first, second)


def test_rare_last_puts_the_tail_at_the_end() -> None:
    labels = np.repeat(np.arange(20), np.arange(1, 21)).astype(np.int64)
    permutation = order("rare_last")(labels, np.random.default_rng(6))
    in_tail = np.isin(labels[permutation], tail_classes(labels))
    boundary = len(labels) - int(in_tail.sum())
    assert not in_tail[:boundary].any() and in_tail[boundary:].all()


def test_class_blocks_keeps_each_class_together() -> None:
    labels = np.random.default_rng(7).integers(0, 15, 1000).astype(np.int64)
    inserted = labels[order("class_blocks")(labels, np.random.default_rng(8))]
    changes = int(np.count_nonzero(np.diff(inserted)))
    assert changes == len(np.unique(labels)) - 1
