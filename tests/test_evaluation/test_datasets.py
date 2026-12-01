from pathlib import Path

import numpy as np
import pytest
from numpy import float32, int64

from src.core.types import FloatArray, LabeledVectors, Labels
from src.evaluation.datasets import (
    load_npz,
    make_gaussian_clusters,
    make_long_tail,
    split_queries,
)


def make_identified(class_sizes: list[int]) -> LabeledVectors:
    labels: Labels = np.repeat(
        np.arange(len(class_sizes), dtype=int64), class_sizes)
    identifiers = np.arange(len(labels), dtype=float32)
    vectors: FloatArray = np.stack(
        [identifiers, np.zeros_like(identifiers)], axis=1)
    return LabeledVectors(vectors, labels)


def original_ids(data: LabeledVectors) -> list[int]:
    return data.vectors[:, 0].astype(int).tolist()


def class_sizes_descending(data: LabeledVectors) -> list[int]:
    assert data.labels is not None
    _, counts = np.unique(data.labels, return_counts=True)
    return sorted(counts.tolist(), reverse=True)


def test_long_tail_sizes_decay_from_the_largest_down_to_the_requested_ratio() -> None:
    result = make_long_tail(make_identified([100] * 10), 10.0, seed=0)
    sizes = class_sizes_descending(result)
    assert sizes[0] == 100
    assert sizes[-1] == 10
    for rank, size in enumerate(sizes):
        assert size == pytest.approx(100 * 10 ** (-rank / 9), abs=1.0)


def test_long_tail_largest_class_has_the_size_of_the_smallest_original_class() -> None:
    result = make_long_tail(make_identified([50, 80, 100]), 5.0, seed=0)
    sizes = class_sizes_descending(result)
    assert sizes[0] == 50
    assert sizes[-1] == 10


def test_long_tail_with_ratio_one_keeps_every_vector_of_balanced_classes() -> None:
    result = make_long_tail(make_identified([30, 30, 30]), 1.0, seed=0)
    assert sorted(original_ids(result)) == list(range(90))


def test_long_tail_ratio_equal_to_the_smallest_class_size_leaves_one_vector_in_the_rarest_class() -> None:
    result = make_long_tail(make_identified([100] * 4), 100.0, seed=0)
    assert class_sizes_descending(result)[-1] == 1


def test_long_tail_keeps_original_vectors_with_their_own_labels_and_without_repeats() -> None:
    data = make_identified([40] * 5)
    result = make_long_tail(data, 4.0, seed=1)
    kept = original_ids(result)
    assert len(set(kept)) == len(kept)
    assert data.labels is not None and result.labels is not None
    assert np.array_equal(result.labels, data.labels[kept])


def test_long_tail_same_seed_gives_the_same_dataset() -> None:
    data = make_identified([40] * 5)
    first = make_long_tail(data, 4.0, seed=7)
    second = make_long_tail(data, 4.0, seed=7)
    assert np.array_equal(first.vectors, second.vectors)
    assert first.labels is not None
    assert second.labels is not None
    assert np.array_equal(first.labels, second.labels)


def test_long_tail_other_seed_gives_another_dataset() -> None:
    data = make_identified([40] * 5)
    first = make_long_tail(data, 4.0, seed=0)
    second = make_long_tail(data, 4.0, seed=1)
    assert original_ids(first) != original_ids(second)


def test_long_tail_output_is_not_grouped_by_class() -> None:
    result = make_long_tail(make_identified([40] * 5), 4.0, seed=0)
    assert result.labels is not None
    assert not np.array_equal(result.labels, np.sort(result.labels))


@pytest.mark.parametrize("ratio", [0.5, 101.0])
def test_long_tail_rejects_ratio_below_one_or_above_the_smallest_class(ratio: float) -> None:
    with pytest.raises(ValueError):
        make_long_tail(make_identified([100] * 3), ratio, seed=0)


def test_long_tail_rejects_unlabeled_data() -> None:
    unlabeled = LabeledVectors(np.zeros((10, 2), dtype=float32))
    with pytest.raises(ValueError):
        make_long_tail(unlabeled, 2.0, seed=0)


def test_split_keeps_every_vector_exactly_once_between_base_and_queries() -> None:
    data = make_identified([50, 20, 2, 1])
    base, queries = split_queries(data, 0.2, seed=0)
    assert sorted(original_ids(base) + original_ids(queries)
                  ) == list(range(len(data)))


def test_split_gives_every_class_with_two_or_more_vectors_a_query_and_a_base_vector() -> None:
    data = make_identified([50, 20, 3, 2])
    base, queries = split_queries(data, 0.2, seed=0)
    assert base.labels is not None and queries.labels is not None
    assert set(np.unique(queries.labels).tolist()) == {0, 1, 2, 3}
    assert set(np.unique(base.labels).tolist()) == {0, 1, 2, 3}


def test_split_keeps_classes_with_a_single_vector_only_in_the_base() -> None:
    base, queries = split_queries(make_identified([50, 1]), 0.2, seed=0)
    assert base.labels is not None and queries.labels is not None
    assert 1 in base.labels.tolist()
    assert 1 not in queries.labels.tolist()


def test_split_holds_out_the_requested_fraction_of_a_large_class() -> None:
    base, queries = split_queries(make_identified([100]), 0.1, seed=0)
    assert len(queries) == 10
    assert len(base) == 90


def test_split_of_unlabeled_data_uses_one_group_and_keeps_labels_empty() -> None:
    unlabeled = LabeledVectors(np.arange(200, dtype=float32).reshape(100, 2))
    base, queries = split_queries(unlabeled, 0.1, seed=0)
    assert len(queries) == 10 and len(base) == 90
    assert base.labels is None and queries.labels is None


def test_split_same_seed_gives_the_same_partition() -> None:
    data = make_identified([50, 20, 3])
    first_base, first_queries = split_queries(data, 0.2, seed=3)
    second_base, second_queries = split_queries(data, 0.2, seed=3)
    assert original_ids(first_base) == original_ids(second_base)
    assert original_ids(first_queries) == original_ids(second_queries)


def test_split_base_is_not_grouped_by_class() -> None:
    base, _ = split_queries(make_identified([50, 50, 50]), 0.2, seed=0)
    assert base.labels is not None
    assert not np.array_equal(base.labels, np.sort(base.labels))


@pytest.mark.parametrize("fraction", [0.0, 1.0, -0.1, 1.5])
def test_split_rejects_fractions_outside_the_open_interval(fraction: float) -> None:
    with pytest.raises(ValueError):
        split_queries(make_identified([10, 10]), fraction, seed=0)


def test_load_npz_converts_vectors_to_float32_and_labels_to_int64(tmp_path: Path) -> None:
    path = tmp_path / "data.npz"
    np.savez(path, vectors=np.ones((3, 2), dtype=np.float64),
             labels=np.array([0, 1, 1], dtype=np.int32))
    data = load_npz(path)
    assert data.vectors.dtype == float32
    assert data.vectors.shape == (3, 2)
    assert data.labels is not None
    assert data.labels.dtype == int64
    assert data.labels.tolist() == [0, 1, 1]


def test_load_npz_without_labels_gives_an_unlabeled_dataset(tmp_path: Path) -> None:
    path = tmp_path / "data.npz"
    np.savez(path, vectors=np.ones((3, 2), dtype=np.float32))
    assert load_npz(path).labels is None


def test_gaussian_clusters_have_the_requested_class_sizes_and_shape() -> None:
    data = make_gaussian_clusters([5, 20, 1], dimension=8, seed=0)
    assert data.vectors.shape == (26, 8)
    assert data.vectors.dtype == float32
    assert data.labels is not None
    assert np.bincount(data.labels).tolist() == [5, 20, 1]


def test_gaussian_clusters_are_separable_when_the_separation_is_large() -> None:
    data = make_gaussian_clusters(
        [30] * 4, dimension=16, seed=0, separation=50.0)
    assert data.labels is not None
    means = np.stack([data.vectors[data.labels == label].mean(axis=0)
                      for label in range(4)])
    squared_distances = (
        (data.vectors[:, np.newaxis, :] - means[np.newaxis]) ** 2).sum(axis=2)
    assert np.array_equal(squared_distances.argmin(axis=1), data.labels)


def test_gaussian_clusters_same_seed_gives_the_same_dataset() -> None:
    first = make_gaussian_clusters([5, 5], dimension=4, seed=2)
    second = make_gaussian_clusters([5, 5], dimension=4, seed=2)
    assert np.array_equal(first.vectors, second.vectors)
    assert first.labels is not None
    assert second.labels is not None
    assert np.array_equal(first.labels, second.labels)


def test_gaussian_clusters_output_is_not_grouped_by_class() -> None:
    data = make_gaussian_clusters([20, 20, 20], dimension=4, seed=0)
    assert data.labels is not None
    assert not np.array_equal(data.labels, np.sort(data.labels))


@pytest.mark.parametrize("class_sizes, dimension", [([5, 0], 4), ([5, 5], 0)])
def test_gaussian_clusters_reject_non_positive_sizes_and_dimension(class_sizes: list[int], dimension: int) -> None:
    with pytest.raises(ValueError):
        make_gaussian_clusters(class_sizes, dimension, seed=0)
