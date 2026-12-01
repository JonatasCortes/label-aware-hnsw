from collections import Counter

import numpy as np
import pytest
from numpy import float32, int64, intp

from src.core.types import ClassGroup, FloatArray, IndexArray, Labels
from src.evaluation.metrics import classify_classes, measure_recall, recall_per_query


def truth_of(rows: list[list[int]]) -> IndexArray:
    return np.array(rows, dtype=intp)


def recalls_of(values: list[float]) -> FloatArray:
    return np.array(values, dtype=float32)


def labels_with_sizes(sizes: dict[int, int]) -> Labels:
    return np.repeat(np.array(list(sizes), dtype=int64), list(sizes.values()))


def labels_of(values: list[int]) -> Labels:
    return np.array(values, dtype=int64)


def groups_of_distinct_sizes(class_count: int) -> dict[int, ClassGroup]:
    return classify_classes(labels_with_sizes({label: label + 1 for label in range(class_count)}))


def group_sizes(groups: dict[int, ClassGroup]) -> tuple[int, int, int]:
    counts = Counter(groups.values())
    return counts[ClassGroup.FEW], counts[ClassGroup.MEDIUM], counts[ClassGroup.MANY]


def test_recall_is_the_fraction_of_true_neighbors_that_were_found() -> None:
    truth = truth_of([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]])
    found = [[1, 2, 3, 4, 5, 6, 7, 8, 9, 99]]
    assert recall_per_query(found, truth)[0] == pytest.approx(0.9)


def test_recall_does_not_depend_on_the_order_of_the_found_ids() -> None:
    truth = truth_of([[1, 2, 3]])
    assert recall_per_query([[3, 1, 2]], truth)[0] == pytest.approx(1.0)


def test_recall_is_zero_when_no_true_neighbor_was_found() -> None:
    assert recall_per_query([[7, 8, 9]], truth_of([[1, 2, 3]]))[0] == 0.0


def test_a_shorter_answer_loses_the_missing_neighbors() -> None:
    truth = truth_of([[1, 2, 3, 4, 5]])
    assert recall_per_query([[1, 2, 3]], truth)[0] == pytest.approx(0.6)


def test_ids_beyond_the_first_k_do_not_count() -> None:
    truth = truth_of([[1, 2, 3]])
    assert recall_per_query([[7, 8, 9, 1, 2, 3]], truth)[0] == 0.0


def test_repeated_ids_in_the_answer_do_not_inflate_the_recall() -> None:
    truth = truth_of([[1, 2, 3]])
    assert recall_per_query([[1, 1, 1]], truth)[0] == pytest.approx(1 / 3)


def test_each_query_gets_its_own_recall() -> None:
    truth = truth_of([[1, 2], [3, 4], [5, 6]])
    found = [[1, 2], [3, 9], [8, 9]]
    result = recall_per_query(found, truth)
    assert result.shape == (3,)
    assert result.tolist() == pytest.approx([1.0, 0.5, 0.0])


def test_recall_rejects_a_different_number_of_queries_in_found_and_truth() -> None:
    with pytest.raises(ValueError):
        recall_per_query([[1, 2]], truth_of([[1, 2], [3, 4]]))


def test_the_smallest_third_of_the_classes_is_few_the_middle_medium_and_the_largest_many() -> None:
    labels = labels_with_sizes({0: 30, 1: 10, 2: 20, 3: 50, 4: 40, 5: 5})
    assert classify_classes(labels) == {
        5: ClassGroup.FEW, 1: ClassGroup.FEW,
        2: ClassGroup.MEDIUM, 0: ClassGroup.MEDIUM,
        4: ClassGroup.MANY, 3: ClassGroup.MANY}


def test_the_group_depends_on_the_rank_of_the_class_and_not_on_its_absolute_size() -> None:
    small = classify_classes(labels_with_sizes({0: 1, 1: 2, 2: 3}))
    large = classify_classes(labels_with_sizes({0: 1000, 1: 2000, 2: 3000}))
    assert small == large == {0: ClassGroup.FEW,
                              1: ClassGroup.MEDIUM, 2: ClassGroup.MANY}


def test_ties_in_size_are_broken_by_the_label() -> None:
    groups = classify_classes(labels_with_sizes({5: 10, 3: 10, 9: 10}))
    assert groups == {3: ClassGroup.FEW,
                      5: ClassGroup.MEDIUM, 9: ClassGroup.MANY}


def test_classification_uses_the_label_values_as_keys_and_covers_every_class() -> None:
    groups = classify_classes(labels_with_sizes({7: 3, 42: 500, 9: 10}))
    assert groups == {7: ClassGroup.FEW,
                      9: ClassGroup.MEDIUM, 42: ClassGroup.MANY}


@pytest.mark.parametrize("class_count, expected", [
    (3, (1, 1, 1)), (4, (2, 1, 1)), (6, (2, 2, 2)),
    (7, (3, 2, 2)), (99, (33, 33, 33)), (100, (34, 33, 33))])
def test_classes_are_split_in_thirds_and_the_remainder_goes_to_the_few_group(
        class_count: int, expected: tuple[int, int, int]) -> None:
    assert group_sizes(groups_of_distinct_sizes(class_count)) == expected


def test_the_few_group_holds_the_smallest_classes_and_the_many_group_the_largest() -> None:
    groups = groups_of_distinct_sizes(100)
    few_labels = {label for label,
                  group in groups.items() if group is ClassGroup.FEW}
    many_labels = {label for label,
                   group in groups.items() if group is ClassGroup.MANY}
    assert few_labels == set(range(34))
    assert many_labels == set(range(67, 100))


@pytest.mark.parametrize("class_count", [1, 2])
def test_with_fewer_than_three_classes_every_class_is_few(class_count: int) -> None:
    groups = groups_of_distinct_sizes(class_count)
    assert set(groups.values()) == {ClassGroup.FEW}
    assert len(groups) == class_count


def test_recall_is_averaged_separately_for_each_class_group() -> None:
    base_labels = labels_with_sizes({0: 150, 1: 50, 2: 5})
    query_labels = labels_of([0, 0, 1, 2, 2])
    recalls = recalls_of([1.0, 0.8, 0.6, 0.2, 0.4])
    report = measure_recall(recalls, query_labels, base_labels)
    assert report.overall == pytest.approx(0.6)
    assert report.by_group[ClassGroup.MANY].recall == pytest.approx(0.9)
    assert report.by_group[ClassGroup.MEDIUM].recall == pytest.approx(0.6)
    assert report.by_group[ClassGroup.FEW].recall == pytest.approx(0.3)


def test_each_group_reports_how_many_queries_it_has() -> None:
    base_labels = labels_with_sizes({0: 150, 1: 50, 2: 5})
    report = measure_recall(recalls_of([1.0, 0.8, 0.6, 0.2, 0.4]),
                            labels_of([0, 0, 1, 2, 2]), base_labels)
    assert report.by_group[ClassGroup.MANY].queries == 2
    assert report.by_group[ClassGroup.MEDIUM].queries == 1
    assert report.by_group[ClassGroup.FEW].queries == 2


def test_overall_recall_is_the_mean_of_the_queries_not_of_the_group_means() -> None:
    base_labels = labels_with_sizes({0: 150, 1: 50, 2: 5})
    report = measure_recall(recalls_of([1.0, 1.0, 1.0, 0.5, 0.0]),
                            labels_of([0, 0, 0, 1, 2]), base_labels)
    assert report.overall == pytest.approx(0.7)


def test_rare_class_hidden_by_the_overall_recall_shows_up_in_its_group() -> None:
    base_labels = labels_with_sizes({0: 150, 1: 100, 2: 5})
    query_labels = labels_of([0] * 95 + [2] * 5)
    recalls = recalls_of([1.0] * 95 + [0.0] * 5)
    report = measure_recall(recalls, query_labels, base_labels)
    assert report.overall == pytest.approx(0.95)
    assert report.by_group[ClassGroup.FEW].recall == 0.0
    assert report.by_group[ClassGroup.MANY].recall == pytest.approx(1.0)


def test_groups_without_queries_are_left_out_of_the_report() -> None:
    base_labels = labels_with_sizes({0: 150, 1: 50, 2: 5})
    report = measure_recall(recalls_of(
        [1.0, 0.5]), labels_of([0, 0]), base_labels)
    assert set(report.by_group) == {ClassGroup.MANY}


def test_the_group_of_a_query_comes_from_the_base_and_not_from_the_queries() -> None:
    base_labels = labels_with_sizes({0: 150, 1: 50, 2: 5})
    query_labels = labels_of([2] * 30)
    report = measure_recall(recalls_of([0.5] * 30), query_labels, base_labels)
    assert set(report.by_group) == {ClassGroup.FEW}
    assert report.by_group[ClassGroup.FEW].queries == 30


def test_the_same_query_class_falls_in_a_different_group_when_the_base_changes() -> None:
    recalls, query_labels = recalls_of([0.5]), labels_of([0])
    in_large_class_base = measure_recall(
        recalls, query_labels, labels_with_sizes({0: 300, 1: 100, 2: 5}))
    in_small_class_base = measure_recall(
        recalls, query_labels, labels_with_sizes({0: 30, 1: 100, 2: 200}))
    assert set(in_large_class_base.by_group) == {ClassGroup.MANY}
    assert set(in_small_class_base.by_group) == {ClassGroup.FEW}


def test_a_query_of_a_class_missing_from_the_base_is_rejected() -> None:
    with pytest.raises(ValueError):
        measure_recall(recalls_of([1.0]), labels_of(
            [9]), labels_with_sizes({0: 5}))


def test_recalls_and_query_labels_must_have_the_same_length() -> None:
    with pytest.raises(ValueError):
        measure_recall(recalls_of([1.0, 0.5]), labels_of(
            [0]), labels_with_sizes({0: 5}))


def test_an_empty_set_of_queries_is_rejected() -> None:
    with pytest.raises(ValueError):
        measure_recall(recalls_of([]), labels_of([]),
                       labels_with_sizes({0: 5}))
