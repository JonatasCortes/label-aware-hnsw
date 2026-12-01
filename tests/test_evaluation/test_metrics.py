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


def test_classes_are_grouped_by_the_limits_given_in_the_plan() -> None:
    labels = labels_with_sizes({0: 19, 1: 20, 2: 100, 3: 101})
    groups = classify_classes(labels)
    assert groups == {0: ClassGroup.FEW, 1: ClassGroup.MEDIUM,
                      2: ClassGroup.MEDIUM, 3: ClassGroup.MANY}


def test_classes_follow_custom_limits() -> None:
    labels = labels_with_sizes({0: 4, 1: 5, 2: 10, 3: 11})
    groups = classify_classes(labels, few_below=5, many_above=10)
    assert groups == {0: ClassGroup.FEW, 1: ClassGroup.MEDIUM,
                      2: ClassGroup.MEDIUM, 3: ClassGroup.MANY}


def test_classification_uses_the_label_values_as_keys_and_covers_every_class() -> None:
    groups = classify_classes(labels_with_sizes({7: 3, 42: 500}))
    assert groups == {7: ClassGroup.FEW, 42: ClassGroup.MANY}


def test_equal_limits_leave_only_the_exact_size_in_the_medium_group() -> None:
    groups = classify_classes(labels_with_sizes({0: 19, 1: 20, 2: 21}), 20, 20)
    assert groups == {0: ClassGroup.FEW,
                      1: ClassGroup.MEDIUM, 2: ClassGroup.MANY}


@pytest.mark.parametrize("few_below, many_above", [(0, 10), (20, 10), (-1, 5)])
def test_classification_rejects_inconsistent_limits(few_below: int, many_above: int) -> None:
    with pytest.raises(ValueError):
        classify_classes(labels_with_sizes({0: 5}), few_below, many_above)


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
    base_labels = labels_with_sizes({0: 150, 1: 5})
    query_labels = labels_of([0] * 95 + [1] * 5)
    recalls = recalls_of([1.0] * 95 + [0.0] * 5)
    report = measure_recall(recalls, query_labels, base_labels)
    assert report.overall == pytest.approx(0.95)
    assert report.by_group[ClassGroup.FEW].recall == 0.0


def test_groups_without_queries_are_left_out_of_the_report() -> None:
    base_labels = labels_with_sizes({0: 150, 1: 50, 2: 5})
    report = measure_recall(recalls_of(
        [1.0, 0.5]), labels_of([0, 0]), base_labels)
    assert set(report.by_group) == {ClassGroup.MANY}


def test_the_group_of_a_query_comes_from_the_base_and_not_from_the_queries() -> None:
    base_labels = labels_with_sizes({0: 150, 1: 5})
    query_labels = labels_of([1] * 30)
    report = measure_recall(recalls_of([0.5] * 30), query_labels, base_labels)
    assert set(report.by_group) == {ClassGroup.FEW}
    assert report.by_group[ClassGroup.FEW].queries == 30


def test_custom_limits_change_the_group_of_the_queries() -> None:
    base_labels = labels_with_sizes({0: 30})
    default_report = measure_recall(
        recalls_of([0.5]), labels_of([0]), base_labels)
    custom_report = measure_recall(recalls_of([0.5]), labels_of([0]), base_labels,
                                   few_below=40, many_above=100)
    assert set(default_report.by_group) == {ClassGroup.MEDIUM}
    assert set(custom_report.by_group) == {ClassGroup.FEW}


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
