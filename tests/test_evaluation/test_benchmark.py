import numpy as np
import pytest

from src.config import IndexConfig, SearchConfig
from src.core.index import HnswIndex
from src.core.space import Metric
from src.core.types import ClassGroup, FloatArray, LabeledVectors
from src.evaluation.benchmark import Algorithm, BenchmarkSettings, run_benchmark
from src.evaluation.datasets import make_gaussian_clusters, split_queries
from src.policies.classic import ClassicPolicy
from src.policies.label_aware import LabelAwarePolicy

DIMENSION = 8
NEIGHBORS = 5
CONFIG = IndexConfig(dimension=DIMENSION, metric=Metric.EUCLIDEAN,
                     max_neighbors=8, construction_candidates=32)


class ClassicFactory:
    def __init__(self, seed: int = 0) -> None:
        self.seed = seed
        self.created: list[ClassicPolicy] = []

    def __call__(self) -> ClassicPolicy:
        policy = ClassicPolicy(CONFIG.max_neighbors, self.seed)
        self.created.append(policy)
        return policy


GROUP_OF_CLASS = {0: ClassGroup.FEW, 1: ClassGroup.MEDIUM, 2: ClassGroup.MANY}


def imbalanced_split() -> tuple[LabeledVectors, LabeledVectors]:
    data = make_gaussian_clusters([20, 40, 80], DIMENSION, seed=0)
    return split_queries(data, 0.1, seed=0)


def classic_algorithm(name: str = "classic", seed: int = 0) -> Algorithm:
    return Algorithm(name, ClassicFactory(seed))


def labeled_split() -> tuple[LabeledVectors, LabeledVectors]:
    data = make_gaussian_clusters([40, 40, 40], DIMENSION, seed=0)
    return split_queries(data, 0.1, seed=0)


def unlabeled_split() -> tuple[LabeledVectors, LabeledVectors]:
    base, queries = labeled_split()
    return LabeledVectors(base.vectors), LabeledVectors(queries.vectors)


def build_reference_index(base: LabeledVectors, seed: int = 0) -> HnswIndex:
    index = HnswIndex(CONFIG, ClassicPolicy(CONFIG.max_neighbors, seed))
    index.add(base.vectors, base.labels)
    return index


def true_neighbor_ids(base: FloatArray, query: FloatArray) -> set[int]:
    distances = ((base - query) ** 2).sum(axis=1)
    return set(np.argsort(distances, kind="stable")[:NEIGHBORS].tolist())


def settings_with(candidates: tuple[int, ...]) -> BenchmarkSettings:
    return BenchmarkSettings(neighbors=NEIGHBORS, candidates=candidates)


def test_default_settings_ask_for_ten_neighbors_and_try_several_candidate_sizes() -> None:
    settings = BenchmarkSettings()
    assert settings.neighbors == 10
    assert len(settings.candidates) >= 2
    assert min(settings.candidates) >= settings.neighbors


@pytest.mark.parametrize("neighbors, candidates", [(0, (5,)), (5, ()), (10, (5, 20))])
def test_settings_reject_invalid_neighbors_or_candidate_sizes(neighbors: int, candidates: tuple[int, ...]) -> None:
    with pytest.raises(ValueError):
        BenchmarkSettings(neighbors=neighbors, candidates=candidates)


def test_one_result_per_algorithm_in_the_given_order_with_its_name() -> None:
    base, queries = labeled_split()
    algorithms = [classic_algorithm(
        "first"), classic_algorithm("second", seed=1)]
    results = run_benchmark(algorithms, CONFIG, base,
                            queries, settings_with((10,)))
    assert [result.name for result in results] == ["first", "second"]


def test_no_algorithms_give_no_results() -> None:
    base, queries = labeled_split()
    assert run_benchmark([], CONFIG, base, queries, settings_with((10,))) == []


def test_curve_has_one_point_per_candidate_size_in_the_order_of_the_settings() -> None:
    base, queries = labeled_split()
    result = run_benchmark([classic_algorithm()], CONFIG, base, queries,
                           settings_with((40, 5, 10)))[0]
    assert [point.candidates for point in result.curve] == [40, 5, 10]


def test_every_run_builds_its_index_with_a_fresh_policy() -> None:
    base, queries = labeled_split()
    factory = ClassicFactory()
    algorithm = Algorithm("classic", factory)
    run_benchmark([algorithm, algorithm], CONFIG,
                  base, queries, settings_with((10,)))
    run_benchmark([algorithm], CONFIG, base, queries, settings_with((10,)))
    assert len(factory.created) == 3
    assert len({id(policy) for policy in factory.created}) == 3


def test_same_algorithm_twice_gives_identical_curves_and_build_cost() -> None:
    base, queries = labeled_split()
    first, second = run_benchmark([classic_algorithm("a"), classic_algorithm("b")],
                                  CONFIG, base, queries, settings_with((5, 20)))
    assert first.curve == second.curve
    assert first.build_stats.distance_computations == second.build_stats.distance_computations


def test_overall_recall_is_measured_against_the_true_nearest_neighbors() -> None:
    base, queries = labeled_split()
    candidates = 10
    result = run_benchmark([classic_algorithm()], CONFIG, base, queries,
                           settings_with((candidates,)))[0]
    found = build_reference_index(base).query_many(
        list(queries.vectors), SearchConfig(NEIGHBORS, candidates))
    expected = np.mean([len(set(answer.ids) & true_neighbor_ids(base.vectors, query)) / NEIGHBORS
                        for answer, query in zip(found, queries.vectors)])
    assert result.curve[0].recall.overall == pytest.approx(float(expected))


def test_searching_with_as_many_candidates_as_vectors_finds_every_true_neighbor() -> None:
    base, queries = labeled_split()
    result = run_benchmark([classic_algorithm()], CONFIG, base, queries,
                           settings_with((len(base),)))[0]
    recall = result.curve[0].recall
    assert recall.overall == pytest.approx(1.0)
    assert all(group.recall == pytest.approx(1.0)
               for group in recall.by_group.values())


def test_costs_are_the_mean_per_query_of_what_each_query_spent() -> None:
    base, queries = labeled_split()
    candidates = 10
    point = run_benchmark([classic_algorithm()], CONFIG, base, queries,
                          settings_with((candidates,)))[0].curve[0]
    answers = build_reference_index(base).query_many(
        list(queries.vectors), SearchConfig(NEIGHBORS, candidates))
    assert point.mean_distance_computations == pytest.approx(
        np.mean([answer.stats.distance_computations for answer in answers]))
    assert point.mean_nodes_visited == pytest.approx(
        np.mean([answer.stats.nodes_visited for answer in answers]))
    assert point.mean_hops == pytest.approx(
        np.mean([answer.stats.total_hops for answer in answers]))


def test_a_larger_candidate_list_never_costs_fewer_distances() -> None:
    base, queries = labeled_split()
    curve = run_benchmark([classic_algorithm()], CONFIG, base, queries,
                          settings_with((5, 10, 40, 100)))[0].curve
    costs = [point.mean_distance_computations for point in curve]
    assert costs == sorted(costs)
    assert costs[-1] > costs[0]


def test_the_largest_candidate_list_recalls_at_least_as_much_as_the_smallest() -> None:
    base, queries = labeled_split()
    curve = run_benchmark([classic_algorithm()], CONFIG, base, queries,
                          settings_with((5, 100)))[0].curve
    assert curve[1].recall.overall >= curve[0].recall.overall


def test_build_stats_are_the_steps_spent_building_the_index() -> None:
    base, queries = labeled_split()
    result = run_benchmark([classic_algorithm()], CONFIG,
                           base, queries, settings_with((10,)))[0]
    reference = build_reference_index(base)
    assert result.build_stats.distance_computations > 0
    assert result.build_stats.distance_computations == reference.build_stats.distance_computations
    assert result.build_seconds > 0.0


def test_labeled_data_reports_recall_by_class_group_with_the_number_of_queries() -> None:
    base, queries = imbalanced_split()
    point = run_benchmark([classic_algorithm()], CONFIG, base, queries,
                          settings_with((10,)))[0].curve[0]
    query_labels = queries.require_labels().tolist()
    assert set(point.recall.by_group) == set(ClassGroup)
    for label, group in GROUP_OF_CLASS.items():
        assert point.recall.by_group[group].queries == query_labels.count(
            label)


def test_the_queries_of_all_groups_add_up_to_the_number_of_queries() -> None:
    base, queries = imbalanced_split()
    point = run_benchmark([classic_algorithm()], CONFIG, base, queries,
                          settings_with((10,)))[0].curve[0]
    assert sum(group.queries for group in point.recall.by_group.values()) == len(
        queries)


def test_a_query_is_grouped_by_the_rank_of_its_class_in_the_base_and_not_by_the_queries() -> None:
    base, queries = imbalanced_split()
    only_rare_class = queries.subset(
        np.flatnonzero(queries.require_labels() == 0))
    point = run_benchmark([classic_algorithm()], CONFIG, base, only_rare_class,
                          settings_with((10,)))[0].curve[0]
    assert set(point.recall.by_group) == {ClassGroup.FEW}
    assert point.recall.by_group[ClassGroup.FEW].queries == len(
        only_rare_class)


def test_unlabeled_data_reports_only_the_overall_recall() -> None:
    base, queries = unlabeled_split()
    point = run_benchmark([classic_algorithm()], CONFIG, base, queries,
                          settings_with((10,)))[0].curve[0]
    assert point.recall.by_group == {}
    assert 0.0 < point.recall.overall <= 1.0


def test_unlabeled_queries_against_a_labeled_base_report_only_the_overall_recall() -> None:
    base, _ = labeled_split()
    _, unlabeled_queries = unlabeled_split()
    point = run_benchmark([classic_algorithm()], CONFIG, base, unlabeled_queries,
                          settings_with((10,)))[0].curve[0]
    assert point.recall.by_group == {}


def test_the_label_aware_algorithm_runs_on_labeled_data_and_reports_groups() -> None:
    base, queries = imbalanced_split()
    algorithm = Algorithm(
        "label-aware", lambda: LabelAwarePolicy(growth_factor=8))
    result = run_benchmark([algorithm], CONFIG, base,
                           queries, settings_with((10, 40)))[0]
    assert result.build_stats.distance_computations > 0
    assert all(set(point.recall.by_group) == set(ClassGroup)
               for point in result.curve)


def test_the_label_aware_algorithm_fails_on_unlabeled_data() -> None:
    base, queries = unlabeled_split()
    algorithm = Algorithm(
        "label-aware", lambda: LabelAwarePolicy(growth_factor=8))
    with pytest.raises(ValueError):
        run_benchmark([algorithm], CONFIG, base, queries, settings_with((10,)))


def test_the_datasets_are_not_modified() -> None:
    base, queries = labeled_split()
    base_vectors, query_vectors = base.vectors.copy(), queries.vectors.copy()
    run_benchmark([classic_algorithm()], CONFIG,
                  base, queries, settings_with((10,)))
    assert np.array_equal(base.vectors, base_vectors)
    assert np.array_equal(queries.vectors, query_vectors)
