"""The structure snapshot describes the graph faithfully."""

import numpy as np
import pytest

from src.core import HnswIndex, IndexConfig, LabelAwarePolicy, Metric
from src.core.structure import _reachable_from as reachable_from  # pyright: ignore[reportPrivateUsage]


def build_index(alpha: float) -> HnswIndex:
    generator = np.random.default_rng(4)
    vectors = generator.normal(size=(2000, 8)).astype(np.float32)
    labels = generator.choice(5, size=2000, p=[0.6, 0.2, 0.1, 0.07, 0.03]).astype(np.int64)
    index = HnswIndex(IndexConfig(8, Metric.EUCLIDEAN, 4, 32),
                      LabelAwarePolicy(4, alpha, seed=1), 2000)
    index.add(vectors, labels)
    return index


@pytest.mark.parametrize("alpha", [0.0, 1.0])
def test_layer_sizes_match_the_index(alpha: float) -> None:
    index = build_index(alpha)
    snapshot = index.snapshot()
    assert snapshot.layer_sizes == index.layer_sizes()
    assert snapshot.top_layers[snapshot.entry_point] == len(index.layer_sizes()) - 1


def test_upper_links_stay_inside_their_layer() -> None:
    snapshot = build_index(0.5).snapshot()
    for links in snapshot.upper_links:
        assert (snapshot.top_layers[links.nodes] >= links.layer).all()
        assert (snapshot.top_layers[links.neighbors] >= links.layer).all()
        assert (np.diff(links.nodes) > 0).all()
        assert links.offsets[-1] == len(links.neighbors)
        assert (links.degrees <= 4).all()


def test_in_degree_counts_the_bottom_links() -> None:
    snapshot = build_index(0.5).snapshot(include_bottom_links=True)
    bottom = snapshot.bottom_links
    assert bottom is not None
    expected = np.bincount(bottom.neighbors, minlength=len(snapshot.top_layers))
    np.testing.assert_array_equal(snapshot.bottom_in_degree, expected)
    assert (bottom.degrees <= 8).all()


def test_unreachable_nodes_match_a_plain_traversal() -> None:
    snapshot = build_index(1.0).snapshot(include_bottom_links=True)
    bottom = snapshot.bottom_links
    assert bottom is not None
    seen = {snapshot.entry_point}
    stack = [snapshot.entry_point]
    while stack:
        node = stack.pop()
        for neighbor in bottom.neighbors[bottom.offsets[node]:bottom.offsets[node + 1]]:
            if int(neighbor) not in seen:
                seen.add(int(neighbor))
                stack.append(int(neighbor))
    missing = sorted(set(range(len(snapshot.top_layers))) - seen)
    np.testing.assert_array_equal(snapshot.unreachable, missing)


def test_reachability_on_a_hand_built_graph() -> None:
    links = np.array([[1, 0], [2, 0], [0, 0], [0, 0]], dtype=np.int32)
    counts = np.array([1, 1, 1, 0], dtype=np.int32)
    np.testing.assert_array_equal(reachable_from(links, counts, 4, 0),
                                  [True, True, True, False])
    np.testing.assert_array_equal(reachable_from(links, counts, 4, 3),
                                  [False, False, False, True])


def test_snapshot_is_read_only_and_independent() -> None:
    index = build_index(0.5)
    snapshot = index.snapshot()
    with pytest.raises(ValueError):
        snapshot.top_layers[0] = 5
    before = snapshot.layer_sizes
    index_more = build_index(0.5)
    assert index_more.snapshot().layer_sizes == before


def test_empty_index_has_no_snapshot() -> None:
    index = HnswIndex(IndexConfig(8, Metric.COSINE, 4, 32), LabelAwarePolicy(4, 0.0), 5)
    with pytest.raises(ValueError):
        index.snapshot()
