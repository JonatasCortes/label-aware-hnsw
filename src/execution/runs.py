"""Runs: one index build with all its searches, or one draw of the layer policy alone.

Both start the same way: open the condition's dataset with the data stream
(regenerating it when it is generated), read the selected ids from the
condition's stored outputs, and draw the insertion permutation from the order
stream. The policy uses the policy stream, so a simulation and a build with
the same condition, replicate, order, ``alpha`` and ``M`` draw the same
layers.

Returned ids are stored without their distances: a returned neighbour is
either among the stored exact top-100 (whose distances are stored) or at
least as far as the 100th, so tie-aware recall@k (k <= 10) needs nothing
more. This halves the size of every build.

Node ids of the index are insertion positions. Every stored id is converted
to dataset numbering through ``node_ids`` (the dataset id of each node), which
is stored too, so arrays indexed by node stay interpretable.
"""

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy import float64, int8, int32
from numpy.typing import NDArray

from src.core import (HnswIndex, IndexConfig, LabelAwarePolicy, Metric, SearchConfig,
                      SearchResult)
from src.core.types import FloatArray, IdArray, Labels
from src.datasets import Dataset, order, source
from src.execution.conditions import (MISSING_ID, class_neighbors, distances_to,
                                      exact_neighbors, unit_vectors)
from src.protocol import BuildSpec, Measurement, RunSpec, SimulationSpec
from src.protocol.constants import (BOTTOM_LAYER_FACTOR, CLASS_EXACT_NEIGHBORS,
                                    CONSTRUCTION_CANDIDATES, EXACT_NEIGHBORS, MAX_RETURNED, METRIC)

Arrays = dict[str, NDArray[Any]]
_INSERT_BATCH = 50_000


@dataclass(frozen=True, eq=False)
class _RunData:
    """What a run needs from its condition, in insertion order."""

    dataset: Dataset
    condition: Arrays
    permutation: IdArray
    node_ids: IdArray
    labels: Labels


def _prepare(spec: RunSpec, condition: Arrays, data_dir: Path, fingerprint: str) -> _RunData:
    streams = spec.streams
    dataset = source(spec.condition.dataset).load(
        data_dir, np.random.default_rng(streams.data), **spec.condition.dataset_params)
    if dataset.fingerprint != fingerprint:
        raise ValueError(f"dataset {dataset.name} changed since its condition was computed.")
    base_ids: IdArray = condition["base_ids"]
    permutation = order(spec.order)(dataset.labels[base_ids], np.random.default_rng(streams.order))
    node_ids: IdArray = base_ids[permutation].astype(int32)
    return _RunData(dataset, condition, permutation.astype(int32), node_ids, dataset.labels[node_ids])


def run_simulation(spec: SimulationSpec, condition: Arrays, data_dir: Path, fingerprint: str) -> Arrays:
    """Draw the layers of the policy alone and count promoted nodes per class and layer.

    Parameters
    ----------
    spec : SimulationSpec
        The run.
    condition : Arrays
        Stored outputs of the run's condition.
    data_dir : Path
        Root of the prepared datasets.
    fingerprint : str
        Dataset fingerprint recorded by the condition.

    Returns
    -------
    Arrays
        ``classes`` (dataset labels, increasing) and ``promoted``: for each
        class and each layer ``l >= 1``, the nodes whose top layer is at least
        ``l``.
    """
    data = _prepare(spec, condition, data_dir, fingerprint)
    policy = LabelAwarePolicy(spec.max_neighbors, spec.alpha, seed=spec.streams.policy)
    top_layers = policy.assign_top_layers(data.labels)
    classes, inverse = np.unique(data.labels, return_inverse=True)
    highest = int(top_layers.max())
    promoted = np.zeros((len(classes), max(highest, 1)), dtype=int32)
    for layer in range(1, highest + 1):
        promoted[:, layer - 1] = np.bincount(inverse[top_layers >= layer], minlength=len(classes))
    return {"classes": classes, "promoted": promoted}


def run_build(spec: BuildSpec, condition: Arrays, data_dir: Path, fingerprint: str) -> Arrays:
    """Build one index in the run's order and measure it at each measurement point.

    At each point: the structure of the graph; one descent per query (it
    does not depend on ``ef``), recording the layer-0 entry node, its distance
    and the descent cost; then, for every ``ef``, the layer-0 search from that
    entry, and the two controls when requested (from the global entry point,
    and from the exact nearest neighbour). Points before the full base also
    store the exact answers of the inserted part.

    Parameters
    ----------
    spec : BuildSpec
        The run.
    condition : Arrays
        Stored outputs of the run's condition.
    data_dir : Path
        Root of the prepared datasets.
    fingerprint : str
        Dataset fingerprint recorded by the condition.

    Returns
    -------
    Arrays
        ``permutation``, ``node_ids``, ``build_*`` counters, and per
        measurement ``m<i>_*`` arrays (see the module description).
    """
    data = _prepare(spec, condition, data_dir, fingerprint)
    vectors = unit_vectors(data.dataset.vectors[data.node_ids])
    queries = unit_vectors(data.dataset.vectors[condition["query_ids"]])
    config = IndexConfig(vectors.shape[1], Metric(METRIC), spec.max_neighbors,
                         CONSTRUCTION_CANDIDATES, BOTTOM_LAYER_FACTOR)
    index = HnswIndex(config, LabelAwarePolicy(spec.max_neighbors, spec.alpha, seed=spec.streams.policy),
                      len(vectors))
    arrays: Arrays = {"permutation": data.permutation, "node_ids": data.node_ids}
    build_seconds = 0.0
    for position, measurement in enumerate(spec.measurements):
        target = max(1, round(measurement.fraction * len(vectors)))
        while len(index) < target:
            stop = min(target, len(index) + _INSERT_BATCH)
            started = time.perf_counter()
            index.add(vectors[len(index):stop], data.labels[len(index):stop])
            build_seconds += time.perf_counter() - started
        arrays.update(_measure(f"m{position}", index, measurement, vectors[:target], queries, data))
    stats = index.build_stats
    arrays.update({"build_distance_computations": np.array(stats.distance_computations),
                   "build_nodes_visited": np.array(stats.nodes_visited),
                   "build_hops_per_layer": np.array(stats.hops_per_layer, dtype=np.int64),
                   "build_seconds": np.array(build_seconds)})
    return arrays


def _measure(tag: str, index: HnswIndex, measurement: Measurement, inserted: FloatArray, queries: FloatArray, data: _RunData) -> Arrays:
    node_ids = data.node_ids[:len(inserted)]

    def dataset_ids(nodes: IdArray) -> IdArray:
        mapped: IdArray = np.where(nodes == MISSING_ID, MISSING_ID, node_ids[nodes]).astype(int32)
        return mapped

    arrays: Arrays = _structure(tag, index, dataset_ids)
    if measurement.fraction < 1.0:
        exact_nodes, exact_distances = exact_neighbors(inserted, queries, EXACT_NEIGHBORS)
        query_labels = data.dataset.labels[data.condition["query_ids"]]
        class_nodes = class_neighbors(inserted, data.labels[:len(inserted)], queries, query_labels,
                                      CLASS_EXACT_NEIGHBORS)
        arrays.update({f"{tag}_exact_ids": dataset_ids(exact_nodes),
                       f"{tag}_exact_distances": exact_distances,
                       f"{tag}_class_exact_ids": dataset_ids(class_nodes)})
        nearest = exact_nodes[:, 0]
    else:
        nearest = _nodes_of(data.condition["exact_ids"][:, 0], data)

    layers = len(index.layer_sizes())
    descent = index.search(queries, SearchConfig(1, 1))
    entry = descent.entry_ids
    arrays.update({f"{tag}_entry_ids": dataset_ids(entry),
                   f"{tag}_entry_distances": distances_to(inserted, queries, entry),
                   f"{tag}_descent_distance_computations": descent.descent_distance_computations.astype(int32),
                   f"{tag}_descent_hops": descent.hops_per_layer(layers)[:, 1:].astype(int32)})
    starts = {"search": entry}
    if measurement.controls:
        global_entry = int(index.snapshot().entry_point)
        starts["no_hierarchy"] = np.full(len(queries), global_entry, dtype=int32)
        starts["best_entry"] = nearest.astype(int32)
    for name, start_nodes in starts.items():
        arrays.update(_searches(f"{tag}_{name}", index, measurement, queries, start_nodes, dataset_ids))
    return arrays


def _searches(prefix: str, index: HnswIndex, measurement: Measurement, queries: FloatArray, starts: IdArray, dataset_ids: Any) -> Arrays:
    grid = len(measurement.ef_grid)
    ids = np.full((grid, len(queries), MAX_RETURNED), MISSING_ID, dtype=int32)
    computations = np.zeros((grid, len(queries)), dtype=int32)
    visited = np.zeros_like(computations)
    hops = np.zeros_like(computations)
    seconds = np.zeros(grid, dtype=float64)
    for position, ef in enumerate(measurement.ef_grid):
        returned = min(ef, MAX_RETURNED)
        started = time.perf_counter()
        result: SearchResult = index.search_from(queries, starts, SearchConfig(returned, ef))
        seconds[position] = time.perf_counter() - started
        ids[position, :, :returned] = dataset_ids(result.ids)
        computations[position] = result.bottom_distance_computations
        visited[position] = result.bottom_nodes_visited
        hops[position] = result.hops_per_layer(1)[:, 0]
    return {f"{prefix}_ids": ids, f"{prefix}_distance_computations": computations, f"{prefix}_nodes_visited": visited,
            f"{prefix}_hops": hops, f"{prefix}_seconds": seconds}


def _structure(tag: str, index: HnswIndex, dataset_ids: Any) -> Arrays:
    snapshot = index.snapshot()
    upper = snapshot.upper_links
    nodes: IdArray = np.concatenate([links.nodes for links in upper]) if upper else np.empty(0, int32)
    neighbors: IdArray = np.concatenate([links.neighbors for links in upper]) if upper else np.empty(0, int32)
    degrees = np.concatenate([links.degrees for links in upper]) if upper else np.empty(0, np.int64)
    return {f"{tag}_top_layers": snapshot.top_layers.astype(int8),
            f"{tag}_entry_point": np.array(dataset_ids(np.array([snapshot.entry_point], dtype=int32))[0]),
            f"{tag}_upper_layer_sizes": np.array([len(links.nodes) for links in upper], dtype=int32),
            f"{tag}_upper_nodes": dataset_ids(nodes),
            f"{tag}_upper_degrees": degrees.astype(int32),
            f"{tag}_upper_neighbors": dataset_ids(neighbors),
            f"{tag}_bottom_in_degree": snapshot.bottom_in_degree.astype(int32),
            f"{tag}_unreachable": dataset_ids(snapshot.unreachable)}


def _nodes_of(dataset_ids: IdArray, data: _RunData) -> IdArray:
    """Node id of each dataset id of the base."""
    position_of = np.empty(len(data.permutation), dtype=int32)
    position_of[data.permutation] = np.arange(len(data.permutation), dtype=int32)
    base_positions = np.searchsorted(data.condition["base_ids"], dataset_ids)
    nodes: IdArray = position_of[base_positions]
    return nodes
