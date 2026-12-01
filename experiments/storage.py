"""Saves and loads the raw result of one (ratio, seed) run as JSON.

Keeping raw results on disk allows pooling and reporting again without
running any index.
"""

import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy import float32, int32, int64, intp
from numpy.typing import NDArray

from src.core.stats import SearchStats
from src.core.types import ClassGroup, GroupRecall, RecallReport, IndexArray, Labels
from src.evaluation.benchmark import AlgorithmResult, CurvePoint, PerQuery


@dataclass(frozen=True)
class RunRecord:
    """Result of every algorithm for one ratio and one seed.

    Attributes
    ----------
    seed : int
        Seed used for the data and the policies.
    ratio : float | None
        Imbalance ratio, or ``None`` for the natural distribution.
    base_size : int
        Number of indexed vectors.
    query_count : int
        Number of queries.
    results : tuple[AlgorithmResult, ...]
        One result per algorithm, baseline first.
    """

    seed: int
    ratio: float | None
    base_size: int
    query_count: int
    results: tuple[AlgorithmResult, ...]
    query_labels: Labels | None = field(default=None, compare=False)
    class_labels: Labels | None = field(default=None, compare=False)
    class_sizes: IndexArray | None = field(default=None, compare=False)


def ratio_tag(ratio: float | None) -> str:
    """Return the text that identifies a ratio in file names."""
    return "natural" if ratio is None else f"{ratio:g}"


def run_path(directory: Path, ratio: float | None, seed: int) -> Path:
    """Return the file that holds the run of a ratio and a seed."""
    return directory / f"ratio_{ratio_tag(ratio)}_seed_{seed}.json"


def save_run(path: Path, record: RunRecord) -> None:
    """Write a run to ``path``, creating the folder when needed.

    When the run has per-query data, it goes to a ``.npz`` next to the JSON.
    """
    payload: dict[str, Any] = {
        "seed": record.seed,
        "ratio": record.ratio,
        "base_size": record.base_size,
        "query_count": record.query_count,
        "results": [_result_to_dict(result) for result in record.results],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1))
    arrays = _per_query_arrays(record)
    if arrays is not None:
        np.savez_compressed(path.with_suffix(".npz"), **arrays)  # type: ignore


def load_run(path: Path) -> RunRecord:
    """Read a run written by ``save_run``, with its per-query data if saved."""
    payload: dict[str, Any] = json.loads(path.read_text())
    record = RunRecord(payload["seed"], payload["ratio"], payload["base_size"],
                       payload["query_count"],
                       tuple(_result_from_dict(item) for item in payload["results"]))
    arrays_path = path.with_suffix(".npz")
    return _with_per_query(record, arrays_path) if arrays_path.exists() else record


def _per_query_arrays(record: RunRecord) -> dict[str, NDArray[Any]] | None:
    if (record.query_labels is None or record.class_labels is None
            or record.class_sizes is None
            or any(result.per_query is None for result in record.results)):
        return None
    arrays: dict[str, NDArray[Any]] = {"query_labels": record.query_labels,
                                       "class_labels": record.class_labels,
                                       "class_sizes": record.class_sizes}
    for position, result in enumerate(record.results):
        assert result.per_query is not None
        arrays[f"recalls_{position}"] = result.per_query.recalls
        arrays[f"distances_{position}"] = result.per_query.distances
    return arrays


def _with_per_query(record: RunRecord, path: Path) -> RunRecord:
    with np.load(path) as archive:
        results = tuple(
            replace(result, per_query=PerQuery(
                np.asarray(archive[f"recalls_{position}"], dtype=float32),
                np.asarray(archive[f"distances_{position}"], dtype=int32)))
            for position, result in enumerate(record.results))
        return replace(
            record, results=results,
            query_labels=np.asarray(archive["query_labels"], dtype=int64),
            class_labels=np.asarray(archive["class_labels"], dtype=int64),
            class_sizes=np.asarray(archive["class_sizes"], dtype=intp))


def load_runs(directory: Path, ratio: float | None, seeds: Sequence[int]) -> list[RunRecord]:
    """Read the runs of a ratio for the given seeds, in that order."""
    return [load_run(run_path(directory, ratio, seed)) for seed in seeds]


def _result_to_dict(result: AlgorithmResult) -> dict[str, Any]:
    stats = result.build_stats
    return {
        "name": result.name,
        "build_seconds": result.build_seconds,
        "build_stats": {
            "distance_computations": stats.distance_computations,
            "nodes_visited": stats.nodes_visited,
            "hops_per_layer": {str(layer): hops
                               for layer, hops in stats.hops_per_layer.items()},
        },
        "curve": [_point_to_dict(point) for point in result.curve],
    }


def _point_to_dict(point: CurvePoint) -> dict[str, Any]:
    return {
        "candidates": point.candidates,
        "overall": point.recall.overall,
        "by_group": {group.value: {"recall": group_recall.recall,
                                   "queries": group_recall.queries}
                     for group, group_recall in point.recall.by_group.items()},
        "distances": point.mean_distance_computations,
        "visited": point.mean_nodes_visited,
        "hops": point.mean_hops,
    }


def _result_from_dict(data: dict[str, Any]) -> AlgorithmResult:
    saved = data["build_stats"]
    stats = SearchStats(saved["distance_computations"], saved["nodes_visited"],
                        Counter({int(layer): hops for layer, hops
                                 in saved["hops_per_layer"].items()}))
    curve = tuple(_point_from_dict(item) for item in data["curve"])
    return AlgorithmResult(data["name"], stats, data["build_seconds"], curve)


def _point_from_dict(data: dict[str, Any]) -> CurvePoint:
    by_group = {ClassGroup(name): GroupRecall(entry["recall"], entry["queries"])
                for name, entry in data["by_group"].items()}
    return CurvePoint(data["candidates"], RecallReport(data["overall"], by_group),
                      data["distances"], data["visited"], data["hops"])
