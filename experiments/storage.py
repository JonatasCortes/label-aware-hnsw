"""Saves and loads the raw result of one (condition, seed) run.

Each run is two files in ``<root>/<dataset>/raw``: a JSON with everything
that is small and worth reading (condition, settings, classes of each
checkpoint, curves, exact reference, costs) and an ``.npz`` with the
per-query arrays. Keeping raw results on disk allows pooling and reporting
again without running any index. The layout is the same for every dataset.

The JSON is written last, so its existence means the run is complete. Both
files are written to a temporary name and renamed, so an interruption never
leaves a half-written file behind.
"""

import json
import os
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, cast

import numpy as np
from numpy import float32, int32, int64, intp

from src.config import IndexConfig
from src.core.space import Metric
from src.core.stats import SearchStats
from src.evaluation.benchmark import (AlgorithmResult, BenchmarkReport,
                                      BenchmarkSettings, CheckpointReport,
                                      CurvePoint, PerQuery)
from src.evaluation.scores import (ClassGroup, GroupScore, Measure, MeasureAt,
                                   ScoreSummary)

from experiments.spec import Condition

FORMAT_VERSION = 3


class StaleRunError(ValueError):
    """A saved run has another format or configuration than the current one."""


@dataclass(frozen=True, eq=False)
class RunRecord:
    """Everything saved about one run of one condition with one seed.

    What depends on the size of the base (vectors, classes, queries) belongs
    to each checkpoint of the report; ``report.final`` is the complete base.

    Attributes
    ----------
    dataset : str
        Name of the dataset.
    condition : Condition
        Condition that was run.
    seed : int
        Seed of the run.
    fingerprint : str
        Hash of the configuration, see ``ExperimentSpec.fingerprint``.
    index : IndexConfig
        Index settings used.
    settings : BenchmarkSettings
        Benchmark settings used, with the base fractions of the condition.
    elapsed_seconds : float
        Wall-clock time of the whole run, data preparation included.
    report : BenchmarkReport
        Result of the benchmark.
    """

    dataset: str
    condition: Condition
    seed: int
    fingerprint: str
    index: IndexConfig
    settings: BenchmarkSettings
    elapsed_seconds: float
    report: BenchmarkReport

    def __post_init__(self) -> None:
        fractions = tuple(checkpoint.base_fraction
                          for checkpoint in self.report.checkpoints)
        if fractions != self.condition.base_fractions:
            raise ValueError(
                "the checkpoints do not match the base fractions of the condition.")


def save_run(root: Path, record: RunRecord) -> Path:
    """Write a run to disk, replacing a previous one.

    Parameters
    ----------
    root : Path
        Results folder.
    record : RunRecord
        Run to save.

    Returns
    -------
    Path
        The JSON file of the run.
    """
    json_path, npz_path = _run_paths(root, record.dataset, record.condition,
                                     record.seed)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    arrays = cast(dict[str, Any], _arrays_of(record.report))
    _atomic_write(npz_path, lambda file: np.savez_compressed(file, **arrays))
    text = json.dumps(_record_to_json(record), indent=1)
    _atomic_write(json_path, lambda file: file.write(text.encode("utf-8")))
    return json_path


def check_run(root: Path, dataset: str, condition: Condition, seed: int, fingerprint: str) -> bool:
    """Tell whether a reusable run is saved, without reading its arrays.

    Parameters
    ----------
    root : Path
        Results folder.
    dataset : str
        Name of the dataset.
    condition : Condition
        Condition of the run.
    seed : int
        Seed of the run.
    fingerprint : str
        Fingerprint of the current configuration.

    Returns
    -------
    bool
        ``True`` when the run is saved and can be reused, ``False`` when
        there is none.

    Raises
    ------
    StaleRunError
        When the saved run has another format version or configuration.
    ValueError
        When the files are corrupt, incomplete or belong to another run.
    """
    return _read_header(root, dataset, condition, seed, fingerprint) is not None


def load_run(root: Path, dataset: str, condition: Condition, seed: int, fingerprint: str) -> RunRecord | None:
    """Read a saved run.

    Parameters and errors are those of ``check_run``.

    Returns
    -------
    RunRecord | None
        The saved run, or ``None`` when there is none.
    """
    data = _read_header(root, dataset, condition, seed, fingerprint)
    if data is None:
        return None
    with np.load(_run_paths(root, dataset, condition, seed)[1]) as arrays:
        return _record_from_json(data, condition, arrays)


def _run_paths(root: Path, dataset: str, condition: Condition, seed: int) -> tuple[Path, Path]:
    folder = root / dataset / "raw"
    stem = f"{condition.key}_seed_{seed}"
    return folder / f"{stem}.json", folder / f"{stem}.npz"


def _read_header(root: Path, dataset: str, condition: Condition, seed: int, fingerprint: str) -> dict[str, Any] | None:
    """Read and validate the JSON of a run. The version is checked first."""
    json_path, npz_path = _run_paths(root, dataset, condition, seed)
    if not json_path.exists():
        return None
    try:
        data: dict[str, Any] = json.loads(
            json_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{json_path} is corrupt: {error}") from error
    if data.get("format_version") != FORMAT_VERSION:
        raise StaleRunError(
            f"{json_path} has format version {data.get('format_version')}, "
            f"expected {FORMAT_VERSION}.")
    if data["fingerprint"] != fingerprint:
        raise StaleRunError(
            f"{json_path} was made with another configuration "
            f"({data['fingerprint']}, now {fingerprint}).")
    if (data["dataset"], data["seed"]) != (dataset, seed) or \
            _condition_from_json(data["condition"]) != condition:
        raise ValueError(f"{json_path} does not belong to this run.")
    if not npz_path.exists():
        raise ValueError(
            f"{npz_path} is missing, delete {json_path} to run again.")
    return data


def _atomic_write(path: Path, write: Callable[[BinaryIO], Any]) -> None:
    temp = path.with_name(path.name + ".tmp")
    try:
        with open(temp, "wb") as file:
            write(file)
        os.replace(temp, path)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise


def _positions_key(checkpoint: int) -> str:
    return f"c{checkpoint}_query_positions"


def _query_sizes_key(checkpoint: int) -> str:
    return f"c{checkpoint}_query_class_sizes"


def _array_key(checkpoint: int, algorithm: int, name: str) -> str:
    return f"c{checkpoint}_a{algorithm}_{name}"


def _score_name(key: MeasureAt) -> str:
    return f"{key.measure.name}_{key.k}"


def _arrays_of(report: BenchmarkReport) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {}
    for c, checkpoint in enumerate(report.checkpoints):
        arrays[_positions_key(c)] = checkpoint.query_positions
        arrays[_query_sizes_key(c)] = checkpoint.query_class_sizes
        for a, result in enumerate(checkpoint.results):
            arrays[_array_key(c, a, "distances")] = result.per_query.distances
            for key, matrix in result.per_query.scores.items():
                arrays[_array_key(c, a, _score_name(key))] = matrix
    return arrays


def _record_to_json(record: RunRecord) -> dict[str, Any]:
    return {
        "format_version": FORMAT_VERSION,
        "dataset": record.dataset,
        "seed": record.seed,
        "fingerprint": record.fingerprint,
        "condition": {"classes": record.condition.classes,
                      "tail_ratio": record.condition.tail_ratio,
                      "base_fractions": list(record.condition.base_fractions)},
        "index": {"dimension": record.index.dimension,
                  "metric": record.index.metric.name,
                  "max_neighbors": record.index.max_neighbors,
                  "construction_candidates": record.index.construction_candidates,
                  "bottom_layer_factor": record.index.bottom_layer_factor},
        "settings": {"ks": list(record.settings.ks),
                     "candidates": list(record.settings.candidates),
                     "base_fractions": list(record.settings.base_fractions)},
        "elapsed_seconds": record.elapsed_seconds,
        "checkpoints": [_checkpoint_to_json(checkpoint)
                        for checkpoint in record.report.checkpoints],
    }


def _checkpoint_to_json(checkpoint: CheckpointReport) -> dict[str, Any]:
    return {"base_fraction": checkpoint.base_fraction,
            "base_size": checkpoint.base_size,
            "classes": checkpoint.classes.tolist(),
            "class_sizes": checkpoint.class_sizes.tolist(),
            "exact_reference": _quality_to_json(checkpoint.exact_reference),
            "results": [_result_to_json(result) for result in checkpoint.results]}


def _result_to_json(result: AlgorithmResult) -> dict[str, Any]:
    stats = result.build_stats
    return {"name": result.name,
            "build_stats": {
                "distance_computations": stats.distance_computations,
                "nodes_visited": stats.nodes_visited,
                "hops_per_layer": {str(layer): count for layer, count
                                   in sorted(stats.hops_per_layer.items())}},
            "build_seconds": result.build_seconds,
            "layer_sizes": list(result.layer_sizes),
            "curve": [{"candidates": point.candidates,
                       "quality": _quality_to_json(point.quality),
                       "mean_distance_computations": point.mean_distance_computations,
                       "mean_nodes_visited": point.mean_nodes_visited,
                       "mean_hops": point.mean_hops,
                       "mean_hops_per_layer": list(point.mean_hops_per_layer)}
                      for point in result.curve]}


def _quality_to_json(quality: Mapping[MeasureAt, ScoreSummary]) -> list[dict[str, Any]]:
    return [{"measure": key.measure.name, "k": key.k,
             "overall": summary.overall,
             "by_group": {group.value: {"score": group_score.score,
                                        "queries": group_score.queries}
                          for group, group_score in summary.by_group.items()}}
            for key, summary in quality.items()]


def _condition_from_json(data: Mapping[str, Any]) -> Condition:
    return Condition(data["classes"], data["tail_ratio"],
                     tuple(data["base_fractions"]))


def _record_from_json(data: Mapping[str, Any], condition: Condition, arrays: Mapping[str, np.ndarray]) -> RunRecord:
    index = data["index"]
    settings = data["settings"]
    checkpoints = tuple(_checkpoint_from_json(c, entry, arrays)
                        for c, entry in enumerate(data["checkpoints"]))
    return RunRecord(
        data["dataset"], condition, data["seed"], data["fingerprint"],
        IndexConfig(index["dimension"], Metric[index["metric"]],
                    index["max_neighbors"], index["construction_candidates"],
                    index["bottom_layer_factor"]),
        BenchmarkSettings(tuple(settings["ks"]), tuple(settings["candidates"]),
                          tuple(settings["base_fractions"])),
        data["elapsed_seconds"], BenchmarkReport(checkpoints))


def _checkpoint_from_json(c: int, data: Mapping[str, Any], arrays: Mapping[str, np.ndarray]) -> CheckpointReport:
    results = tuple(_result_from_json(c, a, entry, arrays)
                    for a, entry in enumerate(data["results"]))
    return CheckpointReport(
        data["base_fraction"], data["base_size"],
        np.asarray(data["classes"], dtype=int64),
        np.asarray(data["class_sizes"], dtype=int64),
        np.asarray(arrays[_positions_key(c)], dtype=intp),
        np.asarray(arrays[_query_sizes_key(c)], dtype=int64),
        _quality_from_json(data["exact_reference"]), results)


def _result_from_json(c: int, a: int, data: Mapping[str, Any], arrays: Mapping[str, np.ndarray]) -> AlgorithmResult:
    stats = data["build_stats"]
    curve = tuple(
        CurvePoint(point["candidates"], _quality_from_json(point["quality"]),
                   point["mean_distance_computations"],
                   point["mean_nodes_visited"], point["mean_hops"],
                   tuple(point["mean_hops_per_layer"]))
        for point in data["curve"])
    per_query = PerQuery(
        {key: np.asarray(arrays[_array_key(c, a, _score_name(key))], dtype=float32)
         for key in curve[0].quality},
        np.asarray(arrays[_array_key(c, a, "distances")], dtype=int32))
    return AlgorithmResult(
        data["name"],
        SearchStats(stats["distance_computations"], stats["nodes_visited"],
                    Counter({int(layer): count for layer, count
                             in stats["hops_per_layer"].items()})),
        data["build_seconds"], tuple(data["layer_sizes"]), curve, per_query)


def _quality_from_json(entries: list[Mapping[str, Any]]) -> dict[MeasureAt, ScoreSummary]:
    return {MeasureAt(Measure[entry["measure"]], entry["k"]):
            ScoreSummary(entry["overall"],
                         {ClassGroup(value): GroupScore(group["score"],
                                                        group["queries"])
                          for value, group in entry["by_group"].items()})
            for entry in entries}
