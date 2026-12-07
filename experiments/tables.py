"""Writes the results of every run as long-format CSV tables.

One row is one observation, so the files load straight into pandas and can be
concatenated across datasets: every dataset gets the same files with the same
columns. Nothing here is aggregated over seeds, and only measured values are
written. Averaging, confidence intervals and tests are left to whoever plots.

Every table starts with the same columns, which describe one checkpoint of one
run. ``classes``, ``mean_class_size`` and ``imbalance`` refer to the part of
the base inserted at that checkpoint, and are empty for unlabeled data.

Files, in ``<folder>``:

- ``curves.csv``: score and cost of each algorithm at each candidate list size,
  per measure, ``k`` and class group.
- ``gains.csv``: gain of the challenger over the baseline in each seed, per
  measure, ``k`` and class group, averaged over the costs both curves cover.
  A seed that could not be compared is a row saying why, never an omission.
- ``gain_costs.csv``: the comparisons behind ``gains.csv``, one row per cost.
- ``reference.csv``: scores of the exact search, a reference for the others.
- ``scores_by_class_size.csv``: score and cost of the queries whose class
  size falls in each fixed range, at each candidate list size.
- ``class_sizes.csv``: number of vectors of each class.
- ``costs.csv``: cost of building each index.
- ``layers.csv``: nodes and build hops of each layer.
- ``hops.csv``: hops per query in each layer, at each candidate list size.
"""

import csv
import os
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from src.evaluation.comparison import Selection
from src.evaluation.scores import ClassGroup, MeasureAt, ScoreSummary

from experiments.aggregate import SeedGain, gain_of_seed
from experiments.storage import RunRecord

Row = list[Any]
RowsOf = Callable[[RunRecord, int], Iterator[Row]]

_COMMON = ["dataset", "condition", "classes_requested", "tail_ratio",
           "base_fraction", "seed", "max_neighbors",
           "construction_candidates", "classes", "base_size", "queries",
           "mean_class_size", "imbalance"]

# First class size of each range. Fixed before seeing any result.
_BIN_STARTS = (1, 8, 16, 32, 64, 128)


def write_tables(folder: Path, records: Sequence[RunRecord]) -> list[Path]:
    """Write every table for the given runs, replacing the previous files.

    Parameters
    ----------
    folder : Path
        Destination folder, created if needed.
    records : Sequence[RunRecord]
        Runs of one dataset, any conditions and seeds. Rows follow the order
        of the records, then of the checkpoints.

    Returns
    -------
    list[Path]
        The files written.
    """
    folder.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for name, (header, rows_of) in _TABLES.items():
        path = folder / f"{name}.csv"
        _write_csv(path, [*_COMMON, *header], _all_rows(records, rows_of))
        paths.append(path)
    return paths


def _all_rows(records: Sequence[RunRecord], rows_of: RowsOf) -> Iterator[Row]:
    for record in records:
        for position in range(len(record.report.checkpoints)):
            common = _common(record, position)
            for row in rows_of(record, position):
                yield common + row


def _common(record: RunRecord, position: int) -> Row:
    checkpoint = record.report.checkpoints[position]
    condition = record.condition
    return [record.dataset, condition.key, condition.classes,
            condition.tail_ratio, checkpoint.base_fraction, record.seed,
            record.index.max_neighbors, record.index.construction_candidates,
            len(checkpoint.classes) or None, checkpoint.base_size,
            checkpoint.query_count, checkpoint.mean_class_size,
            checkpoint.imbalance]


def _curve_rows(record: RunRecord, position: int) -> Iterator[Row]:
    for result in record.report.checkpoints[position].results:
        for point in result.curve:
            for key, summary in point.quality.items():
                for selection in _selections(summary):
                    yield [result.name, point.candidates, key.measure.name,
                           key.k, _selection_name(selection),
                           summary.score_of(selection),
                           _queries(summary, selection),
                           point.mean_distance_computations,
                           point.mean_nodes_visited, point.mean_hops]


def _comparisons(record: RunRecord, position: int) -> Iterator[tuple[Row, SeedGain]]:
    """Yield the identifying columns and the comparison of every measure and group."""
    results = record.report.checkpoints[position].results
    baseline, challenger = results[0], results[1]
    for key, summary in baseline.curve[0].quality.items():
        for selection in _selections(summary):
            names: Row = [baseline.name, challenger.name,
                          *_key_columns(key), _selection_name(selection)]
            yield names, gain_of_seed(baseline, challenger, key, selection)


def _gain_rows(record: RunRecord, position: int) -> Iterator[Row]:
    for names, gain in _comparisons(record, position):
        yield [*names, gain.status.value, gain.gain_points, len(gain.rows)]


def _gain_cost_rows(record: RunRecord, position: int) -> Iterator[Row]:
    for names, gain in _comparisons(record, position):
        for row in gain.rows:
            yield [*names, row.cost, row.baseline_score,
                   row.challenger_score, row.gain_points]


def _reference_rows(record: RunRecord, position: int) -> Iterator[Row]:
    reference = record.report.checkpoints[position].exact_reference
    for key, summary in reference.items():
        for selection in _selections(summary):
            yield [*_key_columns(key), _selection_name(selection),
                   summary.score_of(selection), _queries(summary, selection)]


def _class_size_rows(record: RunRecord, position: int) -> Iterator[Row]:
    checkpoint = record.report.checkpoints[position]
    for label, size in zip(checkpoint.classes.tolist(),
                           checkpoint.class_sizes.tolist()):
        yield [label, size]


def _size_score_rows(record: RunRecord, position: int) -> Iterator[Row]:
    checkpoint = record.report.checkpoints[position]
    if len(checkpoint.query_class_sizes) == 0:
        return
    bins = np.searchsorted(_BIN_STARTS, checkpoint.query_class_sizes,
                           side="right") - 1
    for number in sorted(set(bins.tolist())):
        chosen = bins == number
        columns: Row = [_BIN_STARTS[number], _bin_label(number),
                        int(chosen.sum())]
        for result in checkpoint.results:
            costs = result.per_query.distances[:, chosen].mean(axis=1).tolist()
            for key, matrix in result.per_query.scores.items():
                scores = matrix[:, chosen].mean(axis=1).tolist()
                for point, score, cost in zip(result.curve, scores, costs):
                    yield [result.name, point.candidates, *_key_columns(key),
                           *columns, score, cost]


def _bin_label(number: int) -> str:
    if number == len(_BIN_STARTS) - 1:
        return f"{_BIN_STARTS[number]}+"
    return f"{_BIN_STARTS[number]}-{_BIN_STARTS[number + 1] - 1}"


def _cost_rows(record: RunRecord, position: int) -> Iterator[Row]:
    for result in record.report.checkpoints[position].results:
        stats = result.build_stats
        yield [result.name, stats.distance_computations, stats.nodes_visited,
               stats.total_hops, result.build_seconds]


def _layer_rows(record: RunRecord, position: int) -> Iterator[Row]:
    for result in record.report.checkpoints[position].results:
        for layer, nodes in enumerate(result.layer_sizes):
            yield [result.name, layer, nodes,
                   result.build_stats.hops_per_layer.get(layer, 0)]


def _hop_rows(record: RunRecord, position: int) -> Iterator[Row]:
    for result in record.report.checkpoints[position].results:
        for point in result.curve:
            for layer, hops in enumerate(point.mean_hops_per_layer):
                yield [result.name, point.candidates, layer, hops]


def _key_columns(key: MeasureAt) -> Row:
    return [key.measure.name, key.k]


def _selections(summary: ScoreSummary) -> list[Selection]:
    return [None, *[group for group in ClassGroup if group in summary.by_group]]


def _selection_name(selection: Selection) -> str:
    return "overall" if selection is None else selection.value


def _queries(summary: ScoreSummary, selection: Selection) -> int | None:
    if selection is None:
        return None
    return summary.by_group[selection].queries


def _write_csv(path: Path, header: Sequence[str], rows: Iterable[Row]) -> None:
    temp = path.with_name(path.name + ".tmp")
    try:
        with open(temp, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(header)
            for row in rows:
                writer.writerow("" if value is None else value
                                for value in row)
        os.replace(temp, path)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise


_GAIN_KEY = ["baseline", "challenger", "measure", "k", "group"]

_TABLES: dict[str, tuple[list[str], RowsOf]] = {
    "curves": (["algorithm", "candidates", "measure", "k", "group", "score",
                "group_queries", "distances_per_query", "nodes_visited",
                "hops"], _curve_rows),
    "gains": ([*_GAIN_KEY, "status", "gain_pp", "costs_compared"], _gain_rows),
    "gain_costs": ([*_GAIN_KEY, "distances_per_query", "baseline_score",
                    "challenger_score", "gain_pp"], _gain_cost_rows),
    "reference": (["measure", "k", "group", "score", "group_queries"],
                  _reference_rows),
    "class_sizes": (["class", "size"], _class_size_rows),
    "scores_by_class_size": (["algorithm", "candidates", "measure", "k",
                              "bin_start", "size_bin", "bin_queries", "score",
                              "distances_per_query"], _size_score_rows),
    "costs": (["algorithm", "build_distances", "build_nodes_visited",
               "build_hops", "build_seconds"], _cost_rows),
    "layers": (["algorithm", "layer", "nodes", "build_hops"], _layer_rows),
    "hops": (["algorithm", "candidates", "layer", "mean_hops"], _hop_rows),

}
