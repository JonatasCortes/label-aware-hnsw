"""Derived tables: one long-format CSV per kind of result, computed once per run and reused.

Reading a build and scoring its queries is the expensive step of the
analysis, so it is done once per run and stored in ``results/derived/``:

=============  ==============================================================
``quality``    retrieval per (measurement, search, ``ef``, ``k``, aggregate)
``entry``      entry node and embedding ceiling per (measurement, aggregate)
``layers``     size, coverage, effective classes, capped mass per layer
``graph``      layer-0 in-degree, orphans, unreachable per size range
``builds``     construction counters, layers and upper-layer memory per build
``promotion``  promoted and intended nodes per layer and size range (builds
               at the full base, and simulations)
``policy``     elasticity and layer sizes per build or simulation
``classes``    per-class recall, entry rank and nodes in layer >= 1 of every build
               at the full base
=============  ==============================================================

Every row starts with the columns that describe its run (``run``,
``condition``, ``order``, ``max_neighbors``, ``alpha``, ``replicate``).
``derived/sources.json`` records the runs (with fingerprints) the tables hold
and the version of this code; an update computes only the runs that are new
or changed, drops the rows of runs no longer planned, and recomputes
everything when ``ANALYSIS_VERSION`` changes.
"""

import csv
import json
import logging
import os
import time
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy import float64, int64
from numpy.typing import NDArray

from src.analysis.aggregation import Aggregates
from src.analysis.load import (BuildData, Catalogue, ConditionData, MeasurementData, RunRecord,
                               read_build, read_condition, read_promoted)
from src.analysis.queries import Truth, entry, normalised_purity, retrieval
from src.analysis.structure import (capped_mass, elasticity, graph_by_range, layer_composition,
                                    promoted_per_class, promotion_by_range, running_multipliers,
                                    upper_memory)
from src.protocol.constants import CONFIRMATORY_EF, CONFIRMATORY_K, KS

ANALYSIS_VERSION = 3
TABLES = ("quality", "entry", "layers", "graph", "builds", "promotion", "policy", "classes")
_SOURCES = "sources.json"
_TEXT_COLUMNS = frozenset({"run", "condition", "order", "search", "group", "kind"})
_LOGGER = logging.getLogger(__name__)
_PROMOTION_LAYERS = 2

Columns = dict[str, NDArray[Any]]


@dataclass(frozen=True, eq=False)
class Table:
    """Columns of equal length, by name.

    Text columns hold strings; every other column holds ``float64`` (whole
    numbers compare equal to ints).
    """

    columns: Mapping[str, NDArray[Any]]

    def __len__(self) -> int:
        return len(next(iter(self.columns.values()))) if self.columns else 0

    def __getitem__(self, name: str) -> NDArray[Any]:
        return self.columns[name]

    def where(self, **wanted: object) -> "Table":
        """Rows where every named column equals the value (or is in the collection) given."""
        mask = np.ones(len(self), dtype=bool)
        for name, value in wanted.items():
            column = self.columns[name]
            if isinstance(value, Collection) and not isinstance(value, str):
                mask &= np.isin(column, list(value))  # pyright: ignore[reportUnknownArgumentType]
            else:
                mask &= column == value
        return self.rows(mask)

    def rows(self, selection: NDArray[Any]) -> "Table":
        """Rows chosen by a boolean mask or an index array."""
        return Table({name: column[selection] for name, column in self.columns.items()})

    def split(self, *keys: str) -> dict[tuple[Any, ...], "Table"]:
        """Group rows by the values of some columns, keeping the row order within groups."""
        if len(self) == 0:
            return {}
        codes = [np.unique(self.columns[key], return_inverse=True) for key in keys]
        combined = np.zeros(len(self), dtype=int64)
        for values, inverse in codes:
            combined = combined * len(values) + inverse
        order = np.argsort(combined, kind="stable")
        boundaries = np.flatnonzero(np.diff(combined[order])) + 1
        groups: dict[tuple[Any, ...], Table] = {}
        for chunk in np.split(order, boundaries):
            first = chunk[0]
            key = tuple(_plain(self.columns[name][first]) for name in keys)
            groups[key] = self.rows(chunk)
        return groups

    def unique(self, name: str) -> list[Any]:
        """Distinct values of a column, sorted."""
        return [_plain(value) for value in np.unique(self.columns[name])]

    @staticmethod
    def concat(tables: Iterable["Table"]) -> "Table":
        """Stack tables with the same columns."""
        chosen = [table for table in tables if len(table)]
        if not chosen:
            return Table({})
        return Table({name: np.concatenate([table[name] for table in chosen]) for name in chosen[0].columns})

    def write(self, path: Path) -> None:
        """Write as CSV, atomically."""
        temporary = path.with_name(path.name + ".tmp")
        names = list(self.columns)
        with open(temporary, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(names)
            text = [self.columns[name].astype(str) if name in _TEXT_COLUMNS
                    else np.char.mod("%.10g", self.columns[name].astype(float64)) for name in names]
            writer.writerows(zip(*text, strict=True))
        os.replace(temporary, path)

    @staticmethod
    def read(path: Path) -> "Table":
        """Read a CSV written by ``write``."""
        with open(path, newline="") as handle:
            reader = csv.reader(handle)
            names = next(reader)
            values = list(zip(*reader, strict=True)) or [() for _ in names]
        return Table({name: np.array(column, dtype=str) if name in _TEXT_COLUMNS
                      else np.array(column, dtype=str).astype(float64) for name, column in zip(names, values, strict=True)})


def _plain(value: object) -> object:
    """A NumPy scalar as the Python value it holds."""
    if isinstance(value, np.generic):
        scalar = cast("np.generic[Any]", value)
        plain: object = scalar.item()
        return plain
    return value


class Tables:
    """The derived tables of a results folder, brought up to date on first use.

    Parameters
    ----------
    catalogue : Catalogue
        The plan and the state of its runs.
    data_dir : Path
        Prepared datasets (for labels).
    """

    def __init__(self, catalogue: Catalogue, data_dir: Path) -> None:
        self.__catalogue = catalogue
        self.__data_dir = data_dir
        self.__directory = catalogue.results_dir / "derived"
        self.__tables: dict[str, Table] | None = None

    def __getitem__(self, name: str) -> Table:
        if self.__tables is None:
            self.__tables = self.update()
        return self.__tables[name]

    def update(self) -> dict[str, Table]:
        """Compute the rows of new or changed runs and drop those of runs no longer complete."""
        self.__directory.mkdir(parents=True, exist_ok=True)
        wanted = {run.identity: run.fingerprint for run in self.__catalogue.complete_runs()}
        stored, tables = self.__read_stored()
        keep = {identity for identity, fingerprint in stored.items() if wanted.get(identity) == fingerprint}
        todo = [self.__catalogue.runs[identity] for identity in wanted if identity not in keep]
        if not todo and keep == set(stored):
            return tables
        tables = {name: table.rows(np.isin(table["run"], list(keep))) if len(table) else table
                  for name, table in tables.items()}
        _LOGGER.info("derived tables: %d runs to score, %d reused", len(todo), len(keep))
        fresh = self.__score(todo)
        tables = {name: Table.concat([tables[name], *(rows[name] for rows in fresh)]) for name in TABLES}
        for name, table in tables.items():
            table.write(self.__directory / f"{name}.csv")
        sources: dict[str, object] = {"version": ANALYSIS_VERSION,
                                      "runs": {identity: wanted[identity] for identity in sorted(wanted)}}
        (self.__directory / _SOURCES).write_text(json.dumps(sources, indent=1))
        return tables

    def __read_stored(self) -> tuple[dict[str, str], dict[str, Table]]:
        empty = {name: Table({}) for name in TABLES}
        try:
            sources = json.loads((self.__directory / _SOURCES).read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return {}, empty
        paths = {name: self.__directory / f"{name}.csv" for name in TABLES}
        if sources.get("version") != ANALYSIS_VERSION or not all(path.exists() for path in paths.values()):
            return {}, empty
        runs: dict[str, str] = sources["runs"]
        return runs, {name: Table.read(path) for name, path in paths.items()}

    def __score(self, runs: list[RunRecord]) -> list[dict[str, Table]]:
        results: list[dict[str, Table]] = []
        condition: ConditionData | None = None
        for count, run in enumerate(sorted(runs, key=lambda run: (run.condition, run.identity)), start=1):
            started = time.perf_counter()
            if condition is None or condition.record.identity != run.condition:
                condition = read_condition(self.__catalogue, run.condition, self.__data_dir)
            if run.kind == "build":
                rows = score_build(read_build(self.__catalogue, run, condition), condition)
            else:
                rows = score_simulation(run, *read_promoted(self.__catalogue, run), condition)
            results.append(rows)
            _LOGGER.info("scored %d/%d %s %s alpha=%s replicate=%d in %.1f s", count, len(runs), run.kind,
                         run.label, run.alpha, run.replicate, time.perf_counter() - started)
        return results


def _table(run: RunRecord, columns: Mapping[str, Any]) -> Table:
    """Prefix the run's describing columns to rows given as columns (scalars are broadcast)."""
    arrays = {name: np.asarray(value) for name, value in columns.items()}
    length = max((len(value) for value in arrays.values() if value.ndim), default=1)
    described: dict[str, Any] = {**run.describe(), **arrays}
    return Table({name: np.full(length, value) if np.ndim(value) == 0 else np.asarray(value)
                  for name, value in described.items()})


def _empty_rows() -> dict[str, list[Table]]:
    return {name: [] for name in TABLES}


def score_build(build: BuildData, condition: ConditionData) -> dict[str, Table]:
    """Every derived row of one build."""
    run = build.record
    rows = _empty_rows()
    for point in build.measurements:
        for name, table in _score_measurement(run, point, condition).items():
            rows[name].append(table)
    last = build.measurements[-1]
    labels = condition.labels[last.inserted]
    _, sizes, promoted = promoted_per_class(labels, last.top_layers, _PROMOTION_LAYERS)
    rows["promotion"].append(_table(run, {"kind": "build",
                                          **promotion_by_range(sizes, promoted, run.alpha, run.max_neighbors)}))
    rows["policy"].append(_table(run, _policy_columns("build", sizes, promoted)))
    counters = build.counters
    rows["builds"].append(_table(run, {
        "distance_computations": counters["build_distance_computations"],
        "nodes_visited": counters["build_nodes_visited"],
        "seconds": counters["build_seconds"],
        "layers": int(last.top_layers.max(initial=0)) + 1,
        "upper_memory": upper_memory(last.top_layers, run.max_neighbors),
        "nodes": len(last.top_layers)}))
    rows["classes"].append(_class_rows(run, last, condition))
    return {name: Table.concat(tables) for name, tables in rows.items()}


def score_simulation(run: RunRecord, classes: NDArray[int64], promoted: NDArray[Any], condition: ConditionData) -> dict[str, Table]:
    """Every derived row of one simulation of the policy."""
    base_classes, sizes = np.unique(condition.labels[condition.base_ids], return_counts=True)
    if not np.array_equal(base_classes, classes):
        raise ValueError(f"simulation {run.identity}: classes differ from its condition.")
    layers = np.zeros((len(classes), _PROMOTION_LAYERS), dtype=int64)
    width = min(_PROMOTION_LAYERS, promoted.shape[1])
    layers[:, :width] = promoted[:, :width]
    rows = _empty_rows()
    rows["promotion"].append(_table(run, {"kind": "simulation",
                                          **promotion_by_range(sizes, layers, run.alpha, run.max_neighbors)}))
    rows["policy"].append(_table(run, _policy_columns("simulation", sizes, layers)))
    return {name: Table.concat(tables) for name, tables in rows.items()}


def _policy_columns(kind: str, sizes: NDArray[np.integer], promoted: NDArray[np.integer]) -> dict[str, Any]:
    return {"kind": kind, "elasticity_1": elasticity(sizes, promoted[:, 0]),
            "elasticity_2": elasticity(sizes, promoted[:, 1]),
            "layer_1": int(promoted[:, 0].sum()), "layer_2": int(promoted[:, 1].sum()),
            "classes": len(sizes), "nodes": int(sizes.sum())}


def _truth(point: MeasurementData, condition: ConditionData, aggregates: Aggregates) -> Truth:
    return Truth(point.exact_ids, point.exact_distances, condition.query_labels, condition.labels,
                 aggregates.class_sizes)


def _score_measurement(run: RunRecord, point: MeasurementData, condition: ConditionData) -> dict[str, Table]:
    base_labels = condition.labels[point.inserted]
    aggregates = Aggregates.of(base_labels, condition.query_labels)
    truth = _truth(point, condition, aggregates)
    common = {"fraction": point.fraction}
    arrays = point.arrays
    descent = arrays["descent_distance_computations"].astype(float64)

    quality: list[Table] = []
    for search in point.searches:
        ids = arrays[f"{search}_ids"]
        bottom = arrays[f"{search}_distance_computations"].astype(float64)
        cost = bottom + descent if search == "search" else bottom
        for position, ef in enumerate(point.ef_grid):
            for k in KS:
                if ef < k:
                    continue
                scores = retrieval(ids[position], truth, k)
                metrics: dict[str, NDArray[Any]] = {
                    "recall": aggregates.mean(scores.recall),
                    "same_class_recall": aggregates.mean(scores.same_class_recall, scores.same_class_eligible),
                    "other_class_recall": aggregates.mean(scores.other_class_recall, scores.other_class_eligible),
                    "purity_difference": aggregates.mean(scores.purity_difference),
                    "cost": aggregates.mean(cost[position]),
                    "queries": aggregates.counts(),
                }
                quality.append(_table(run, {**common, "search": search, "ef": ef, "k": k,
                                            "group": aggregates.groups, "beta": aggregates.betas, **metrics}))

    entered = entry(arrays["entry_ids"], arrays["entry_distances"], truth, condition.sample_distances,
                    len(point.inserted))
    entry_columns: dict[str, Any] = {
        **common, "group": aggregates.groups, "beta": aggregates.betas,
        "median_log_rank": aggregates.median(entered.log_rank),
        "mean_log_rank": aggregates.mean(entered.log_rank),
        "in_top": aggregates.mean(entered.in_top), "same_class": aggregates.mean(entered.same_class),
        "nearest_same_class": aggregates.mean(entered.nearest_same_class),
        "descent_cost": aggregates.mean(descent), "queries": aggregates.counts()}
    for k in KS:
        purity, defined = normalised_purity(truth, k)
        entry_columns[f"purity_{k}"] = aggregates.mean(purity, defined)

    composition = layer_composition(base_labels, point.top_layers)
    multipliers = running_multipliers(base_labels, run.alpha)
    composition["capped_mass"] = np.array([capped_mass(multipliers, run.max_neighbors, int(layer))
                                           for layer in composition["layer"]])
    composition["intended_size"] = len(base_labels) / np.power(float(run.max_neighbors),
                                                               composition["layer"].astype(float64))

    _, node_inverse, node_sizes = np.unique(base_labels, return_inverse=True, return_counts=True)
    unreachable = np.isin(point.inserted, arrays["unreachable"])
    graph = graph_by_range(node_sizes[node_inverse], arrays["bottom_in_degree"], unreachable)
    return {"quality": Table.concat(quality), "entry": _table(run, entry_columns),
            "layers": _table(run, {**common, **composition}), "graph": _table(run, {**common, **graph})}


def _class_rows(run: RunRecord, point: MeasurementData, condition: ConditionData) -> Table:
    """Per-class mean recall@10 at the confirmatory ``ef``, recall@1 at ``ef = 1``, log entry rank and promoted nodes."""
    if point.fraction != 1.0:
        return Table({})
    aggregates = Aggregates.of(condition.labels[point.inserted], condition.query_labels)
    truth = _truth(point, condition, aggregates)
    ids = point.arrays["search_ids"]
    grid = list(point.ef_grid)
    recall_10 = retrieval(ids[grid.index(CONFIRMATORY_EF)], truth, CONFIRMATORY_K).recall
    recall_1 = retrieval(ids[grid.index(1)], truth, 1).recall
    log_rank = entry(point.arrays["entry_ids"], point.arrays["entry_distances"], truth,
                     condition.sample_distances, len(point.inserted)).log_rank
    classes, inverse, counts = np.unique(condition.query_labels, return_inverse=True, return_counts=True)

    def per_class(values: NDArray[float64]) -> NDArray[float64]:
        result: NDArray[float64] = np.bincount(inverse, weights=values, minlength=len(classes)) / counts
        return result

    sizes = np.zeros(len(classes), dtype=int64)
    sizes[inverse] = aggregates.class_sizes
    present = sizes > 0
    base_classes, _, promoted = promoted_per_class(condition.labels[point.inserted], point.top_layers, 1)
    return _table(run, {"class": classes[present], "size": sizes[present], "queries": counts[present],
                        "recall_10": per_class(recall_10)[present], "recall_1": per_class(recall_1)[present],
                        "log_rank": per_class(log_rank)[present],
                        "promoted": promoted[np.searchsorted(base_classes, classes[present]), 0]})
