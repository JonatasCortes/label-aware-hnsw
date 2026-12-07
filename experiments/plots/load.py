"""Reads the CSV tables of every dataset found in the results folder.

Nothing here knows a dataset or a study by name: a dataset is any folder
``<root>/<name>/tables`` with all the tables. Figures get their data only from
here, and every table is checked when it is loaded, so a missing column or an
inconsistent number is reported before any figure is drawn.
"""

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.spec import RESULTS_ROOT, Axis

COMMON_COLUMNS = ("dataset", "condition", "classes_requested", "tail_ratio",
                  "base_fraction", "seed", "max_neighbors",
                  "construction_candidates", "classes", "base_size", "queries",
                  "mean_class_size", "imbalance")

REQUIRED_COLUMNS: Mapping[str, tuple[str, ...]] = {
    "studies": ("dataset", "study", "axis", "question", "condition",
                "position"),
    "curves": (*COMMON_COLUMNS, "algorithm", "candidates", "measure", "k",
               "group", "score", "group_queries", "distances_per_query",
               "nodes_visited", "hops"),
    "gains": (*COMMON_COLUMNS, "baseline", "challenger", "measure", "k",
              "group", "status", "gain_pp", "costs_compared"),
    "reference": (*COMMON_COLUMNS, "measure", "k", "group", "score",
                  "group_queries"),
    "scores_by_class_size": (*COMMON_COLUMNS, "algorithm", "candidates",
                             "measure", "k", "bin_start", "size_bin",
                             "bin_queries", "score", "distances_per_query"),
    "costs": (*COMMON_COLUMNS, "algorithm", "build_distances",
              "build_nodes_visited", "build_hops", "build_seconds"),
    "layers": (*COMMON_COLUMNS, "algorithm", "layer", "nodes", "build_hops"),
}

_TOLERANCE = 1e-6
_RUN_KEYS = ["dataset", "condition", "base_fraction", "seed"]

logger = logging.getLogger(__name__)


@dataclass(frozen=True, eq=False)
class Results:
    """The tables of every dataset, concatenated.

    Attributes
    ----------
    datasets : tuple[str, ...]
        Datasets loaded, in alphabetical order.
    tables : Mapping[str, pd.DataFrame]
        One data frame per name of ``REQUIRED_COLUMNS``. Every row belongs to
        one seed of one checkpoint of one condition.
    """

    datasets: tuple[str, ...]
    tables: Mapping[str, pd.DataFrame]

    @property
    def algorithms(self) -> tuple[str, str]:
        """Return the names of the baseline and of the challenger.

        Raises
        ------
        ValueError
            When the datasets do not all compare the same two algorithms.
        """
        pairs = self.tables["gains"][[
            "baseline", "challenger"]].drop_duplicates()
        if len(pairs) != 1:
            raise ValueError(
                "every dataset must compare the same two algorithms.")
        baseline, challenger = pairs.iloc[0]
        return str(baseline), str(challenger)

    def neighbors_of(self, dataset: str) -> int:
        """Return the ``max_neighbors`` of the index used on a dataset."""
        table = self.tables["curves"]
        return int(table.loc[table["dataset"] == dataset, "max_neighbors"].iloc[0])

    def study_points(self, name: str, axis: Axis) -> pd.DataFrame:
        """Return the rows of a table whose condition belongs to a study of one axis.

        Each row appears once, even when several studies of the axis list its
        condition. Partial fractions of the base are kept only for base size
        studies, because in the other studies they would mix two effects.
        Datasets without a study of the axis have no rows.

        Parameters
        ----------
        name : str
            Name of the table.
        axis : Axis
            What the studies vary.

        Returns
        -------
        pd.DataFrame
            Rows of the table, with its own columns only.
        """
        studies = self.tables["studies"]
        chosen = studies.loc[studies["axis"] == axis.value,
                             ["dataset", "condition"]].drop_duplicates()
        points = self.tables[name].merge(chosen, on=["dataset", "condition"])
        if axis is not Axis.BASE_SIZE:
            points = points[points["base_fraction"] == 1.0]
        return points.reset_index(drop=True)

    def main_conditions(self) -> pd.DataFrame:
        """Return the main condition of each dataset.

        The rule is fixed and never looks at a score: among the conditions
        with the complete base, the one with the most classes, then the
        largest imbalance, then the smallest key in alphabetical order. That
        is the full dataset with its most unbalanced version, which is where
        rare classes exist. Classes and imbalance are averaged over seeds.

        Returns
        -------
        pd.DataFrame
            Columns ``dataset`` and ``condition``, one row per dataset.
        """
        curves = self.tables["curves"]
        full = curves[curves["base_fraction"] == 1.0]
        per_condition = full.groupby(["dataset", "condition"], as_index=False).agg(
            classes=("classes", "mean"), imbalance=("imbalance", "mean"))
        ranked = per_condition.sort_values(
            ["dataset", "classes", "imbalance", "condition"],
            ascending=[True, False, False, True])
        return ranked.drop_duplicates("dataset")[
            ["dataset", "condition"]].reset_index(drop=True)

    def main_points(self, name: str) -> pd.DataFrame:
        """Return the rows of a table that belong to the main condition of each dataset.

        Parameters
        ----------
        name : str
            Name of the table.

        Returns
        -------
        pd.DataFrame
            Rows of the complete base, see ``main_conditions``.
        """
        table = self.tables[name]
        points = table[table["base_fraction"] == 1.0].merge(
            self.main_conditions(), on=["dataset", "condition"])
        return points.reset_index(drop=True)


def load_results(root: Path = RESULTS_ROOT) -> Results:
    """Load every dataset that has all the tables.

    Parameters
    ----------
    root : Path, default RESULTS_ROOT
        Results folder.

    Returns
    -------
    Results
        The concatenated tables, already checked.

    Raises
    ------
    ValueError
        When no dataset has all the tables, when a table lacks a column, or
        when the datasets do not compare the same algorithms.
    """
    folders: dict[str, Path] = {}
    for folder in sorted(root.glob("*/tables")):
        missing = [name for name in REQUIRED_COLUMNS
                   if not (folder / f"{name}.csv").exists()]
        if missing:
            logger.warning("dataset %s skipped, missing tables: %s",
                           folder.parent.name, ", ".join(missing))
            continue
        folders[folder.parent.name] = folder
    if not folders:
        raise ValueError(f"no dataset with all the tables in {root}.")
    tables = {name: _read_table(name, folders) for name in REQUIRED_COLUMNS}
    results = Results(tuple(folders), tables)
    _ = results.algorithms
    _check_reference(tables["reference"])
    _check_size_bins(tables["scores_by_class_size"])
    logger.info("loaded %d dataset(s): %s", len(folders), ", ".join(folders))
    return results


def _read_table(name: str, folders: Mapping[str, Path]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for _, folder in folders.items():
        frame = pd.read_csv(folder / f"{name}.csv")
        absent = [column for column in REQUIRED_COLUMNS[name]
                  if column not in frame.columns]
        if absent:
            raise ValueError(
                f"{folder / f'{name}.csv'} lacks the columns {absent}. "
                f"Run the experiment again to write the tables.")
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _check_reference(reference: pd.DataFrame) -> None:
    """Warn when the exact search does not have recall 1, which it must by definition."""
    recall = reference[(reference["measure"] == "RECALL")
                       & (reference["group"] == "overall")]
    wrong = recall[np.abs(recall["score"] - 1.0) > _TOLERANCE]
    if not wrong.empty:
        logger.warning("exact search recall differs from 1 in %d row(s), "
                       "the tables may be corrupt.", len(wrong))


def _check_size_bins(table: pd.DataFrame) -> None:
    """Warn when the size ranges of a measurement do not add up to its queries."""
    keys = [*_RUN_KEYS, "algorithm", "candidates", "measure", "k", "queries"]
    sums = table.groupby(keys, as_index=False)["bin_queries"].sum()
    wrong = sums[sums["bin_queries"] != sums["queries"]]
    if not wrong.empty:
        logger.warning("class size ranges do not add up to the queries in "
                       "%d measurement(s), the tables may be corrupt.",
                       len(wrong))
