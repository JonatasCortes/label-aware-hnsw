"""Quality measures of a search and how a set of queries is summarized."""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum


class ClassGroup(Enum):
    """Size bucket of a class: the smallest, middle or largest third of the classes."""

    FEW = "few"
    MEDIUM = "medium"
    MANY = "many"


class Measure(Enum):
    """A way of judging the neighbors an index returns for a query.

    Each measure is read over the first ``k`` returned neighbors, see
    ``MeasureAt``. All measures are fractions between 0 and 1, so a
    difference between two of them can be read in percentage points.

    Attributes
    ----------
    RECALL : str
        Fraction of the ``k`` exact nearest neighbors found among the first
        ``k`` neighbors returned by the index.
    PURITY : str
        Fraction of the first ``k`` returned neighbors that share the class
        of the query. With ``k=1`` it is the accuracy of the nearest neighbor
        classifier.
    VOTE_ACCURACY : str
        1 when the most frequent class among the first ``k`` returned
        neighbors is the class of the query, 0 otherwise. Averaged over
        queries it is the accuracy of a k-nearest-neighbors classifier. With
        ``k=1`` it is equal to the purity.
    """

    RECALL = "recall"
    PURITY = "purity"
    VOTE_ACCURACY = "vote accuracy"

    @property
    def grows_with_cost(self) -> bool:
        """Tell whether spending more distance computations never lowers it.

        Returns
        -------
        bool
            ``True`` only for recall. Class based measures depend on the
            embeddings as well, so they can fluctuate as the cost grows.
        """
        return self is Measure.RECALL


@dataclass(frozen=True)
class MeasureAt:
    """A measure read over the first ``k`` neighbors of each query.

    Attributes
    ----------
    measure : Measure
        What is measured.
    k : int
        How many of the returned neighbors are considered, at least 1.
    """

    measure: Measure
    k: int

    def __post_init__(self) -> None:
        if self.k < 1:
            raise ValueError("k must be at least 1.")

    @property
    def label(self) -> str:
        """Return the name used in tables, such as ``recall@10``."""
        return f"{self.measure.value}@{self.k}"


@dataclass(frozen=True)
class GroupScore:
    """Mean score of the queries that belong to one class group.

    Attributes
    ----------
    score : float
        Mean score of the queries of the group.
    queries : int
        How many queries the mean was computed from.
    """

    score: float
    queries: int


@dataclass(frozen=True)
class ScoreSummary:
    """One measure over a whole query set, with the breakdown by class group.

    Attributes
    ----------
    overall : float
        Mean score of all queries.
    by_group : Mapping[ClassGroup, GroupScore]
        Mean score of each group that has at least one query. Empty when the
        queries have no labels.
    """

    overall: float
    by_group: Mapping[ClassGroup, GroupScore]

    def score_of(self, group: ClassGroup | None) -> float | None:
        """Return the mean score of one class group, or the overall one.

        Parameters
        ----------
        group : ClassGroup | None
            Class group to read, or ``None`` for the overall score.

        Returns
        -------
        float | None
            The mean score, or ``None`` when the group has no queries.
        """
        if group is None:
            return self.overall
        group_score = self.by_group.get(group)
        return None if group_score is None else group_score.score
