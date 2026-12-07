"""Markdown tables of the benchmark results."""

from collections.abc import Mapping, Sequence

from src.evaluation.benchmark import AlgorithmResult
from src.evaluation.comparison import EqualCostRow, Selection
from src.evaluation.scores import ClassGroup, Measure, MeasureAt, ScoreSummary


def format_curve(result: AlgorithmResult, measure: MeasureAt) -> str:
    """Format the score against cost points of one algorithm for one measure.

    Parameters
    ----------
    result : AlgorithmResult
        Measurements of one algorithm.
    measure : MeasureAt
        Measure and ``k`` shown in the score columns. It must have been
        computed.

    Returns
    -------
    str
        Markdown table with one row per candidate list size. Each class group
        shows its score and, in parentheses, how many queries it has.
    """
    if any(measure not in point.quality for point in result.curve):
        raise ValueError(
            f"{measure.label} was not measured for {result.name}.")
    headers = ["candidates", "distances/query", "nodes visited", "hops",
               "overall", *[group.value for group in ClassGroup]]
    rows = [[str(point.candidates),
             f"{point.mean_distance_computations:.1f}",
             f"{point.mean_nodes_visited:.1f}",
             f"{point.mean_hops:.1f}",
             f"{point.quality[measure].overall:.3f}",
             *[_group_cell(point.quality[measure], group)
               for group in ClassGroup]]
            for point in result.curve]
    return f"**{result.name}** ({measure.label})\n\n{markdown_table(headers, rows)}"


def format_equal_cost(rows: Sequence[EqualCostRow], measure: MeasureAt, baseline_name: str, challenger_name: str) -> str:
    """Format one measure of two algorithms compared at the same costs.

    Parameters
    ----------
    rows : Sequence[EqualCostRow]
        Output of ``compare_at_equal_cost`` for ``measure``.
    measure : MeasureAt
        Measure and ``k`` the rows refer to, used to name the first column.
    baseline_name : str
        Name shown for the reference algorithm.
    challenger_name : str
        Name shown for the algorithm being evaluated.

    Returns
    -------
    str
        Markdown table. The last column is the gain in percentage points,
        with an explicit sign. Without rows, only the header is shown.
    """
    headers = [f"{measure.label} of", "distances/query", baseline_name,
               challenger_name, "gain (pp)"]
    table_rows = [[_selection_label(row.selection),
                   f"{row.cost:.1f}",
                   f"{row.baseline_score:.3f}",
                   f"{row.challenger_score:.3f}",
                   f"{row.gain_points:+.1f}"]
                  for row in rows]
    return markdown_table(headers, table_rows)


def format_exact_reference(reference: Mapping[MeasureAt, ScoreSummary]) -> str:
    """Format the class based scores of the exact search, a reference for an index.

    Recall is left out because it is 1 by definition for the exact search.
    Purity and vote accuracy are equal at ``k=1``; both columns are kept so
    the table has the same shape at every ``k``.

    Parameters
    ----------
    reference : Mapping[MeasureAt, ScoreSummary]
        The ``exact_reference`` of a checkpoint report.

    Returns
    -------
    str
        Markdown table with one row for the overall score and one per class
        group, and one column per class based measure and ``k``, ordered by
        measure and then by ``k``. Each group shows how many queries it has
        in parentheses. Empty when the data has no labels.
    """
    order = list(Measure)
    keys = sorted((key for key in reference
                   if key.measure is not Measure.RECALL),
                  key=lambda key: (order.index(key.measure), key.k))
    if not keys:
        return ""
    headers = ["exact search", *[key.label for key in keys]]
    rows = [["overall", *[f"{reference[key].overall:.3f}" for key in keys]]]
    rows.extend([group.value,
                 *[_group_cell(reference[key], group) for key in keys]]
                for group in ClassGroup
                if any(group in reference[key].by_group for key in keys))
    return markdown_table(headers, rows)


def format_build_costs(results: Sequence[AlgorithmResult]) -> str:
    """Format the cost of building each index.

    Parameters
    ----------
    results : Sequence[AlgorithmResult]
        Results to compare. The first one is the reference of the
        percentage column.

    Returns
    -------
    str
        Markdown table with distance computations, the difference in distance
        computations relative to the first result (``n/a`` when the first one
        spent none) and seconds. Without results, only the header is shown.
    """
    headers = ["algorithm", "build distances", "vs first", "build seconds"]
    reference = results[0].build_stats.distance_computations if results else 0
    rows = [[result.name,
             str(result.build_stats.distance_computations),
             _relative_change(
                 result.build_stats.distance_computations, reference),
             f"{result.build_seconds:.2f}"]
            for result in results]
    return markdown_table(headers, rows)


def _relative_change(value: int, reference: int) -> str:
    if reference == 0:
        return "n/a"
    return f"{100.0 * (value / reference - 1.0):+.1f}%"


def _selection_label(selection: Selection) -> str:
    return "overall" if selection is None else selection.value


def _group_cell(summary: ScoreSummary, group: ClassGroup) -> str:
    group_score = summary.by_group.get(group)
    if group_score is None:
        return "-"
    return f"{group_score.score:.3f} (n={group_score.queries})"


def markdown_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join("---" for _ in headers) + "|"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)
