"""Markdown tables of the benchmark results."""

from collections.abc import Sequence

from src.core.types import ClassGroup
from src.evaluation.benchmark import AlgorithmResult, CurvePoint
from src.evaluation.comparison import EqualCostRow, Selection


def format_curve(result: AlgorithmResult) -> str:
    """Format the recall against cost points of one algorithm.

    Parameters
    ----------
    result : AlgorithmResult
        Measurements of one algorithm.

    Returns
    -------
    str
        Markdown table with one row per candidate list size. Each class group
        shows its recall and, in parentheses, how many queries it has.
    """
    headers = ["candidates", "distances/query", "nodes visited", "hops",
               "overall", *[group.value for group in ClassGroup]]
    rows = [[str(point.candidates),
             f"{point.mean_distance_computations:.1f}",
             f"{point.mean_nodes_visited:.1f}",
             f"{point.mean_hops:.1f}",
             f"{point.recall.overall:.3f}",
             *[_group_cell(point, group) for group in ClassGroup]]
            for point in result.curve]
    return f"**{result.name}**\n\n{_markdown_table(headers, rows)}"


def format_equal_cost(rows: Sequence[EqualCostRow], baseline_name: str, challenger_name: str) -> str:
    """Format the recall of two algorithms compared at the same costs.

    Parameters
    ----------
    rows : Sequence[EqualCostRow]
        Output of ``compare_at_equal_cost``.
    baseline_name : str
        Name shown for the reference algorithm.
    challenger_name : str
        Name shown for the algorithm being evaluated.

    Returns
    -------
    str
        Markdown table. The last column is the gain in percentage points,
        with an explicit sign.
    """
    headers = ["recall of", "distances/query", baseline_name,
               challenger_name, "gain (pp)"]
    table_rows = [[_selection_label(row.selection),
                   f"{row.cost:.1f}",
                   f"{row.baseline_recall:.3f}",
                   f"{row.challenger_recall:.3f}",
                   f"{row.gain_points:+.1f}"]
                  for row in rows]
    return _markdown_table(headers, table_rows)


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
    return _markdown_table(headers, rows)


def _relative_change(value: int, reference: int) -> str:
    if reference == 0:
        return "n/a"
    return f"{100.0 * (value / reference - 1.0):+.1f}%"


def _selection_label(selection: Selection) -> str:
    return "overall" if selection is None else selection.value


def _group_cell(point: CurvePoint, group: ClassGroup) -> str:
    recall = point.recall.by_group.get(group)
    if recall is None:
        return "-"
    return f"{recall.recall:.3f} (n={recall.queries})"


def _markdown_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join("---" for _ in headers) + "|"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)
