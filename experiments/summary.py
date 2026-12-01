"""Markdown report of one experiment variant, pooled over seeds."""

from collections.abc import Sequence

from src.core.types import ClassGroup
from src.evaluation.comparison import (
    Selection,
    compare_at_equal_cost,
    cost_overhead_at_recall,
    shared_costs,
)
from src.evaluation.report import format_build_costs, format_curve, format_equal_cost

from experiments.aggregate import pool_records, seed_gains
from experiments.stats import mean_std, wilcoxon_p
from experiments.storage import RunRecord

SELECTIONS: tuple[Selection, ...] = (None, ClassGroup.FEW, ClassGroup.MEDIUM, ClassGroup.MANY)
TARGET_RECALLS = (0.9, 0.95)


def summarize(title: str, records: Sequence[RunRecord]) -> str:
    """Build the full report of the runs of one ratio.

    Parameters
    ----------
    title : str
        Heading of the report.
    records : Sequence[RunRecord]
        One record per seed, with the baseline first in each.

    Returns
    -------
    str
        Markdown with the pooled curves, build cost, comparison at equal
        cost, the gain of each seed and the extra cost to reach a recall.
    """
    baseline, challenger = pool_records(records)
    rows = compare_at_equal_cost(baseline, challenger,
                                 shared_costs(baseline, challenger), SELECTIONS)
    seeds = ", ".join(str(record.seed) for record in records)
    parts = [
        f"# {title}",
        f"Seeds: {seeds}. Base: {records[0].base_size} vectors. "
        f"Queries per seed: {records[0].query_count}.",
        "## Curves (pooled over seeds)",
        format_curve(baseline), format_curve(challenger),
        "## Build cost (mean over seeds)",
        format_build_costs([baseline, challenger]),
        "## Recall at equal cost (pooled over seeds)",
        format_equal_cost(rows, baseline.name, challenger.name),
        "## Gain per seed",
        "Mean recall difference over the shared cost range, in percentage points.",
        _gain_lines(records),
        "## Extra distances to reach a recall",
        _overhead_lines(records),
    ]
    return "\n\n".join(parts) + "\n"


def _label(selection: Selection) -> str:
    return "overall" if selection is None else selection.value


def _gain_lines(records: Sequence[RunRecord]) -> str:
    lines: list[str] = []
    for selection in SELECTIONS:
        gains = seed_gains(records, selection)
        if not gains:
            lines.append(f"- {_label(selection)}: no data")
            continue
        mean, deviation = mean_std(gains)
        p_value = wilcoxon_p(gains)
        shown = "n/a" if p_value is None else f"{p_value:.4f}"
        positive = sum(1 for gain in gains if gain > 0)
        lines.append(f"- {_label(selection)}: mean {mean:+.2f} pp, std {deviation:.2f}, "
                     f"positive in {positive}/{len(gains)} seeds, Wilcoxon p={shown}")
    return "\n".join(lines)


def _overhead_lines(records: Sequence[RunRecord]) -> str:
    baseline, challenger = pool_records(records)
    lines: list[str] = []
    for selection in SELECTIONS:
        for target in TARGET_RECALLS:
            overhead = cost_overhead_at_recall(baseline, challenger, target, selection)
            shown = "n/a" if overhead is None else f"{100 * overhead:+.1f}%"
            lines.append(f"- recall {target} ({_label(selection)}): {shown}")
    return "\n".join(lines)
