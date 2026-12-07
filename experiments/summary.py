"""Markdown reports: one per condition, and one overview per study.

A condition report shows everything about one point of an experiment, seeds
pooled. A study report puts the points of one study side by side, which is what
answers the question of the study. Nothing here knows a dataset or a study by
name, so any dataset gets the same reports.

Reading the gains: a report holds many comparisons (points, measures, values
of ``k`` and class groups), so some will look significant by chance. Read the
size of the gain and in how many seeds the challenger was ahead before the
p-value.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from src.evaluation.benchmark import AlgorithmResult
from src.evaluation.comparison import (Selection, compare_at_equal_cost,
                                       shared_costs)
from src.evaluation.report import (format_build_costs, format_curve,
                                   format_equal_cost, format_exact_reference,
                                   markdown_table)
from src.evaluation.scores import ClassGroup, Measure, MeasureAt, ScoreSummary

from experiments.aggregate import (GainSummary, PooledCheckpoint, pool_records,
                                   seed_gains)
from experiments.spec import Axis, Condition, Study
from experiments.storage import RunRecord

RECALL_TARGETS = (0.9, 0.95)
_SELECTIONS: tuple[Selection, ...] = (None, *ClassGroup)
_NO_OVERLAP = ("no cost overlap: one algorithm always spends more than the "
               "other, so there is nothing to compare at equal cost.")


@dataclass(frozen=True, eq=False)
class ConditionView:
    """The runs of one condition and their pooled form, built once.

    Attributes
    ----------
    condition : Condition
        The condition.
    records : tuple[RunRecord, ...]
        One run per seed, ordered by seed.
    pooled : tuple[PooledCheckpoint, ...]
        The seeds pooled, one entry per fraction of the base.
    """

    condition: Condition
    records: tuple[RunRecord, ...]
    pooled: tuple[PooledCheckpoint, ...]


def build_view(condition: Condition, records: Sequence[RunRecord]) -> ConditionView:
    """Pool the runs of a condition so reports can share the work."""
    ordered = tuple(sorted(records, key=lambda record: record.seed))
    return ConditionView(condition, ordered, pool_records(ordered))


def condition_report(view: ConditionView) -> str:
    """Write the report of one condition, with every measure and checkpoint.

    Curves are shown for the largest ``k`` only, to keep the report readable.
    The equal-cost comparison covers every measure and ``k``, and the CSV
    tables have all the rest.

    Parameters
    ----------
    view : ConditionView
        The condition with its runs.

    Returns
    -------
    str
        Markdown document.
    """
    records = view.records
    final = view.pooled[-1]
    lines = [f"# {view.condition.key}", "",
             f"- dataset: {records[0].dataset}",
             f"- seeds: {', '.join(str(r.seed) for r in records)}",
             f"- classes in the base: {_number(final.classes, '.0f')}",
             f"- vectors in the base (complete): {final.base_size:.0f} on average",
             f"- queries (complete base): "
             f"{final.query_count / final.seeds:.0f} per seed on average",
             f"- imbalance (largest / smallest class): "
             f"{_number(final.imbalance, '.1f')}",
             f"- mean class size: {_number(final.mean_class_size, '.1f')}",
             f"- mean seconds per run: "
             f"{sum(r.elapsed_seconds for r in records) / len(records):.0f}",
             ""]
    for position, pooled in enumerate(view.pooled):
        lines += _checkpoint_section(view, position, pooled)
    return "\n".join(lines).rstrip() + "\n"


def study_report(study: Study, views: Mapping[str, ConditionView]) -> str:
    """Write the overview of a study, comparing its points with each other.

    Parameters
    ----------
    study : Study
        The study, which gives the question and the order of the conditions.
    views : Mapping[str, ConditionView]
        View of every condition of the study, by condition key.

    Returns
    -------
    str
        Markdown document. Every point is a condition with its complete base,
        except in a base size study, where every fraction of the base is a
        point.
    """
    points = _study_points(study, views)
    seeds = sorted({len(view.records) for _, view, _ in points})
    lines = [f"# Study: {study.name}", "", study.question, "",
             f"- varies: {study.axis.value}",
             f"- seeds per point: {', '.join(map(str, seeds))}",
             "- gains are the challenger minus the baseline, in percentage "
             "points, averaged over the costs both curves cover; each cell is "
             "mean ± standard deviation over seeds, with the seeds where the "
             "challenger was ahead.",
             "- many comparisons are made here: read the size of the gain and "
             "the number of wins before any p-value (see the condition "
             "reports).",
             ""]
    lines += _reference_section(points)
    for key in _keys(points[0][1].pooled[0].results[0]):
        lines += [f"## Gain in {key.label}", "", _gain_table(points, key), ""]
    lines += ["## Cost of building the index", "", _build_table(points), ""]
    return "\n".join(lines).rstrip() + "\n"


def _study_points(study: Study, views: Mapping[str, ConditionView]) -> list[tuple[str, ConditionView, int]]:
    """List the (label, view, checkpoint position) that belong to a study.

    A condition shared with a base size study also has partial checkpoints,
    which would mix two effects in the other studies.
    """
    points: list[tuple[str, ConditionView, int]] = []
    for condition in study.conditions:
        view = views[condition.key]
        last = len(view.pooled) - 1
        first = 0 if study.axis is Axis.BASE_SIZE else last
        points += [(_point_label(view, position), view, position)
                   for position in range(first, last + 1)]
    return points


def _checkpoint_section(view: ConditionView, position: int, pooled: PooledCheckpoint) -> list[str]:
    results = pooled.results
    baseline, challenger = results[0], results[1]
    keys = _keys(baseline)
    max_k = max(key.k for key in keys)
    title = _point_label(view, position)
    lines = [f"## {title}", "",
             f"{pooled.seeds} seeds, {pooled.query_count} queries in total, "
             f"base of {pooled.base_size:.0f} vectors on average.", ""]

    reference = format_exact_reference(pooled.exact_reference)
    if reference:
        lines += ["### Exact search (reference)", "", reference, ""]

    lines += ["### Build", "", format_build_costs(results), "",
              _layer_table(results), ""]

    lines += [f"### Curves at k={max_k}", ""]
    for result in results:
        for measure in Measure:
            key = MeasureAt(measure, max_k)
            if key in keys:
                lines += [format_curve(result, key), ""]

    lines += ["### At equal cost", ""]
    costs = shared_costs(baseline, challenger)
    for key in keys:
        lines += [f"**{key.label}**", ""]
        if not costs:
            lines += [_NO_OVERLAP, ""]
            continue
        rows = compare_at_equal_cost(baseline, challenger, key, costs,
                                     _selections_of(pooled.exact_reference.get(key)))
        lines += [format_equal_cost(rows, key, baseline.name, challenger.name), "",
                  _seed_table(view, position, key), ""]
    return lines


def _seed_table(view: ConditionView, position: int, key: MeasureAt) -> str:
    headers = ["gain of", "mean ± std (pp)", "ahead in", "no overlap",
               "no data", "p (Wilcoxon)"]
    rows: list[list[str]] = []
    for selection in _selections_of(view.pooled[position].exact_reference.get(key)):
        gain = seed_gains(view.records, position, key, selection)
        rows.append([_selection_label(selection),
                     "-" if gain.mean is None else f"{gain.mean:+.2f} ± {gain.std:.2f}",
                     f"{gain.wins}/{len(gain.gains)}", str(gain.no_overlap),
                     str(gain.no_data),
                     "-" if gain.p_value is None else f"{gain.p_value:.3f}"])
    return markdown_table(headers, rows)


def _layer_table(results: Sequence[AlgorithmResult]) -> str:
    layers = max(len(result.layer_sizes) for result in results)
    last = results[0].curve[-1].candidates
    headers = ["layer", *[f"{r.name} nodes" for r in results],
               *[f"{r.name} build hops" for r in results],
               *[f"{r.name} query hops (ef={last})" for r in results]]
    rows = [[str(layer),
             *[str(r.layer_sizes[layer]) if layer < len(r.layer_sizes) else "-"
               for r in results],
             *[str(r.build_stats.hops_per_layer.get(layer, 0))
               for r in results],
             *[f"{r.curve[-1].mean_hops_per_layer[layer]:.1f}"
               if layer < len(r.curve[-1].mean_hops_per_layer) else "-"
               for r in results]]
            for layer in range(layers)]
    return markdown_table(headers, rows)


def _reference_section(points: Sequence[tuple[str, ConditionView, int]]) -> list[str]:
    keys = [key for key in _keys(points[0][1].pooled[0].results[0])
            if key.measure is not Measure.RECALL]
    if not keys:
        return []
    headers = ["point", "queries", *[key.label for key in keys]]
    rows = [[label, str(view.pooled[position].query_count),
             *[f"{view.pooled[position].exact_reference[key].overall:.3f}"
               for key in keys]]
            for label, view, position in points]
    return ["## Reference: exact search", "",
            "What exact search gets from these vectors. A score below 1 here "
            "comes from the embeddings, not from the index. It is a reference "
            "and not a bound: an approximate search can score above it.", "",
            markdown_table(headers, rows), ""]


def _gain_table(points: Sequence[tuple[str, ConditionView, int]], key: MeasureAt) -> str:
    headers = ["point", *[_selection_label(s) for s in _SELECTIONS]]
    rows = [[label, *[_gain_cell(seed_gains(view.records, position, key, selection))
                      for selection in _SELECTIONS]]
            for label, view, position in points]
    return markdown_table(headers, rows)


def _gain_cell(gain: GainSummary) -> str:
    if gain.mean is None:
        return "no overlap" if gain.no_overlap else "-"
    text = f"{gain.mean:+.2f} ± {gain.std:.2f} ({gain.wins}/{len(gain.gains)})"
    return text + (f", {gain.no_overlap} no overlap" if gain.no_overlap else "")


def _build_table(points: Sequence[tuple[str, ConditionView, int]]) -> str:
    names = [result.name for result in points[0][1].pooled[0].results[:2]]
    headers = ["point", *[f"{name} distances" for name in names],
               "distances ratio", *[f"{name} seconds" for name in names]]
    rows: list[list[str]] = []
    for label, view, position in points:
        first, second = view.pooled[position].results[:2]
        a, b = first.build_stats.distance_computations, second.build_stats.distance_computations
        rows.append([label, str(a), str(b), f"{b / a:.2f}" if a else "n/a",
                     f"{first.build_seconds:.1f}", f"{second.build_seconds:.1f}"])
    return markdown_table(headers, rows)


def _keys(result: AlgorithmResult) -> list[MeasureAt]:
    order = list(Measure)
    return sorted(result.curve[0].quality,
                  key=lambda key: (order.index(key.measure), key.k))


def _selections_of(summary: ScoreSummary | None) -> list[Selection]:
    if summary is None:
        return [None]
    return [None, *[group for group in ClassGroup if group in summary.by_group]]


def _selection_label(selection: Selection) -> str:
    return "overall" if selection is None else selection.value


def _point_label(view: ConditionView, position: int) -> str:
    condition = view.condition
    pooled = view.pooled[position]
    parts = ["all classes" if condition.classes is None
             else f"{condition.classes} classes"]
    if condition.tail_ratio is not None:
        parts.append(f"tail {condition.tail_ratio:g}")
    if len(view.pooled) > 1 or pooled.base_fraction != 1.0:
        parts.append(f"{pooled.base_fraction:.0%} of the base")
    return f"{', '.join(parts)} (n≈{pooled.base_size:.0f})"


def _number(value: float | None, spec: str) -> str:
    return "-" if value is None else format(value, spec)
