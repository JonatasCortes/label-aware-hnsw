"""Figures of paired effects: where the gain is, who pays, across conditions, and what it costs.

Every effect is α = 1 (or another α) against HNSW (α = 0) on the same
replicate, read at equal search cost unless the figure says otherwise, with
the mean and 95% interval over replicates. The two rounds of iNaturalist
builds (replicates 0-9 and 10-19) measure the same thing and are pooled here;
only the confirmatory tests keep them apart.
"""

# Matplotlib's annotations leave parts of the ``Axes`` methods unknown; that
# rule alone is relaxed in the figure modules, the only boundary with it.
# pyright: reportUnknownMemberType=false

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from numpy import float64
from numpy.typing import NDArray

from src.analysis.aggregation import ALL, MACRO, MICRO, TAIL
from src.analysis.analyses import Context, register
from src.analysis.contrasts import at_target, difference, matched_cost
from src.analysis.figures._plot import (ALL_QUERIES, DIVERGING, RARE, REFERENCE, TEXT, TEXT_SECONDARY, alpha_color,
                                        alpha_label, errorbar, legend_outside, mean_interval, panels, populated,
                                        range_positions, save, short_label)
from src.analysis.load import RunRecord, pairs
from src.analysis.reports import FRESH, PLACES
from src.analysis.statistics import paired
from src.protocol.constants import (BETAS, CONFIRMATORY_EF, CONFIRMATORY_K, COST_MARGIN, RECALL_MARGIN,
                                    REFERENCE_EF, ROUND_2_EF, ROUND_2_K, TARGET_RECALLS)

MAIN = "main_inaturalist"
IMBALANCE = "imbalance_cifar100"
SEPARATION = "separation_synthetic"
CLASSES = "classes_inaturalist"
BASE_SIZE = "base_size_inaturalist"
ORDER = "order_index"
SENSITIVITY = "sensitivity_m"
_POINTS = 100.0
_COLOUR_LIMIT = 15.0

Pairs = list[tuple[RunRecord, RunRecord]]
# The two quantities every effect figure reads: the low-budget one of round 2 and the one of round 1.
QUANTITIES = ((f"recall@{ROUND_2_K}, budget: HNSW at ef = {ROUND_2_EF}", ROUND_2_K, ROUND_2_EF),
              (f"recall@{CONFIRMATORY_K}, budget: HNSW at ef = {CONFIRMATORY_EF}", CONFIRMATORY_K, CONFIRMATORY_EF))
GROUPS = (("rare classes, every class counts once", TAIL, MACRO, RARE),
          ("all queries, every vector counts once", ALL, MICRO, ALL_QUERIES))


def _extreme_pairs(runs: tuple[RunRecord, ...]) -> Pairs:
    return pairs(run for run in runs if run.alpha in (0.0, 1.0))


def _by_condition(context: Context, experiment: str) -> list[tuple[str, Pairs]]:
    grouped: dict[str, Pairs] = {}
    for pair in _extreme_pairs(context.runs(experiment)):
        grouped.setdefault(pair[0].label, []).append(pair)
    return [(short_label(chosen[0][0].declared), chosen) for _, chosen in sorted(grouped.items())]


def _inaturalist(context: Context) -> Pairs:
    """α = 1 against α = 0 pairs of every iNaturalist build of the full base in random order, both rounds."""
    runs = context.runs(MAIN) + (context.runs(FRESH) if context.complete(FRESH) else ())
    return _extreme_pairs(runs)


def _datasets(context: Context) -> list[tuple[str, Pairs]]:
    """α = 1 against α = 0 pairs of the realistic datasets: iNaturalist (both rounds), Places-LT."""
    found: list[tuple[str, Pairs]] = [("iNaturalist", _inaturalist(context))]
    if context.complete(PLACES):
        found.append(("Places-LT", _extreme_pairs(context.runs(PLACES))))
    return found


@register("regimes", "Matched-cost change in recall by search budget and class size, per dataset",
          ("E1", "E2"), (MAIN,), (FRESH, PLACES, IMBALANCE, SEPARATION))
def regimes_figure(context: Context) -> list[Path]:
    """Heat maps of the matched-cost change in recall (α = 1 vs 0), marked where the interval excludes 0."""
    shown = _datasets(context)
    for experiment in (IMBALANCE, SEPARATION):
        if context.complete(experiment):
            shown += _by_condition(context, experiment)
    quality = context.table("quality")
    columns = [(k, ef) for k in sorted(REFERENCE_EF) for ef in REFERENCE_EF[k]]
    count = len(shown)
    per_row = min(4, count)
    rows = math.ceil(count / per_row)
    figure, axes = panels(rows, per_row, width=2.5, height=2.9)
    image = None
    for index, (title, chosen) in enumerate(shown):
        ax = axes[index // per_row][index % per_row]
        ranges, _ = range_positions(populated(quality.where(run=[pair[0].identity for pair in chosen]))["group"])
        values = np.full((len(ranges), len(columns)), np.nan)
        for row, group in enumerate(ranges):
            for column, (k, ef) in enumerate(columns):
                summary = paired(matched_cost(quality, chosen, fraction=1.0, k=k, ef_ref=ef, group=group,
                                              beta=MACRO)["difference"])
                values[row, column] = summary.mean * _POINTS
                if summary.count >= 2 and (summary.low > 0 or summary.high < 0):
                    beyond = summary.low > RECALL_MARGIN or summary.high < -RECALL_MARGIN
                    ax.text(column, row, "◆" if beyond else "•", ha="center", va="center", color=TEXT)
        image = ax.imshow(values, cmap=DIVERGING, vmin=-_COLOUR_LIMIT, vmax=_COLOUR_LIMIT, aspect="auto",
                          origin="lower")
        ax.set_xticks(range(len(columns)), [str(ef) for _, ef in columns])
        splits: list[float] = [float(boundary) + 0.5
                               for boundary in np.flatnonzero(np.diff([k for k, _ in columns])).tolist()]
        for split in splits:
            ax.axvline(split, color=TEXT, linewidth=0.8)
        ax.set_yticks(range(len(ranges)), ranges)
        ax.set_xlabel("ef of HNSW")
        boundaries = [-0.5, *splits, len(columns) - 0.5]
        top = ax.secondary_xaxis("top")
        top.set_xticks([(boundaries[i] + boundaries[i + 1]) / 2 for i in range(len(boundaries) - 1)],
                       [f"recall@{k}" for k in sorted(REFERENCE_EF)])
        top.tick_params(length=0, pad=1)
        if index % per_row == 0:
            ax.set_ylabel("class size (vectors)")
        ax.set_title(title)
        ax.grid(False)
    for index in range(count, rows * per_row):
        axes[index // per_row][index % per_row].set_visible(False)
    if image is not None:
        figure.colorbar(image, ax=[ax for row in axes for ax in row if ax.get_visible()], shrink=0.7,
                        label=f"change in recall (points; colours stop at ±{_COLOUR_LIMIT:g})")
    return save(figure, context, "regimes")


@register("query_mix", "Net matched-cost change as the query mix moves from rare to common classes",
          ("E2",), (MAIN,), (PLACES,))
def query_distribution_figure(context: Context) -> list[Path]:
    """Matched-cost change for every query weighting β and α, at the two budgets, per dataset."""
    quality = context.table("quality")
    datasets = [(MAIN, "iNaturalist")] + ([(PLACES, "Places-LT")] if context.complete(PLACES) else [])
    figure, axes = panels(len(datasets), len(QUANTITIES), width=3.5, height=2.7)
    for row, (experiment, name) in enumerate(datasets):
        runs = context.runs(experiment)
        for column, (quantity, k, ef) in enumerate(QUANTITIES):
            ax = axes[row][column]
            for alpha in sorted({run.alpha for run in runs} - {0.0}):
                chosen = pairs(run for run in runs if run.alpha in (0.0, alpha))
                points = [(*mean_interval(matched_cost(quality, chosen, fraction=1.0, k=k, ef_ref=ef, group=ALL,
                                                       beta=beta)["difference"] * _POINTS), math.inf)
                          for beta in BETAS]
                errorbar(ax, list(BETAS), points, alpha_color(alpha), alpha_label(alpha))
            ax.axhline(0.0, color=TEXT_SECONDARY, linewidth=0.8)
            ax.set_xticks(list(BETAS), [f"{beta:g}" + ("\nclasses\nequal" if beta == MACRO else
                                                       "\nvectors\nequal" if beta == MICRO else "")
                                        for beta in BETAS])
            ax.set_xlabel("weight of a class ∝ (class size)^β")
            ax.set_ylabel("change in recall (points)")
            ax.set_title(f"{name}\n{quantity}")
        legend_outside(axes[row][-1])
    return save(figure, context, "query_mix")


@dataclass(frozen=True)
class _Level:
    """One level of a factor: its name, the pairs that measure it, and the measurement point."""

    name: str
    chosen: Pairs
    fraction: float = 1.0


def _factors(context: Context) -> list[tuple[str, list[_Level]]]:
    """For each factor: its levels, the α = 1 vs 0 pairs of each, and the measurement fraction."""
    main = _extreme_pairs(context.runs(MAIN))
    pooled = _inaturalist(context)
    factors: list[tuple[str, list[_Level]]] = [
        ("Dataset", [_Level(name, chosen) for name, chosen in _datasets(context)])]

    def levels(experiment: str, describe: Callable[[RunRecord], float]) -> list[_Level]:
        grouped: dict[float, Pairs] = {}
        for pair in _extreme_pairs(context.runs(experiment)):
            grouped.setdefault(describe(pair[0]), []).append(pair)
        return [_Level(f"{value:g}", grouped[value]) for value in sorted(grouped)]

    if context.complete(IMBALANCE):
        factors.append(("Imbalance (largest / smallest class)",
                        levels(IMBALANCE, lambda run: float(run.declared.transform_params["ratio"]))))
    if context.complete(SEPARATION):
        found = levels(SEPARATION, lambda run: float(run.declared.dataset_params["spread"]))
        names = {"0.688": "mixed", "1.24": "separated"}
        factors.append(("Class separation (synthetic)", [_Level(names.get(level.name, level.name), level.chosen)
                                                         for level in found]))
    if context.complete(CLASSES):
        found = levels(CLASSES, lambda run: float(run.declared.transform_params["count"]))
        factors.append(("Number of classes (iNaturalist)", [*found, _Level("all", pooled)]))
    if context.complete(BASE_SIZE):
        replicates = {run.replicate for run in context.runs(BASE_SIZE)}
        prefix = [pair for pair in main if pair[0].replicate in replicates]
        fractions = context.catalogue.experiments[BASE_SIZE].fractions
        factors.append(("Share of the base inserted (iNaturalist)", [*(_Level(f"{fraction:.0%}", prefix, fraction)
                                                         for fraction in fractions), _Level("100%", prefix)]))
    if context.complete(SENSITIVITY):
        found = levels(SENSITIVITY, lambda run: float(run.max_neighbors))
        factors.append(("Links per node M (iNaturalist)",
                        sorted([*found, _Level("16", pooled)], key=lambda level: float(level.name))))
    return factors


@register("conditions", "Matched-cost change for rare classes and all queries across conditions",
          ("E3", "E4"), (MAIN,), (FRESH, PLACES, IMBALANCE, SEPARATION, CLASSES, BASE_SIZE, SENSITIVITY))
def conditions_figure(context: Context) -> list[Path]:
    """Forest plot of the effect of α = 1 vs 0 at the two budgets, one row per level of each factor.

    Rows are grouped by factor under a bold heading; each row has one mark
    per group of queries. Both columns share one axis across rows, so
    conditions compare directly; an interval that runs past the axis is cut
    at its edge and marked with an arrow.
    """
    quality = context.table("quality")
    rows: list[tuple[str, _Level | None]] = []
    for factor, levels in _factors(context):
        rows.append((factor, None))
        rows.extend((level.name, level) for level in levels)
    figure, axes = panels(1, len(QUANTITIES), width=3.9, height=0.22 * len(rows) + 0.9)
    for column, (ax, (quantity, k, ef)) in enumerate(zip(axes[0], QUANTITIES, strict=True)):
        estimates: dict[tuple[int, int], tuple[float, float, float]] = {}
        for position, (_, level) in enumerate(rows):
            if level is None:
                continue
            for index, (_, group, beta, _) in enumerate(GROUPS):
                values = matched_cost(quality, level.chosen, fraction=level.fraction, k=k, ef_ref=ef, group=group,
                                      beta=beta)["difference"] * _POINTS
                estimates[(position, index)] = mean_interval(values)
        _forest(ax, estimates, RECALL_MARGIN * _POINTS)
        ax.set_yticks(range(len(rows)), [name if level is None else f"  {name}" for name, level in rows]
                      if column == 0 else [""] * len(rows))
        for tick, (_, level) in zip(ax.get_yticklabels(), rows, strict=True):
            if level is None:
                tick.set_fontweight("bold")
                tick.set_color(TEXT)
        for position, (_, level) in enumerate(rows):
            if level is None and position > 0:
                ax.axhline(position - 0.5, color=REFERENCE, linewidth=0.5)
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_title(quantity.replace(", budget: ", "\nbudget: "))
        ax.set_xlabel("change in recall (points)")
    figure.legend(handles=[Line2D([], [], color=colour, marker="o", label=label) for label, _, _, colour in GROUPS],
                  loc="outside upper center", ncols=len(GROUPS))
    return save(figure, context, "conditions")


def _forest(ax: Axes, estimates: dict[tuple[int, int], tuple[float, float, float]], margin: float) -> None:
    """Draw one forest-plot panel: per row, a mark and interval per group, the margin band and zero."""
    means = [mean for mean, _, _ in estimates.values() if math.isfinite(mean)]
    lows = [low for _, low, _ in estimates.values() if math.isfinite(low)]
    highs = [high for _, _, high in estimates.values() if math.isfinite(high)]
    pad = 0.2 * (max(means) - min(means))
    left = min(-margin, max(min(lows), min(means) - pad))
    right = max(margin, min(max(highs), max(means) + pad))
    for (position, index), (mean, low, high) in estimates.items():
        if not math.isfinite(mean):
            continue
        y = position + (index - (len(GROUPS) - 1) / 2) * 0.32
        colour = GROUPS[index][3]
        ax.plot([max(low, left), min(high, right)], [y, y], color=colour, linewidth=1.4, solid_capstyle="butt")
        ax.plot(mean, y, marker="o", color=colour, markersize=4.5, markeredgecolor="white", markeredgewidth=0.6)
        for beyond, edge, arrow in ((low < left, left, "<"), (high > right, right, ">")):
            if beyond:
                ax.plot(edge, y, marker=arrow, color=colour, markersize=4)
    ax.axvspan(-margin, margin, color=REFERENCE, alpha=0.15, linewidth=0)
    ax.axvline(0.0, color=TEXT_SECONDARY, linewidth=0.8)
    span = right - left
    ax.set_xlim(left - 0.03 * span, right + 0.03 * span)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)


_COST_ROWS = (("iNaturalist", None, "random", 16), ("Places-LT", PLACES, "random", 16),
              ("iNaturalist, M = 8", SENSITIVITY, "random", 8), ("iNaturalist, M = 32", SENSITIVITY, "random", 32),
              ("iNaturalist, rare classes last", ORDER, "rare_last", 16),
              ("iNaturalist, one class at a time", ORDER, "class_blocks", 16))


@register("costs", "Build cost, upper-layer memory and search cost of α = 1 relative to α = 0",
          ("E5", "M4"), (MAIN,), (FRESH, PLACES, ORDER, SENSITIVITY))
def costs_figure(context: Context) -> list[Path]:
    """Percent change of build distances, upper-layer memory and search cost at a recall target, per condition.

    Only the conditions that differ are drawn: iNaturalist and Places-LT in
    random order, iNaturalist with M = 8 and 32, and the two skewed orders.
    The other experiments are within ±0.13% of HNSW in build cost and within
    −3.8% to +0.6% in memory; the number of layers never changes measurably.
    """
    builds, quality = context.table("builds"), context.table("quality")
    target = TARGET_RECALLS[1]
    rows: list[tuple[str, Pairs]] = []
    for name, experiment, order, m in _COST_ROWS:
        if experiment is None:
            rows.append((name, _inaturalist(context)))
        elif context.complete(experiment):
            rows.append((name, [pair for pair in _extreme_pairs(context.runs(experiment))
                                if pair[0].order == order and pair[0].max_neighbors == m]))
    measures: list[tuple[str, Callable[[Pairs], NDArray[float64]]]] = [
        ("distance computations\nto build",
         lambda chosen: difference(builds, chosen, "distance_computations", log_ratio=True)["difference"]),
        ("memory of the\nupper layers",
         lambda chosen: difference(builds, chosen, "upper_memory", log_ratio=True)["difference"]),
        (f"search cost to reach\nrecall@10 = {target:g}",
         lambda chosen: at_target(quality, chosen, fraction=1.0, k=CONFIRMATORY_K, group=ALL, beta=MICRO,
                                  target=target)["difference"]),
    ]
    figure, axes = panels(1, len(measures), width=2.3, height=0.34 * len(rows) + 1.1)
    colour = alpha_color(1.0)
    for ax, (title, measure) in zip(axes[0], measures, strict=True):
        for position, (_, chosen) in enumerate(rows):
            mean, low, high = (100 * (math.exp(value) - 1) if math.isfinite(value) else math.nan
                               for value in mean_interval(measure(chosen)))
            ax.plot([low, high], [position, position], color=colour, linewidth=1.4)
            ax.plot(mean, position, marker="o", color=colour, markersize=4.5, markeredgecolor="white")
        ax.axvspan(-COST_MARGIN * 100, COST_MARGIN * 100, color=REFERENCE, alpha=0.15, linewidth=0)
        ax.axvline(0.0, color=TEXT_SECONDARY, linewidth=0.8)
        ax.set_yticks(range(len(rows)), [row[0] for row in rows] if ax is axes[0][0] else [""] * len(rows))
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        ax.set_title(title)
        ax.set_xlabel("change vs HNSW (%)")
    return save(figure, context, "costs")
