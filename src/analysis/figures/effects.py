"""Figures of paired effects: where the gain is, who pays, across conditions, costs, and the confirmatory tests.

F7, F8, F10, F11 and F12. Every effect is α = 1 (or another α) against
HNSW (α = 0) on the same replicate, read at equal search cost unless the
figure says otherwise, with the mean and 95% interval over replicates.
"""

# Matplotlib's annotations leave parts of the ``Axes`` methods unknown; that
# rule alone is relaxed in the figure modules, the only boundary with it.
# pyright: reportUnknownMemberType=false

import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy import float64
from numpy.typing import NDArray

from src.analysis.aggregation import ALL, MACRO, MICRO, TAIL
from src.analysis.analyses import Context, register
from src.analysis.contrasts import at_target, difference, matched_cost
from src.analysis.figures._plot import (CATEGORICAL, DIVERGING, REFERENCE, TEXT, TEXT_SECONDARY, alpha_color,
                                        alpha_label, categorical_axis, errorbar, legend_outside, mean_interval,
                                        panels, populated, range_positions, save, short_label)
from src.analysis.load import RunRecord, pairs
from src.analysis.reports import FRESH, PLACES, confirmatory_tests, round_2_tests
from src.analysis.statistics import holm, paired
from src.protocol.constants import (BETAS, CONFIRMATORY_EF, CONFIRMATORY_K, COST_MARGIN, FAMILY_LEVEL,
                                    RECALL_MARGIN, REFERENCE_EF, ROUND_2_EF, ROUND_2_K, ROUND_2_MARGIN,
                                    TARGET_RECALLS)

MAIN = "main_inaturalist"
IMBALANCE = "imbalance_cifar100"
SEPARATION = "separation_synthetic"
CLASSES = "classes_inaturalist"
BASE_SIZE = "base_size_inaturalist"
ORDER = "order_index"
SENSITIVITY = "sensitivity_m"
_POINTS = 100.0
_COLOUR_LIMIT = 15.0
ORDER_NAMES = {"random": "random order", "rare_last": "rare classes last", "class_blocks": "one class at a time"}

Pairs = list[tuple[RunRecord, RunRecord]]
# The two quantities every effect figure reads: the low-budget one of round 2 and the one of round 1.
QUANTITIES = ((f"recall@{ROUND_2_K}, budget: HNSW at ef = {ROUND_2_EF}", ROUND_2_K, ROUND_2_EF),
              (f"recall@{CONFIRMATORY_K}, budget: HNSW at ef = {CONFIRMATORY_EF}", CONFIRMATORY_K, CONFIRMATORY_EF))
GROUPS = (("rare classes, every class equal", TAIL, MACRO), ("all queries, every vector equal", ALL, MICRO))


def _extreme_pairs(runs: tuple[RunRecord, ...]) -> Pairs:
    return pairs(run for run in runs if run.alpha in (0.0, 1.0))


def _by_condition(context: Context, experiment: str) -> list[tuple[str, Pairs]]:
    grouped: dict[str, Pairs] = {}
    for pair in _extreme_pairs(context.runs(experiment)):
        grouped.setdefault(pair[0].label, []).append(pair)
    return [(short_label(chosen[0][0].declared), chosen) for _, chosen in sorted(grouped.items())]


def _datasets(context: Context) -> list[tuple[str, Pairs]]:
    """α = 1 against α = 0 pairs of the realistic datasets: iNaturalist, its new replicates, Places-LT."""
    found: list[tuple[str, Pairs]] = [("iNaturalist", _extreme_pairs(context.runs(MAIN)))]
    if context.complete(FRESH):
        found.append(("iNaturalist, new builds", _extreme_pairs(context.runs(FRESH))))
    if context.complete(PLACES):
        found.append(("Places-LT", _extreme_pairs(context.runs(PLACES))))
    return found


@register("F7_regimes", "Matched-cost change in recall by search budget and class size, per dataset",
          ("E1", "E2"), (MAIN,), (FRESH, PLACES, IMBALANCE, SEPARATION))
def regimes_figure(context: Context) -> list[Path]:
    """F7: heat maps of the matched-cost change in recall (α = 1 vs 0), marked where the interval excludes 0."""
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
                    ax.text(column, row, "◆" if beyond else "•", ha="center", va="center", color=TEXT, fontsize=7)
        image = ax.imshow(values, cmap=DIVERGING, vmin=-_COLOUR_LIMIT, vmax=_COLOUR_LIMIT, aspect="auto",
                          origin="lower")
        ax.set_xticks(range(len(columns)), [str(ef) for _, ef in columns])
        for boundary in np.flatnonzero(np.diff([k for k, _ in columns])):
            ax.axvline(boundary + 0.5, color=TEXT, linewidth=0.8)
        ax.set_yticks(range(len(ranges)), ranges)
        ax.set_xlabel("ef of HNSW: recall@1 | recall@10", fontsize=7)
        if index % per_row == 0:
            ax.set_ylabel("class size (vectors)")
        ax.set_title(title, fontsize=8)
        ax.grid(False)
    for index in range(count, rows * per_row):
        axes[index // per_row][index % per_row].set_visible(False)
    if image is not None:
        figure.colorbar(image, ax=[ax for row in axes for ax in row if ax.get_visible()], shrink=0.7,
                        label=f"change in recall (points; colours stop at ±{_COLOUR_LIMIT:g})")
    return save(figure, context, "F7_regimes",
                "F7. Where the policy changes recall at equal cost: rare classes gain when the budget is small",
                "Each cell: classes of one size range (rows), one budget (columns: the cost of HNSW at that ef; left of "
                "the line recall@1, right recall@10). Colour: recall of α = 1 minus HNSW, every class equal, mean over "
                "builds; blue is a gain. • the 95% interval excludes zero; ◆ it lies entirely beyond ±0.5 points.")


@register("F8_query_distribution", "Net matched-cost change as the query mix moves from rare to common classes",
          ("E2",), (MAIN,), (PLACES,))
def query_distribution_figure(context: Context) -> list[Path]:
    """F8: matched-cost change for every query weighting β and α, at the two budgets, per dataset."""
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
            ax.set_title(f"{name} · {quantity}", fontsize=8)
        legend_outside(axes[row][-1])
    return save(figure, context, "F8_query_distribution",
                "F8. Who pays: the net effect depends on how often queries come from rare classes",
                "β sets how much each class weighs: −1 favours rare classes, 0 counts every class once, 1 counts every "
                "vector once (queries follow the data). Change in recall against HNSW at equal cost, mean and 95% "
                "interval over builds.")


@dataclass(frozen=True)
class _Level:
    """One level of a factor: its name, the pairs that measure it, and the measurement point."""

    name: str
    chosen: Pairs
    fraction: float = 1.0


def _factors(context: Context) -> list[tuple[str, list[_Level]]]:
    """For each factor: its levels, the α = 1 vs 0 pairs of each, and the measurement fraction."""
    main = _extreme_pairs(context.runs(MAIN))
    factors: list[tuple[str, list[_Level]]] = [
        ("dataset", [_Level(name, chosen) for name, chosen in _datasets(context)])]

    def levels(experiment: str, describe: Callable[[RunRecord], float]) -> list[_Level]:
        grouped: dict[float, Pairs] = {}
        for pair in _extreme_pairs(context.runs(experiment)):
            grouped.setdefault(describe(pair[0]), []).append(pair)
        return [_Level(f"{value:g}", grouped[value]) for value in sorted(grouped)]

    if context.complete(IMBALANCE):
        factors.append(("imbalance (largest / smallest class)",
                        levels(IMBALANCE, lambda run: float(run.declared.transform_params["ratio"]))))
    if context.complete(SEPARATION):
        found = levels(SEPARATION, lambda run: float(run.declared.dataset_params["spread"]))
        names = {"0.688": "mixed", "1.24": "separated"}
        factors.append(("class separation (synthetic)", [_Level(names.get(level.name, level.name), level.chosen)
                                                         for level in found]))
    if context.complete(CLASSES):
        found = levels(CLASSES, lambda run: float(run.declared.transform_params["count"]))
        factors.append(("number of classes (iNaturalist)", [*found, _Level("all", main)]))
    if context.complete(BASE_SIZE):
        replicates = {run.replicate for run in context.runs(BASE_SIZE)}
        prefix = [pair for pair in main if pair[0].replicate in replicates]
        fractions = context.catalogue.experiments[BASE_SIZE].fractions
        factors.append(("share of the base inserted", [*(_Level(f"{fraction:.0%}", prefix, fraction)
                                                         for fraction in fractions), _Level("100%", prefix)]))
    if context.complete(SENSITIVITY):
        found = levels(SENSITIVITY, lambda run: float(run.max_neighbors))
        factors.append(("links per node M", sorted([*found, _Level("16", main)], key=lambda level: float(level.name))))
    return factors


@register("F10_conditions", "Matched-cost change for rare classes and all queries across conditions",
          ("E3", "E4"), (MAIN,), (FRESH, PLACES, IMBALANCE, SEPARATION, CLASSES, BASE_SIZE, SENSITIVITY))
def conditions_figure(context: Context) -> list[Path]:
    """F10: the effect of α = 1 vs 0 at the two budgets for each level of each factor."""
    quality = context.table("quality")
    factors = _factors(context)
    figure, axes = panels(len(QUANTITIES), len(factors), width=2.4, height=2.6)
    for row, (quantity, k, ef) in enumerate(QUANTITIES):
        for column, (factor, levels) in enumerate(factors):
            ax = axes[row][column]
            for index, (label, group, beta) in enumerate(GROUPS):
                points = [(*mean_interval(matched_cost(quality, level.chosen, fraction=level.fraction, k=k, ef_ref=ef,
                                                       group=group, beta=beta)["difference"] * _POINTS), math.inf)
                          for level in levels]
                errorbar(ax, list(range(len(levels))), points, CATEGORICAL[index], label,
                         offset=(index - 0.5) * 0.14, line=False)
            ax.axhspan(-RECALL_MARGIN * _POINTS, RECALL_MARGIN * _POINTS, color=REFERENCE, alpha=0.12, linewidth=0)
            ax.axhline(0.0, color=TEXT_SECONDARY, linewidth=0.8)
            categorical_axis(ax, [level.name for level in levels], factor if row == len(QUANTITIES) - 1 else "")
            ax.set_xlim(-0.5, len(levels) - 0.5)
            if column == 0:
                ax.set_ylabel(quantity.replace(", budget: ", "\nbudget: ") + "\nchange (points)", fontsize=7)
    legend_outside(axes[0][-1])
    return save(figure, context, "F10_conditions",
                "F10. The low-budget gain of rare classes holds across datasets and conditions",
                "α = 1 against HNSW at equal cost, mean and 95% interval over builds. Top: recall@1 with the budget of "
                f"HNSW at ef = {ROUND_2_EF}; bottom: recall@10 at ef = {CONFIRMATORY_EF}. Grey band: ±0.5 points, "
                "the smallest change that matters.")


@register("F11_costs", "Build and search cost of α = 1 relative to α = 0, per experiment and order",
          ("E5", "M4"), (MAIN,), (FRESH, PLACES, ORDER, SENSITIVITY, IMBALANCE, SEPARATION, CLASSES))
def costs_figure(context: Context) -> list[Path]:
    """F11: percent change of build distances, upper-layer memory, layers and search cost at a recall target."""
    builds, quality = context.table("builds"), context.table("quality")
    target = TARGET_RECALLS[1]
    rows: list[tuple[str, Pairs]] = []
    for experiment in (MAIN, FRESH, PLACES, ORDER, SENSITIVITY, IMBALANCE, SEPARATION, CLASSES):
        if experiment != MAIN and not context.complete(experiment):
            continue
        grouped: dict[tuple[str, str, int], Pairs] = {}
        for pair in _extreme_pairs(context.runs(experiment)):
            run = pair[0]
            grouped.setdefault((short_label(run.declared), run.order, run.max_neighbors), []).append(pair)
        for (label, order, m), chosen in sorted(grouped.items(), key=lambda item: _natural(item[0])):
            if experiment == FRESH:
                label += ", new builds"
            name = f"{label} · {ORDER_NAMES.get(order, order)} · M = {m}"
            if name not in {row[0] for row in rows}:
                rows.append((name, chosen))
    measures: list[tuple[str, Callable[[Pairs], NDArray[float64]]]] = [
        ("distance computations\nto build",
         lambda chosen: difference(builds, chosen, "distance_computations", log_ratio=True)["difference"]),
        ("memory of the\nupper layers",
         lambda chosen: difference(builds, chosen, "upper_memory", log_ratio=True)["difference"]),
        ("number of\nlayers", lambda chosen: difference(builds, chosen, "layers", log_ratio=True)["difference"]),
        (f"search cost to reach\nrecall@10 = {target:g}",
         lambda chosen: at_target(quality, chosen, fraction=1.0, k=CONFIRMATORY_K, group=ALL, beta=MICRO,
                                  target=target)["difference"]),
    ]
    figure, axes = panels(1, len(measures), width=2.3, height=0.28 * len(rows) + 1.4)
    for ax, (title, measure) in zip(axes[0], measures, strict=True):
        for position, (_, chosen) in enumerate(rows):
            mean, low, high = (100 * (math.exp(value) - 1) if math.isfinite(value) else math.nan
                               for value in mean_interval(measure(chosen)))
            ax.plot([low, high], [position, position], color=CATEGORICAL[0], linewidth=1.0)
            ax.plot(mean, position, marker="o", color=CATEGORICAL[0], markeredgecolor="white")
        ax.axvspan(-COST_MARGIN * 100, COST_MARGIN * 100, color=REFERENCE, alpha=0.12, linewidth=0)
        ax.axvline(0.0, color=TEXT_SECONDARY, linewidth=0.8)
        ax.set_yticks(range(len(rows)), [row[0] for row in rows] if ax is axes[0][0] else [""] * len(rows))
        ax.invert_yaxis()
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("change vs HNSW (%)")
    return save(figure, context, "F11_costs",
                "F11. What the policy costs: nothing measurable in random order; skewed insertion orders inflate the "
                "upper layers",
                "α = 1 against HNSW on the same replicate, mean and 95% interval over builds. Grey band: ±3%, the "
                "smallest change that matters. Search cost: distance computations per query to reach the recall "
                "target, every vector equal.")


def _natural(key: tuple[str, str, int]) -> tuple[str, str, int]:
    """Sort key that orders the numbers inside a label by value: 30 classes before 100."""
    label, order, m = key
    return re.sub(r"\d+", lambda number: number.group().zfill(12), label), order, m


@dataclass(frozen=True)
class _Row:
    """One confirmatory test as drawn: what it measures, its values, its margin and its decision."""

    name: str
    description: str
    values: NDArray[float64]
    unit: str
    margins: tuple[float, ...]
    decision: str


def _confirmatory_rows(context: Context) -> list[_Row]:
    """C1-C4 always; C5-C8 once both round 2 experiments are complete."""
    tests = confirmatory_tests(context)
    _, significant = holm(np.array([test.p_value for test in tests]), FAMILY_LEVEL)
    points = f"points of recall@{CONFIRMATORY_K}"
    descriptions: dict[str, tuple[str, str, float, tuple[float, ...]]] = {
        "C1": ("How close the entry node is, rare classes (median rank, log10; lower is closer)", "log10 rank", 1.0,
               (0.0,)),
        "C2": (f"Recall@{CONFIRMATORY_K} of rare classes at equal cost (ef = {CONFIRMATORY_EF})", points, _POINTS,
               (0.0,)),
        "C3": (f"Recall@{CONFIRMATORY_K} of all queries at equal cost, every vector equal: loses less than 0.5?",
               points, _POINTS, (-RECALL_MARGIN * _POINTS,)),
        "C4": ("Distance computations to build the index: within ±3%?", "% change", 100.0,
               (-COST_MARGIN * 100, COST_MARGIN * 100)),
    }
    rows: list[_Row] = []
    for test, passed in zip(tests, significant, strict=True):
        description, unit, scale, margins = descriptions[test.name]
        values = test.differences["difference"].astype(float64)
        values = (np.exp(values) - 1) * scale if test.name == "C4" else values * scale
        rows.append(_Row(test.name, description, values, unit, margins,
                         test.passed if passed else test.failed))
    if context.complete(FRESH) and context.complete(PLACES):
        second = round_2_tests(context)
        _, passed_second = holm(np.array([test.p_value for test in second]), FAMILY_LEVEL)
        for test, passed in zip(second, passed_second, strict=True):
            data = "new iNaturalist builds" if test.data == FRESH else "Places-LT"
            queries = "rare classes" if test.group == TAIL else "all classes"
            decision = ("not evaluable" if not test.evaluable else
                        "gain above 0.5 shown" if passed else "gain above 0.5 not shown")
            rows.append(_Row(test.name, f"Recall@{ROUND_2_K} of {queries}, {data}, at equal cost (ef = {ROUND_2_EF}): "
                             "gains more than 0.5?", test.differences["difference"].astype(float64) * _POINTS,
                             f"points of recall@{ROUND_2_K}", (ROUND_2_MARGIN * _POINTS,), decision))
    return rows


@register("F12_confirmatory", "Every confirmatory test: per-replicate differences, mean, interval, margin, decision",
          ("C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8"), (MAIN,), (FRESH, PLACES))
def confirmatory_figure(context: Context) -> list[Path]:
    """F12: one row per confirmatory test, with each replicate, the mean and 95% interval, the margin and the decision."""
    rows = _confirmatory_rows(context)
    figure, axes = panels(len(rows), 1, width=7.2, height=0.78)
    for ax, row in zip((line[0] for line in axes), rows, strict=True):
        finite = row.values[np.isfinite(row.values)]
        ax.plot(finite, np.zeros(len(finite)), linestyle="none", marker="o", markersize=3.5, color=CATEGORICAL[0],
                alpha=0.5, markeredgewidth=0)
        mean, low, high = mean_interval(finite)
        ax.plot([low, high], [-0.45, -0.45], color=TEXT, linewidth=1.4)
        ax.plot(mean, -0.45, marker="D", color=TEXT, markersize=4.5)
        ax.axvline(0.0, color=TEXT_SECONDARY, linewidth=0.8)
        for margin in row.margins:
            if margin != 0.0:
                ax.axvline(margin, color=TEXT, linestyle="--", linewidth=0.9)
        ax.set_ylim(-0.9, 0.5)
        ax.set_yticks([])
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)
        ax.set_title(f"{row.name}. {row.description}", fontsize=7.5, loc="left", pad=2)
        ax.set_xlabel(row.unit, fontsize=6.5, labelpad=1)
        ax.tick_params(axis="x", labelsize=6.5)
        ax.text(1.01, 0.5, row.decision, transform=ax.transAxes, va="center", ha="left", fontsize=7, color=TEXT)
    return save(figure, context, "F12_confirmatory",
                "F12. The confirmatory tests: what each one measures, and what the replicates say",
                "α = 1 against HNSW, one dot per replicate; diamond and bar: mean and 95% interval. Solid line: no "
                "change; dashed: the margin the test uses. Decisions after Holm's correction within each round "
                "(C1-C4 on the first iNaturalist builds; C5-C8 on new builds and on Places-LT).")
