"""Figures of paired effects: regime map, query distribution, conditions, costs, variability (F7, F8, F10, F11, F12)."""

# Matplotlib's annotations leave parts of the ``Axes`` methods unknown; that
# rule alone is relaxed in the figure modules, the only boundary with it.
# pyright: reportUnknownMemberType=false

import math
from collections.abc import Callable
from pathlib import Path

import numpy as np

from src.analysis.aggregation import ALL, MACRO, MICRO, TAIL
from src.analysis.analyses import Context, register
from src.analysis.contrasts import at_target, difference, matched_cost
from src.analysis.figures._plot import (CATEGORICAL, DIVERGING, REFERENCE, TEXT, alpha_color, alpha_label,
                                        categorical_axis, errorbar, mean_interval, panels, populated, range_positions, save,
                                        short_label)
from src.analysis.load import RunRecord, pairs
from src.analysis.reports import confirmatory_tests
from src.analysis.statistics import paired
from src.protocol.constants import (BETAS, CONFIRMATORY_EF, CONFIRMATORY_K, COST_MARGIN, RECALL_MARGIN,
                                    REFERENCE_EF, TARGET_RECALLS)

MAIN = "main_inaturalist"
IMBALANCE = "imbalance_cifar100"
SEPARATION = "separation_synthetic"
CLASSES = "classes_inaturalist"
BASE_SIZE = "base_size_inaturalist"
ORDER = "order_index"
SENSITIVITY = "sensitivity_m"
_POINTS = 100.0

Pairs = list[tuple[RunRecord, RunRecord]]


def _extreme_pairs(runs: tuple[RunRecord, ...]) -> Pairs:
    return pairs(run for run in runs if run.alpha in (0.0, 1.0))


def _by_condition(context: Context, experiment: str) -> dict[str, Pairs]:
    grouped: dict[str, Pairs] = {}
    for pair in _extreme_pairs(context.runs(experiment)):
        grouped.setdefault(pair[0].label, []).append(pair)
    return grouped


@register("F7_regimes", "Matched-cost change in recall by reference ef and class size, per dataset",
          ("E1", "E2"), (MAIN,), (IMBALANCE, SEPARATION))
def regimes_figure(context: Context) -> list[Path]:
    """F7: heat map of the matched-cost change in recall (alpha 1 vs 0), marked where the interval excludes 0."""
    main = _extreme_pairs(context.runs(MAIN))
    panels_data: list[tuple[str, Pairs]] = [(short_label(main[0][0].declared), main)] if main else []
    for experiment in (IMBALANCE, SEPARATION):
        if context.complete(experiment):
            panels_data += [(short_label(chosen[0][0].declared), chosen)
                            for _, chosen in sorted(_by_condition(context, experiment).items())]
    quality = context.table("quality")
    columns = [(k, ef) for k in sorted(REFERENCE_EF) for ef in REFERENCE_EF[k]]
    figure, axes = panels(1, len(panels_data), width=2.8, height=3.0)
    image = None
    for ax, (title, chosen) in zip(axes[0], panels_data, strict=True):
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
        limit = max(1.0, float(np.nanmax(np.abs(values)))) if np.isfinite(values).any() else 1.0
        image = ax.imshow(values, cmap=DIVERGING, vmin=-limit, vmax=limit, aspect="auto", origin="lower")
        ax.set_xticks(range(len(columns)), [str(ef) for _, ef in columns])
        for boundary in np.flatnonzero(np.diff([k for k, _ in columns])):
            ax.axvline(boundary + 0.5, color=TEXT, linewidth=0.8)
        ax.set_yticks(range(len(ranges)), ranges)
        ax.set_xlabel("ef_ref (k = 1 | k = 10)")
        ax.set_ylabel("class size range")
        ax.set_title(title, fontsize=8)
        ax.grid(False)
        figure.colorbar(image, ax=ax, label="Δ recall (points)", shrink=0.8)
    return save(figure, context, "F7_regimes",
                "F7. Where the policy changes recall at equal cost (α = 1 vs 0, macro within range; "
                "• interval excludes 0, ◆ beyond ±0.5 pt)")


@register("F8_query_distribution", "Net matched-cost change against the query weighting exponent beta",
          ("E2",), (MAIN,))
def query_distribution_figure(context: Context) -> list[Path]:
    """F8: matched-cost change in recall@10 for every beta and alpha, with marks at macro and micro."""
    quality = context.table("quality")
    runs = context.runs(MAIN)
    figure, axes = panels(1, 1, width=4.2, height=3.0)
    ax = axes[0][0]
    for alpha in sorted({run.alpha for run in runs} - {0.0}):
        chosen = pairs(run for run in runs if run.alpha in (0.0, alpha))
        points = [(*mean_interval(matched_cost(quality, chosen, fraction=1.0, k=CONFIRMATORY_K,
                                               ef_ref=CONFIRMATORY_EF, group=ALL, beta=beta)["difference"] * _POINTS),
                   math.inf) for beta in BETAS]
        errorbar(ax, list(BETAS), points, alpha_color(alpha), alpha_label(alpha))
    for beta, label in ((MACRO, "macro"), (MICRO, "micro")):
        ax.axvline(beta, color=REFERENCE, linewidth=0.8, linestyle=":")
        ax.text(beta, 1.0, label, transform=ax.get_xaxis_transform(), ha="center", va="bottom", color=REFERENCE)
    ax.axhline(0.0, color=REFERENCE, linewidth=0.8)
    ax.set_xlabel("β (query weight ∝ n_c^β; β < 0 favours rare classes)")
    ax.set_ylabel(f"Δ recall@{CONFIRMATORY_K} at matched cost (points)")
    ax.legend()
    return save(figure, context, "F8_query_distribution",
                f"F8. Net effect by query distribution (iNaturalist, matched cost of α = 0 at ef = {CONFIRMATORY_EF})")


def _factor_panels(context: Context) -> list[tuple[str, list[tuple[str, Pairs, float]]]]:
    """For each factor: its levels, the alpha 1 vs 0 pairs of each, and the measurement fraction."""
    main = _extreme_pairs(context.runs(MAIN))
    factors: list[tuple[str, list[tuple[str, Pairs, float]]]] = []

    def levels(experiment: str, describe: Callable[[RunRecord], float], name: Callable[[float], str]) -> list[tuple[str, Pairs, float]]:
        grouped: dict[float, Pairs] = {}
        for pair in _extreme_pairs(context.runs(experiment)):
            grouped.setdefault(describe(pair[0]), []).append(pair)
        return [(name(value), grouped[value], 1.0) for value in sorted(grouped)]

    if context.complete(IMBALANCE):
        factors.append(("imbalance ratio", levels(IMBALANCE, lambda run: float(run.declared.transform_params["ratio"]),
                                                  lambda value: f"{value:g}")))
    if context.complete(SEPARATION):
        factors.append(("separation (spread σ)", levels(SEPARATION,
                                                        lambda run: float(run.declared.dataset_params["spread"]),
                                                        lambda value: f"{value:g}")))
    if context.complete(CLASSES):
        found = levels(CLASSES, lambda run: float(run.declared.transform_params["count"]), lambda value: f"{value:g}")
        factors.append(("number of classes", [*found, ("all", main, 1.0)]))
    if context.complete(BASE_SIZE):
        prefix = [pair for pair in main if pair[0].replicate in {run.replicate for run in context.runs(BASE_SIZE)}]
        fractions = context.catalogue.experiments[BASE_SIZE].fractions
        factors.append(("base fraction", [*((f"{fraction:g}", prefix, fraction) for fraction in fractions),
                                          ("1", prefix, 1.0)]))
    if context.complete(SENSITIVITY):
        found = levels(SENSITIVITY, lambda run: float(run.max_neighbors), lambda value: f"{value:g}")
        factors.append(("M", sorted([*found, ("16", main, 1.0)], key=lambda level: float(level[0]))))
    return factors


@register("F10_conditions", "Matched-cost change for the tail (macro) and all queries (micro) across conditions",
          ("E3", "E4"), (MAIN,), (IMBALANCE, SEPARATION, CLASSES, BASE_SIZE, SENSITIVITY))
def conditions_figure(context: Context) -> list[Path]:
    """F10: the confirmatory-point effect of alpha 1 vs 0 for each level of each factor."""
    quality = context.table("quality")
    factors = _factor_panels(context)
    if not factors:
        factors = [("main experiment", [("all", _extreme_pairs(context.runs(MAIN)), 1.0)])]
    figure, axes = panels(1, len(factors), width=2.6, height=2.8)
    for ax, (factor, levels) in zip(axes[0], factors, strict=True):
        for index, (label, group, beta) in enumerate(((f"tail, macro", TAIL, MACRO), ("all, micro", ALL, MICRO))):
            points = [(*mean_interval(matched_cost(quality, chosen, fraction=fraction, k=CONFIRMATORY_K,
                                                   ef_ref=CONFIRMATORY_EF, group=group, beta=beta)["difference"]
                                      * _POINTS), math.inf) for _, chosen, fraction in levels]
            errorbar(ax, list(range(len(levels))), points, CATEGORICAL[index], label,
                     offset=(index - 0.5) * 0.12, line=False)
        ax.axhspan(-RECALL_MARGIN * _POINTS, RECALL_MARGIN * _POINTS, color=REFERENCE, alpha=0.12, linewidth=0)
        ax.axhline(0.0, color=REFERENCE, linewidth=0.8)
        categorical_axis(ax, [level[0] for level in levels], factor)
        ax.set_ylabel(f"Δ recall@{CONFIRMATORY_K} at matched cost (points)")
    axes[0][0].legend()
    return save(figure, context, "F10_conditions",
                f"F10. Effect across conditions (α = 1 vs 0, cost of α = 0 at ef = {CONFIRMATORY_EF}; band: ±0.5 pt)")


@register("F11_costs", "Build and search cost ratios of alpha 1 to alpha 0, by experiment and order",
          ("E5", "M4"), (MAIN,), (ORDER, SENSITIVITY, IMBALANCE, SEPARATION, CLASSES))
def costs_figure(context: Context) -> list[Path]:
    """F11: percent change of build distances, upper-layer memory, layers and cost at a recall target."""
    builds, quality = context.table("builds"), context.table("quality")
    target = TARGET_RECALLS[1]
    rows: list[tuple[str, Pairs]] = []
    for experiment in (MAIN, ORDER, SENSITIVITY, IMBALANCE, SEPARATION, CLASSES):
        if not context.complete(experiment):
            continue
        grouped: dict[tuple[str, str, int], Pairs] = {}
        for pair in _extreme_pairs(context.runs(experiment)):
            run = pair[0]
            grouped.setdefault((short_label(run.declared), run.order, run.max_neighbors), []).append(pair)
        rows += [(f"{label} · {order.replace('_', ' ')} · M = {m}", chosen)
                 for (label, order, m), chosen in sorted(grouped.items()) if f"{label} · {order.replace('_', ' ')} · M = {m}"
                 not in {row[0] for row in rows}]
    measures: list[tuple[str, Callable[[Pairs], np.ndarray]]] = [
        ("build distances", lambda chosen: difference(builds, chosen, "distance_computations",
                                                                  log_ratio=True)["difference"]),
        ("upper-layer memory", lambda chosen: difference(builds, chosen, "upper_memory", log_ratio=True)["difference"]),
        ("layers", lambda chosen: difference(builds, chosen, "layers", log_ratio=True)["difference"]),
        (f"search cost to recall@10 {target:g}",
         lambda chosen: at_target(quality, chosen, fraction=1.0, k=CONFIRMATORY_K, group=ALL, beta=MICRO,
                                  target=target)["difference"]),
    ]
    figure, axes = panels(1, len(measures), width=2.4, height=0.3 * len(rows) + 1.4)
    for ax, (title, measure) in zip(axes[0], measures, strict=True):
        for position, (_, chosen) in enumerate(rows):
            mean, low, high = (100 * (math.exp(value) - 1) if math.isfinite(value) else math.nan
                               for value in mean_interval(measure(chosen)))
            ax.plot([low, high], [position, position], color=CATEGORICAL[0], linewidth=1.0)
            ax.plot(mean, position, marker="o", color=CATEGORICAL[0], markeredgecolor="white")
        ax.axvspan(-COST_MARGIN * 100, COST_MARGIN * 100, color=REFERENCE, alpha=0.12, linewidth=0)
        ax.axvline(0.0, color=REFERENCE, linewidth=0.8)
        ax.set_yticks(range(len(rows)), [row[0] for row in rows] if ax is axes[0][0] else [""] * len(rows))
        ax.invert_yaxis()
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("change (%)")
    return save(figure, context, "F11_costs",
                "F11. Costs of α = 1 relative to α = 0, mean and 95% CI over replicates (band: ±3%; search cost micro)")


@register("F12_variability", "Per-replicate paired differences of the confirmatory tests", ("C1", "C2", "C3", "C4"),
          (MAIN,))
def variability_figure(context: Context) -> list[Path]:
    """F12: dot plot of each replicate's paired difference for C1-C4, with mean and interval."""
    tests = confirmatory_tests(context)
    figure, axes = panels(1, len(tests), width=2.2, height=2.6)
    scales = {"C1": (1.0, "Δ median log10 rank"), "C2": (_POINTS, "Δ recall (points)"),
              "C3": (_POINTS, "Δ recall (points)"), "C4": (100.0, "Δ ln build cost × 100")}
    for ax, test in zip(axes[0], tests, strict=True):
        scale, label = scales[test.name]
        values = test.differences["difference"] * scale
        jitter = np.linspace(-0.12, 0.12, len(values)) if len(values) else values
        ax.plot(jitter, values, linestyle="none", marker="o", color=CATEGORICAL[0], alpha=0.7)
        summary = test.summary
        ax.plot([0.3, 0.3], [summary.low * scale, summary.high * scale], color=TEXT, linewidth=1.2)
        ax.plot(0.3, summary.mean * scale, marker="D", color=TEXT)
        ax.axhline(0.0, color=REFERENCE, linewidth=0.8)
        ax.set_xlim(-0.5, 0.6)
        ax.set_xticks([])
        ax.set_title(test.name)
        ax.set_ylabel(label)
    return save(figure, context, "F12_variability",
                "F12. Paired differences per replicate (α = 1 vs 0, iNaturalist) with mean and 95% CI")
