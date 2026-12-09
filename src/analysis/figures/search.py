"""Figures of the search: where the descent lands, quality against cost, what the embedding allows (F4, F6, F9).

Each figure has one row per main dataset that is complete (iNaturalist, then
Places-LT), so the second dataset reads exactly like the first.
"""

# Matplotlib's annotations leave parts of the ``Axes`` methods unknown; that
# rule alone is relaxed in the figure modules, the only boundary with it.
# pyright: reportUnknownMemberType=false

import math
from pathlib import Path

import numpy as np

from src.analysis.aggregation import ALL, MACRO, MICRO, TAIL
from src.analysis.analyses import Context, register
from src.analysis.contrasts import matched_cost
from src.analysis.figures._plot import (CATEGORICAL, CONTROLS, REFERENCE, TEXT, TEXT_SECONDARY, alpha_color,
                                        alpha_label, categorical_axis, errorbar, legend_outside, log_scale,
                                        mean_interval, over_replicates, panels, percent_axis, populated,
                                        range_positions, save, short_label)
from src.analysis.load import RunRecord, pairs
from src.analysis.tables import Table
from src.protocol.constants import CONFIRMATORY_EF, CONFIRMATORY_K, EF_GRID, FADED_BELOW_QUERIES

MAIN = "main_inaturalist"
PLACES = "main_places_lt"
_POINTS = 100.0


def _datasets(context: Context) -> list[tuple[str, tuple[RunRecord, ...]]]:
    """The builds of each main experiment that is complete: iNaturalist, then Places-LT."""
    found: list[tuple[str, tuple[RunRecord, ...]]] = []
    for experiment in (MAIN, PLACES):
        if context.complete(experiment):
            runs = context.runs(experiment)
            found.append((short_label(runs[0].declared), runs))
    return found


@register("F4_entry", "Rank and class of the node where the descent enters layer 0, by class size",
          ("M5", "C1"), (MAIN,), (PLACES,))
def entry_figure(context: Context) -> list[Path]:
    """F4: median rank of the entry node and share of entries of the query's class, per size range and alpha."""
    datasets = _datasets(context)
    figure, axes = panels(len(datasets), 2, width=4.5, height=2.8)
    for row, (title, runs) in enumerate(datasets):
        entry = populated(context.table("entry").where(run=[run.identity for run in runs], fraction=1.0,
                                                       beta=MACRO))
        ranges, position = range_positions(entry.unique("group"))
        entry = entry.where(group=ranges)
        alphas = entry.unique("alpha")
        rank_ax, class_ax = axes[row]
        for index, alpha in enumerate(alphas):
            offset = (index - (len(alphas) - 1) / 2) * 0.09
            summary = over_replicates(entry.where(alpha=alpha), ("group",), "median_log_rank")
            keys = sorted(summary, key=lambda key: position[key[0]])
            # The table holds log10 ranks; the axis shows ranks.
            ranks = [(10 ** mean, 10 ** low, 10 ** high, queries)
                     for mean, low, high, queries in (summary[key] for key in keys)]
            errorbar(rank_ax, [position[key[0]] for key in keys], ranks, alpha_color(alpha), alpha_label(alpha),
                     offset=offset)
            share = over_replicates(entry.where(alpha=alpha), ("group",), "same_class")
            errorbar(class_ax, [position[key[0]] for key in keys], [share[key] for key in keys], alpha_color(alpha),
                     alpha_label(alpha), offset=offset)
        geometry = over_replicates(entry.where(alpha=0.0), ("group",), "nearest_same_class")
        keys = sorted(geometry, key=lambda key: position[key[0]])
        class_ax.plot([position[key[0]] for key in keys], [geometry[key][0] for key in keys], color=TEXT,
                      linestyle="--", linewidth=1.0, label="nearest neighbour of the query")
        log_scale(rank_ax, x=False, y=True)
        rank_ax.set_ylabel("entry node: median rank")
        rank_ax.set_title(f"{title} · rank of the entry node (1 = nearest)", fontsize=8)
        class_ax.set_ylim(0, 1)
        percent_axis(class_ax)
        class_ax.set_ylabel("entries in the query's class")
        class_ax.set_title(f"{title} · entry node of the query's class", fontsize=8)
        for ax in (rank_ax, class_ax):
            categorical_axis(ax, ranges, "class size of the query (vectors)")
        legend_outside(class_ax)
    return save(figure, context, "F4_entry",
                "F4. With the policy, the search enters the bottom layer closer to queries of rare classes",
                "Rank: position of the entry node among the query's true neighbours (median over queries, mean over "
                "builds, 95% interval). Dashed: how often the query's own nearest neighbour is of its class, for "
                "reference; an entry node can exceed it, since it need not be the nearest. Faded: fewer than 30 "
                "queries.")


def _gain_curve(quality: Table, chosen: list[tuple[RunRecord, RunRecord]], group: str, beta: float,
                search: str = "search") -> tuple[list[float], list[tuple[float, float, float, float]]]:
    """Matched-cost change in recall@1 at every reference ef: x is the reference cost, y the mean and interval."""
    costs: list[float] = []
    points: list[tuple[float, float, float, float]] = []
    for ef in EF_GRID:
        table = matched_cost(quality, chosen, fraction=1.0, k=1, ef_ref=ef, group=group, beta=beta, search=search)
        if not len(table) or not np.isfinite(table["cost"]).any():
            continue
        values = table["difference"] * _POINTS
        if not np.isfinite(values).any():
            continue
        costs.append(float(np.nanmean(table["cost"])))
        points.append((*mean_interval(values), math.inf))
    return costs, points


@register("F6_quality_cost", "Recall@1 against cost, and its change with alpha at equal cost",
          ("E0", "E1", "E2"), (MAIN,), (PLACES,))
def quality_cost_figure(context: Context) -> list[Path]:
    """F6: recall@1 against cost with the two controls, then the matched-cost change for the tail and all queries."""
    datasets = _datasets(context)
    figure, axes = panels(len(datasets), 3, width=3.3, height=2.8)
    for row, (title, runs) in enumerate(datasets):
        quality = populated(context.table("quality").where(run=[run.identity for run in runs], fraction=1.0, k=1))
        curve_ax = axes[row][0]
        curves = quality.where(group=ALL, beta=MICRO, alpha=0.0)
        for label, color, style, search in (("HNSW (α = 0)", alpha_color(0.0), "-", "search"),
                                            *((label, color, style, search)
                                              for search, (label, color, style) in CONTROLS.items())):
            by_ef = sorted(curves.where(search=search).split("ef").items())
            if by_ef:
                curve_ax.plot([float(rows["cost"].mean()) for _, rows in by_ef],
                              [float(rows["recall"].mean()) for _, rows in by_ef], color=color, linestyle=style,
                              marker="o" if style == "-" else None, markersize=2.5, label=label)
        log_scale(curve_ax)
        curve_ax.set_ylim(top=1.01)
        percent_axis(curve_ax)
        curve_ax.set_xlabel("distance computations per query")
        curve_ax.set_ylabel("recall@1, all queries")
        curve_ax.set_title(f"{title} · room left by the upper layers", fontsize=8)
        curve_ax.legend(loc="lower right")
        for ax, (name, group, beta) in zip(axes[row][1:], (("rare classes, every class equal", TAIL, MACRO),
                                                           ("all queries, every vector equal", ALL, MICRO)),
                                           strict=True):
            for alpha in (0.5, 1.0):
                chosen = pairs(run for run in runs if run.alpha in (0.0, alpha))
                costs, points = _gain_curve(quality, chosen, group, beta)
                if costs:
                    errorbar(ax, costs, points, alpha_color(alpha), alpha_label(alpha))
            ax.axhline(0.0, color=TEXT_SECONDARY, linewidth=0.8)
            log_scale(ax)
            ax.set_xlabel("cost of HNSW at the compared point")
            ax.set_ylabel("change in recall@1 (points)")
            ax.set_title(f"{title} · {name}", fontsize=8)
        legend_outside(axes[row][2])
    return save(figure, context, "F6_quality_cost",
                "F6. The policy's gain sits at the cheapest searches and fades as the search budget grows",
                "Left: recall against cost for HNSW, one point per ef from 1 to 256. 'No hierarchy' starts every search "
                "at one fixed node; 'best entry' starts at the query's true nearest neighbour: the room between them is "
                "all any choice of upper layers can gain. Middle and right: recall of α = 0.5 and 1 minus that of HNSW "
                "at the same cost, mean and 95% interval over builds.")


@register("F9_embedding", "Same-class neighbours in the embedding, and what the policy changes in each kind",
          ("E1", "E3"), (MAIN,), (PLACES,))
def embedding_figure(context: Context) -> list[Path]:
    """F9: share of a query's true neighbours in its class, and the matched-cost change for both kinds of neighbour."""
    datasets = _datasets(context)
    figure, axes = panels(len(datasets), 2, width=4.5, height=2.8)
    for row, (title, runs) in enumerate(datasets):
        identities = [run.identity for run in runs]
        entry = context.table("entry").where(run=identities, fraction=1.0, beta=MACRO, alpha=0.0)
        quality = context.table("quality")
        counted = entry.where(beta=MACRO)
        ranges, position = range_positions(
            group for group in populated(counted)["group"]
            if counted.where(group=group)["queries"].min() >= FADED_BELOW_QUERIES)
        ceiling_ax, change_ax = axes[row]
        purity = over_replicates(entry.where(group=ranges), ("group",), f"purity_{CONFIRMATORY_K}")
        keys = sorted(purity, key=lambda key: position[key[0]])
        ceiling_ax.bar([position[key[0]] for key in keys], [purity[key][0] for key in keys], width=0.7,
                       color=REFERENCE)
        ceiling_ax.set_ylim(0, 1)
        percent_axis(ceiling_ax)
        ceiling_ax.set_ylabel("of the true top-10")
        ceiling_ax.set_title(f"{title} · true neighbours in the query's class", fontsize=8)
        ceiling_ax.grid(axis="x", visible=False)
        chosen = pairs(run for run in runs if run.alpha in (0.0, 1.0))
        for index, (metric, label) in enumerate((("same_class_recall", "neighbours of the query's class"),
                                                 ("other_class_recall", "neighbours of other classes"))):
            points: list[tuple[float, float, float, float]] = []
            for group in ranges:
                values = matched_cost(quality, chosen, fraction=1.0, k=CONFIRMATORY_K, ef_ref=CONFIRMATORY_EF, group=group,
                                      beta=MACRO, metric=metric)["difference"] * _POINTS
                points.append((*mean_interval(values), math.inf))
            errorbar(change_ax, list(range(len(ranges))), points, CATEGORICAL[index], label,
                     offset=(index - 0.5) * 0.15, line=False)
        change_ax.axhline(0.0, color=TEXT_SECONDARY, linewidth=0.8)
        change_ax.set_ylabel("change in recall@10 (points)")
        change_ax.set_title(f"{title} · change with α = 1, at equal cost", fontsize=8)
        for ax in (ceiling_ax, change_ax):
            categorical_axis(ax, ranges, "class size of the query (vectors)")
        legend_outside(change_ax, "found among the true top-10")
    return save(figure, context, "F9_embedding",
                "F9. The policy helps find a query's own class, where the embedding puts it among the nearest",
                "Size ranges with fewer than 30 queries are left out. Left: share of a query's 10 true nearest "
                "neighbours that belong to its class (needs no index). Right: "
                f"change in the share of each kind of true neighbour found, α = 1 against HNSW at the cost of HNSW with "
                f"ef = {CONFIRMATORY_EF} (mean and 95% interval over builds): the gain should come from the query's "
                "class without losing the others.")

