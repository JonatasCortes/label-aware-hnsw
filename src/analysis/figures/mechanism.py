"""Figures of the mechanism: promotion by class size, who is in the upper layers, insertion order, layer-0 graph.

F1, F2, F3 and F5. They show that the policy does what it specifies (M1),
what that changes in the upper layers (M2, M3), how the insertion order
distorts it (M4), and that the bottom layer is left intact (M6).
"""

# Matplotlib's annotations leave parts of the ``Axes`` methods unknown; that
# rule alone is relaxed in the figure modules, the only boundary with it.
# pyright: reportUnknownMemberType=false

from pathlib import Path

import numpy as np
from numpy import float64
from numpy.typing import NDArray

from src.analysis.analyses import Context, register
from src.analysis.figures._plot import (CATEGORICAL, SIZE_STEPS, TEXT, TEXT_SECONDARY, alpha_color, alpha_label,
                                        categorical_axis, legend_outside, log_scale, mean_interval, over_replicates,
                                        panels, percent_axis, range_positions, save, short_label, swatch)
from src.analysis.load import RunRecord
from src.analysis.statistics import paired
from src.analysis.tables import Table
from src.protocol.constants import DEFAULT_MAX_NEIGHBORS

MAIN = "main_inaturalist"
PLACES = "main_places_lt"
POLICY = "order_policy"
ORDERS = {"random": "random order", "rare_last": "rare classes last", "class_blocks": "one class at a time"}
# Size ranges merged into four groups, so a stacked bar stays readable. On iNaturalist they hold
# 24%, 62%, 10% and 4% of the classes; on Places-LT 16%, 32%, 36% and 16%.
SIZE_GROUPS = {"2-3": 0, "4-7": 0, "8-15": 0, "16-31": 1, "32-63": 1, "64-127": 2, "128-255": 2, "256+": 3}
SIZE_GROUP_NAMES = ("up to 15", "16 to 63", "64 to 255", "256 or more")


def _main_experiments(context: Context) -> list[tuple[str, tuple[RunRecord, ...]]]:
    """The builds of each main experiment that is complete: iNaturalist, then Places-LT."""
    found: list[tuple[str, tuple[RunRecord, ...]]] = []
    for experiment in (MAIN, PLACES):
        if context.complete(experiment):
            runs = context.runs(experiment)
            found.append((short_label(runs[0].declared), runs))
    return found


@register("F1_promotion", "Promotion rate against class size, with the measured slope of each alpha",
          ("M1",), (MAIN,), (PLACES,))
def promotion_figure(context: Context) -> list[Path]:
    """F1: share of each class promoted to layer 1 or above against class size, log-log, per alpha."""
    promotion = context.table("promotion").where(kind="build", layer=1)
    policy = context.table("policy")
    datasets = _main_experiments(context)
    figure, axes = panels(1, len(datasets), width=5.0, height=3.2)
    for ax, (title, runs) in zip(axes[0], datasets, strict=True):
        identities = [run.identity for run in runs]
        rows = promotion.where(run=identities)
        for alpha in rows.unique("alpha"):
            points = sorted((float(np.exp(group["log_size"].mean())), float((group["promoted"] / group["nodes"]).mean()))
                            for _, group in rows.where(alpha=alpha).split("group").items())
            sizes, rates = (np.array(values) for values in zip(*points, strict=True))
            slope = paired(policy.where(run=identities, alpha=alpha)["elasticity_1"]).mean
            shown = rates > 0
            ax.plot(sizes[shown], rates[shown], marker="o", color=alpha_color(alpha),
                    label=f"{alpha_label(alpha)}: slope {slope:+.2f}")
        log_scale(ax, x=True, y=True, percent_y=True)
        ax.set_title(title)
        ax.set_xlabel("class size (vectors)")
        ax.set_ylabel("share of the class in layer ≥ 1")
        legend_outside(ax, "slope of each line")
    return save(figure, context, "F1_promotion",
                "F1. The policy promotes rare classes more, in proportion to (class size)^−α",
                "One line per α, mean over builds. Both axes are logarithmic, so the target is a straight line of "
                "slope −α; HNSW (α = 0) promotes every class at the same rate.")


def _size_group_shares(rows: Table, column: str) -> NDArray[float64]:
    """Share of the total of ``column`` that falls in each of the four size groups."""
    totals = np.zeros(len(SIZE_GROUP_NAMES))
    for group, value in zip(rows["group"], rows[column], strict=True):
        totals[SIZE_GROUPS[str(group)]] += float(value)
    return totals / totals.sum() if totals.sum() > 0 else totals



@register("F2_layers", "Class make-up and class coverage of the upper layers, by alpha", ("M2", "M3"), (MAIN,))
def layers_figure(context: Context) -> list[Path]:
    """F2: stacked shares of each size group in layers 1 and 2, and the classes each layer covers."""
    runs = context.runs(MAIN)
    identities = [run.identity for run in runs]
    promotion = context.table("promotion").where(run=identities, kind="build")
    layers = context.table("layers").where(run=identities, fraction=1.0)
    alphas = promotion.unique("alpha")
    figure, axes = panels(1, 2, width=5.2, height=3.4)

    make_up = axes[0][0]
    positions: list[float] = []
    names: list[str] = []
    for layer_index, layer in enumerate((1, 2)):
        rows = promotion.where(layer=layer)
        start = layer_index * (len(alphas) + 2)
        bars = [("base", _size_group_shares(rows.where(alpha=0.0, replicate=rows.unique("replicate")[0]),
                                                    "nodes"))]
        for alpha in alphas:
            per_build = [_size_group_shares(build_rows, "promoted")
                         for _, build_rows in rows.where(alpha=alpha).split("run").items()]
            bars.append((f"{alpha:g}".removeprefix("0") if alpha not in (0.0, 1.0) else f"{alpha:g}",
                         np.mean(per_build, axis=0)))
        for offset, (name, shares) in enumerate(bars):
            x = start + offset
            bottom = 0.0
            for group_index, share in enumerate(shares):
                make_up.bar(x, share, bottom=bottom, width=0.8, color=SIZE_STEPS[group_index],
                            edgecolor="white", linewidth=1.0)
                bottom += share
            if offset > 0:
                make_up.text(x, shares[0] / 2, f"{shares[0] * 100:.0f}", ha="center", va="center", fontsize=6,
                             color=TEXT)
            positions.append(x)
            names.append(name)
        make_up.text(start + len(bars) / 2 - 0.5, 1.04, f"layer {layer}", ha="center", va="bottom",
                     color=TEXT, fontsize=8)
    make_up.set_xticks(positions, names, fontsize=7)
    make_up.set_xlabel("α (first bar of each layer: the whole base)")
    make_up.set_ylim(0, 1.12)
    make_up.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    percent_axis(make_up)
    make_up.set_ylabel("share of the layer's vectors")
    make_up.grid(axis="x", visible=False)
    make_up.set_title("Who is in the layer, by class size", fontsize=8)
    legend_outside(make_up, "class size\n(vectors)",
                   [swatch(color, name) for color, name in reversed(list(zip(SIZE_STEPS, SIZE_GROUP_NAMES)))])

    coverage = axes[0][1]
    shown_layers = [layer for layer in sorted(set(layers["layer"].astype(int))) if layer <= 3]
    width = 0.8 / len(alphas)
    for index, alpha in enumerate(alphas):
        summary = over_replicates(layers.where(alpha=alpha, layer=shown_layers), ("layer",), "coverage")
        xs = np.array([key[0] for key in sorted(summary)], dtype=float64) + (index - (len(alphas) - 1) / 2) * width
        coverage.bar(xs, [summary[key][0] for key in sorted(summary)], width=width, color=alpha_color(alpha),
                     edgecolor="white", linewidth=0.8)
    ceiling = over_replicates(layers.where(alpha=0.0, layer=shown_layers), ("layer",), "ceiling")
    for (layer,), (value, *_) in sorted(ceiling.items()):
        coverage.plot([layer - 0.45, layer + 0.45], [value, value], color=TEXT, linewidth=1.2,
                      label="most a layer of that size can cover" if layer == shown_layers[0] else None)
    coverage.set_xticks(shown_layers, [f"layer {layer}" for layer in shown_layers])
    coverage.set_ylim(0, 1.05)
    percent_axis(coverage)
    coverage.set_ylabel("classes with a vector in the layer")
    coverage.grid(axis="x", visible=False)
    coverage.set_title("Classes present in the layer (bars: α = 0 to 1)", fontsize=8)
    ceiling_handle = coverage.get_legend_handles_labels()[0]
    legend_outside(coverage, None, [*(swatch(alpha_color(alpha), alpha_label(alpha)) for alpha in alphas),
                                    *ceiling_handle])

    sizes = {layer: [float(rows["size"].mean()) for _, rows in layers.where(layer=layer).split("alpha").items()]
             for layer in (1, 2)}
    spread = max(abs(value / sizes[layer][0] - 1) for layer in sizes for value in sizes[layer]) * 100
    return save(figure, context, "F2_layers",
                f"F2. Rare classes take a larger share of the upper layers ({short_label(runs[0].declared)})",
                f"Layer sizes stay the same for every α (layer 1 ≈ {sizes[1][0]:,.0f} vectors, layer 2 ≈ "
                f"{sizes[2][0]:,.0f}; largest change {spread:.1f}%): the policy only changes who is in them. "
                "Numbers in the bars: % of the layer from classes of up to 15 vectors.")


@register("F3_order", "Size of the upper layers for each insertion order (policy alone)", ("M4",), (POLICY,))
def order_figure(context: Context) -> list[Path]:
    """F3: change in the size of layers 1 and 2 relative to alpha = 0, per insertion order."""
    simulations = context.runs(POLICY, "simulation")
    policy = context.table("policy").where(run=[run.identity for run in simulations],
                                           max_neighbors=DEFAULT_MAX_NEIGHBORS)
    figure, axes = panels(1, 2, width=3.6, height=3.0)
    for ax, layer in zip(axes[0], (1, 2), strict=True):
        for index, (order, name) in enumerate(ORDERS.items()):
            rows = policy.where(order=order)
            sizes = {(float(alpha), int(replicate)): float(size) for alpha, replicate, size in
                     zip(rows["alpha"], rows["replicate"], rows[f"layer_{layer}"], strict=True)}
            alphas = sorted({alpha for alpha, _ in sizes})
            means: list[float] = []
            lows: list[float] = []
            highs: list[float] = []
            for alpha in alphas:
                change = [sizes[(alpha, replicate)] / sizes[(0.0, replicate)] - 1
                          for (other, replicate) in sizes if other == alpha and sizes.get((0.0, replicate), 0) > 0]
                mean, low, high = mean_interval(change)
                means.append(mean)
                lows.append(low)
                highs.append(high)
            ax.fill_between(alphas, lows, highs, color=CATEGORICAL[index], alpha=0.15, linewidth=0)
            ax.plot(alphas, means, marker="o", color=CATEGORICAL[index], label=name)
            ax.annotate(name, xy=(alphas[-1], means[-1]), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=7, color=TEXT)
        ax.axhline(0.0, color=TEXT_SECONDARY, linewidth=0.8)
        percent_axis(ax, signed=True)
        ax.set_xticks([0, 0.5, 1.0], ["0", "0.5", "1"])
        ax.set_xlim(-0.05, 1.55)
        ax.spines["bottom"].set_bounds(0, 1)
        ax.set_xlabel("α")
        ax.set_ylabel("change in layer size vs α = 0")
        ax.set_title(f"layer {layer}", fontsize=8)
    handles, labels = axes[0][0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=len(labels), title="insertion order")
    return save(figure, context, "F3_order",
                "F3. When classes arrive in a skewed order, the upper layers grow",
                "The policy only sees the classes inserted so far. In random order it keeps layer sizes; when rare "
                "classes come last or classes come one at a time, it over-promotes. Policy alone, iNaturalist labels, "
                "M = 16; band: 95% interval over replicates.")


@register("F5_graph", "Layer-0 in-degree by class size, and nodes no search can reach", ("M6",), (MAIN,))
def graph_figure(context: Context) -> list[Path]:
    """F5: mean in-degree of layer-0 nodes per size range and alpha, with the count of unreachable nodes."""
    graph = context.table("graph").where(run=[run.identity for run in context.runs(MAIN)], fraction=1.0)
    alphas = graph.unique("alpha")
    # Intermediate α have fewer replicates; averaging each α over its own would show replicate
    # differences as α differences, so only the replicates every α has are drawn.
    shared: set[float] = {float(replicate) for replicate in graph["replicate"]}
    for alpha in alphas:
        shared &= {float(replicate) for replicate in graph.where(alpha=alpha)["replicate"]}
    graph = graph.where(replicate=sorted(shared))
    ranges, position = range_positions(graph.unique("group"))
    figure, axes = panels(1, 1, width=6.0, height=2.8)
    ax = axes[0][0]
    for index, alpha in enumerate(alphas):
        summary = over_replicates(graph.where(alpha=alpha, group=ranges), ("group",), "in_degree")
        keys = sorted(summary, key=lambda key: position[key[0]])
        xs = np.array([position[key[0]] for key in keys], dtype=float64) + (index - (len(alphas) - 1) / 2) * 0.12
        ax.plot(xs, [summary[key][0] for key in keys], marker="o", linestyle="none", color=alpha_color(alpha),
                label=alpha_label(alpha), markeredgecolor="white", markeredgewidth=0.6)
    categorical_axis(ax, ranges, "class size range (vectors)")
    ax.set_ylim(bottom=0)
    ax.set_ylabel("incoming links per node")
    legend_outside(ax)
    whole = graph.where(group="all")
    unreachable = whole["unreachable"] * whole["nodes"]
    return save(figure, context, "F5_graph",
                "F5. The bottom layer is unchanged: every class keeps the same number of incoming links",
                f"Layer 0 of the {len(shared)} replicates built with every α, by class size. Nodes that no search "
                f"can reach: at most "
                f"{int(round(float(unreachable.max())))} of {int(whole['nodes'].max()):,} in any build, for every α.")
