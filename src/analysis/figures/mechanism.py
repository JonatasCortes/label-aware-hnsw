"""Figures of the mechanism: promotion by class size, layer composition, insertion order, layer-0 graph (F1, F2, F3, F5)."""

# Matplotlib's annotations leave parts of the ``Axes`` methods unknown; that
# rule alone is relaxed in the figure modules, the only boundary with it.
# pyright: reportUnknownMemberType=false

from pathlib import Path

import numpy as np
from numpy import float64

from src.analysis.analyses import Context, register
from src.analysis.figures._plot import (CATEGORICAL, REFERENCE, alpha_color, alpha_label, categorical_axis,
                                        errorbar, integer_axis, log_scale, mean_interval, over_replicates, panels,
                                        range_positions, save)
from src.analysis.load import pairs
from src.analysis.statistics import paired
from src.analysis.tables import Table
from src.protocol.constants import DEFAULT_MAX_NEIGHBORS

MAIN = "main_inaturalist"
POLICY = "order_policy"
ORDERS = ("random", "rare_last", "class_blocks")


def _rates(table: Table) -> Table:
    """Add the promotion rate and the intended rate of each row of the promotion table."""
    columns = dict(table.columns)
    columns["rate"] = table["promoted"] / table["nodes"]
    columns["intended_rate"] = table["intended"] / table["nodes"]
    columns["realised"] = table["promoted"] / np.maximum(table["intended"], 1e-12)
    return Table(columns)


@register("F1_elasticity", "Promotion rate against class size, built indexes inside the simulated range",
          ("M1",), (MAIN, POLICY))
def elasticity_figure(context: Context) -> list[Path]:
    """F1: log promotion rate against log class size, per layer, with the simulated 95% band."""
    promotion = _rates(context.table("promotion"))
    builds = promotion.where(run=[run.identity for run in context.runs(MAIN)], kind="build")
    simulations = promotion.where(run=[run.identity for run in context.runs(POLICY, "simulation")],
                                  order="random", max_neighbors=DEFAULT_MAX_NEIGHBORS)
    slopes = context.table("policy").where(run=[run.identity for run in context.runs(MAIN)])
    figure, axes = panels(1, 2, width=3.6, height=3.0)
    for column, layer in enumerate((1, 2)):
        ax = axes[0][column]
        for alpha in builds.unique("alpha"):
            band = simulations.where(alpha=alpha, layer=layer)
            x_band: list[float] = []
            low: list[float] = []
            high: list[float] = []
            for (_,), rows in band.split("group").items():
                x_band.append(float(np.exp(rows["log_size"].mean())))
                low.append(float(np.quantile(rows["rate"], 0.025)))
                high.append(float(np.quantile(rows["rate"], 0.975)))
            order = np.argsort(x_band)
            ax.fill_between(np.array(x_band)[order], np.array(low)[order], np.array(high)[order],
                            color=alpha_color(alpha), alpha=0.15, linewidth=0)
            observed = builds.where(alpha=alpha, layer=layer)
            points = sorted((float(np.exp(rows["log_size"].mean())), float(rows["rate"].mean()),
                             float(rows["intended_rate"].mean())) for _, rows in observed.split("group").items())
            xs, rates, wanted = (np.array(values) for values in zip(*points, strict=True))
            slope = paired(slopes.where(alpha=alpha)[f"elasticity_{layer}"]).mean
            visible = rates > 0
            ax.plot(xs[visible], rates[visible], marker="o", color=alpha_color(alpha),
                    label=f"{alpha_label(alpha)}" + (f" (slope {slope:+.2f})" if np.isfinite(slope) else ""))
            ax.plot(xs, wanted, linestyle="--", color=alpha_color(alpha), linewidth=1.0)
        log_scale(ax, x=True, y=True)
        ax.set_xlabel("class size n_c (base vectors)")
        ax.set_ylabel(f"promotion rate π_c({layer})")
        ax.set_title(f"layer ≥ {layer}")
        ax.legend(loc="lower left")
    return save(figure, context, "F1_elasticity",
                "F1. Promotion by class size (iNaturalist, random order, M = 16): built indexes (points), "
                "simulated 95% range (band), formula with final counts (dashed)")


@register("F2_layers", "Coverage, effective number of classes and size of each layer, by alpha",
          ("M2", "M3"), (MAIN,))
def layers_figure(context: Context) -> list[Path]:
    """F2: coverage (with its ceiling), effective number of classes and layer-size ratio per layer."""
    runs = context.runs(MAIN)
    layers = context.table("layers").where(run=[run.identity for run in runs], fraction=1.0)
    figure, axes = panels(1, 3)
    for ax, column, label in ((axes[0][0], "coverage", "class coverage"),
                              (axes[0][1], "effective_classes", "effective classes / C")):
        for alpha in layers.unique("alpha"):
            summary = over_replicates(layers.where(alpha=alpha), ("layer",), column)
            keys = sorted(summary)
            errorbar(ax, [key[0] for key in keys], [summary[key] for key in keys], alpha_color(alpha),
                     alpha_label(alpha))
        ax.set_xlabel("layer l")
        integer_axis(ax)
        ax.set_ylabel(label)
    ceiling = over_replicates(layers.where(alpha=0.0), ("layer",), "ceiling")
    keys = sorted(ceiling)
    axes[0][0].fill_between([key[0] for key in keys], [ceiling[key][0] for key in keys], 1.05,
                            color=REFERENCE, alpha=0.15, linewidth=0, label="above the ceiling")
    axes[0][0].legend()

    ratio_ax = axes[0][2]
    by_run = layers.split("run")
    for alpha in sorted({run.alpha for run in runs} - {0.0}):
        ratios: dict[int, list[float]] = {}
        for run, reference in pairs(run for run in runs if run.alpha in (0.0, alpha)):
            own, base = by_run.get((run.identity,)), by_run.get((reference.identity,))
            if own is None or base is None:
                continue
            base_sizes = dict(zip(base["layer"].astype(int), base["size"], strict=True))
            for layer, size in zip(own["layer"].astype(int), own["size"], strict=True):
                if layer in base_sizes:
                    ratios.setdefault(int(layer), []).append(float(size / base_sizes[layer]))
        keys_ratio = sorted(ratios)
        errorbar(ratio_ax, keys_ratio, [(*mean_interval(ratios[key]), np.inf) for key in keys_ratio],
                 alpha_color(alpha), alpha_label(alpha))
    ratio_ax.axhspan(0.97, 1.03, color=REFERENCE, alpha=0.15, linewidth=0, label="±3%")
    ratio_ax.axhline(1.0, color=REFERENCE, linewidth=0.8)
    ratio_ax.set_xlabel("layer l")
    integer_axis(ratio_ax)
    ratio_ax.set_ylabel("|L_l| relative to α = 0")
    ratio_ax.legend()
    return save(figure, context, "F2_layers",
                "F2. Layer composition (iNaturalist, random order): coverage up to its ceiling, "
                "effective number of classes, layer sizes")


@register("F3_order", "Realised over intended promotion by class size for each insertion order (policy alone)",
          ("M4",), (POLICY,))
def order_figure(context: Context) -> list[Path]:
    """F3: realised / intended promotion to layer 1 per order, and layer-size ratios to alpha = 0."""
    simulations = context.runs(POLICY, "simulation")
    promotion = _rates(context.table("promotion")).where(run=[run.identity for run in simulations],
                                                         max_neighbors=DEFAULT_MAX_NEIGHBORS)
    policy = context.table("policy").where(run=[run.identity for run in simulations],
                                           max_neighbors=DEFAULT_MAX_NEIGHBORS)
    figure, axes = panels(2, len(ORDERS), width=3.0, height=2.5)
    for column, order in enumerate(ORDERS):
        ax = axes[0][column]
        chosen = promotion.where(order=order, layer=1)
        for alpha in chosen.unique("alpha"):
            pooled: list[tuple[float, float, float, float, float]] = []
            for _, rows in chosen.where(alpha=alpha).split("group").items():
                pooled.append((float(np.exp(rows["log_size"].mean())),
                               *mean_interval(rows["promoted"] / rows["intended"]), np.inf))
            pooled.sort()
            errorbar(ax, [point[0] for point in pooled], [point[1:] for point in pooled],
                     alpha_color(alpha), alpha_label(alpha))
        ax.axhline(1.0, color=REFERENCE, linewidth=0.8)
        log_scale(ax, x=True, y=True)
        ax.set_title(order.replace("_", " "))
        ax.set_xlabel("class size n_c")
        ax.set_ylabel("realised / intended, layer ≥ 1")

        ratio_ax = axes[1][column]
        by_key = {(row_alpha, int(replicate)): (layer_1, layer_2) for row_alpha, replicate, layer_1, layer_2 in zip(
            *(policy.where(order=order)[name] for name in ("alpha", "replicate", "layer_1", "layer_2")), strict=True)}
        alphas = sorted({key[0] for key in by_key})
        for position, layer in enumerate((1, 2)):
            points: list[tuple[float, float, float, float]] = []
            for alpha in alphas:
                ratios = [by_key[(alpha, replicate)][layer - 1] / by_key[(0.0, replicate)][layer - 1]
                          for (other, replicate) in by_key if other == alpha and (0.0, replicate) in by_key
                          and by_key[(0.0, replicate)][layer - 1] > 0]
                points.append((*mean_interval(ratios), np.inf))
            errorbar(ratio_ax, alphas, points, CATEGORICAL[position], f"layer {layer}")
        ratio_ax.axhline(1.0, color=REFERENCE, linewidth=0.8)
        ratio_ax.set_xlabel("α")
        ratio_ax.set_ylabel("|L_l| relative to α = 0")
        ratio_ax.legend()
    axes[0][0].legend()
    return save(figure, context, "F3_order",
                "F3. Insertion order and the online counts (policy alone, iNaturalist labels, M = 16)")


@register("F5_graph", "Layer-0 in-degree, orphan and unreachable fractions by class size", ("M6",), (MAIN,))
def graph_figure(context: Context) -> list[Path]:
    """F5: bars of layer-0 graph statistics per size range and alpha."""
    graph = context.table("graph").where(run=[run.identity for run in context.runs(MAIN)], fraction=1.0)
    ranges, position = range_positions(graph.unique("group"))
    alphas = graph.unique("alpha")
    width = 0.8 / len(alphas)
    figure, axes = panels(1, 3, width=3.4)
    for ax, column, label in ((axes[0][0], "in_degree", "mean in-degree"),
                              (axes[0][1], "orphans", "orphan fraction"),
                              (axes[0][2], "unreachable", "unreachable fraction")):
        for index, alpha in enumerate(alphas):
            summary = over_replicates(graph.where(alpha=alpha, group=ranges), ("group",), column)
            xs = np.array([position[key[0]] for key in summary], dtype=float64) + (index - (len(alphas) - 1) / 2) * width
            means = np.array([value[0] for value in summary.values()])
            ax.bar(xs, means, width=width * 0.9, color=alpha_color(alpha), label=alpha_label(alpha))
        categorical_axis(ax, ranges, "class size range")
        ax.set_ylabel(label)
    axes[0][0].legend()
    return save(figure, context, "F5_graph", "F5. Layer-0 graph by class size (iNaturalist, random order)")
