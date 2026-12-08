"""Figures of the search: entry node, quality against cost, embedding against index (F4, F6, F9)."""

# Matplotlib's annotations leave parts of the ``Axes`` methods unknown; that
# rule alone is relaxed in the figure modules, the only boundary with it.
# pyright: reportUnknownMemberType=false

from pathlib import Path

from src.analysis.aggregation import ALL, MACRO, MICRO
from src.analysis.analyses import Context, register
from src.analysis.figures._plot import (CONTROLS, REFERENCE, TEXT, alpha_color, alpha_label, categorical_axis,
                                        errorbar, log_scale, over_replicates, panels, populated, range_positions, save)
from src.protocol.constants import CONFIRMATORY_EF, CONFIRMATORY_K

MAIN = "main_inaturalist"


@register("F4_entry", "Rank and class of the layer-0 entry node by class size", ("M5", "C1"), (MAIN,))
def entry_figure(context: Context) -> list[Path]:
    """F4: median log entry rank, same-class entry and entry in the top-100, per size range and alpha (macro)."""
    entry = populated(context.table("entry").where(run=[run.identity for run in context.runs(MAIN)], fraction=1.0,
                                                   beta=MACRO))
    ranges, position = range_positions(entry.unique("group"))
    entry = entry.where(group=ranges)
    alphas = entry.unique("alpha")
    figure, axes = panels(1, 3, width=3.4)
    for ax, column, label in ((axes[0][0], "median_log_rank", "median log10 entry rank"),
                              (axes[0][1], "same_class", "entry of the query's class"),
                              (axes[0][2], "in_top", "entry in the exact top-100")):
        for index, alpha in enumerate(alphas):
            summary = over_replicates(entry.where(alpha=alpha), ("group",), column)
            keys = sorted(summary, key=lambda key: position[key[0]])
            errorbar(ax, [position[key[0]] for key in keys], [summary[key] for key in keys], alpha_color(alpha),
                     alpha_label(alpha), offset=(index - (len(alphas) - 1) / 2) * 0.08)
        categorical_axis(ax, ranges, "class size range")
        ax.set_ylabel(label)
    axes[0][0].axhline(0.0, color=TEXT, linestyle="--", linewidth=1.0, label="best entry (rank 1)")
    geometry = over_replicates(entry.where(alpha=0.0), ("group",), "nearest_same_class")
    keys = sorted(geometry, key=lambda key: position[key[0]])
    axes[0][1].plot([position[key[0]] for key in keys], [geometry[key][0] for key in keys], color=REFERENCE,
                    linestyle="--", linewidth=1.0, label="exact nearest neighbour")
    axes[0][0].legend()
    axes[0][1].legend()
    return save(figure, context, "F4_entry",
                "F4. Layer-0 entry node by class size (iNaturalist, macro over classes; faded: < 30 queries)")


@register("F6_quality_cost", "Recall against distance computations, with the two hierarchy controls",
          ("E0", "E1", "E2"), (MAIN,))
def quality_cost_figure(context: Context) -> list[Path]:
    """F6: recall@1 and recall@10 against mean distance computations, per aggregate, alpha and control."""
    runs = context.runs(MAIN)
    quality = populated(context.table("quality").where(run=[run.identity for run in runs], fraction=1.0))
    ranges, _ = range_positions(quality.unique("group"))
    chosen_ranges = [ranges[0], ranges[len(ranges) // 2], ranges[-1]] if ranges else []
    columns = [("micro", ALL, MICRO), ("macro", ALL, MACRO)]
    columns += [(f"classes of {name} (macro)", name, MACRO) for name in chosen_ranges]
    figure, axes = panels(2, len(columns), width=2.8, height=2.5)
    for row, k in enumerate((1, CONFIRMATORY_K)):
        for column, (title, group, beta) in enumerate(columns):
            ax = axes[row][column]
            curves = quality.where(k=k, group=group, beta=beta)
            lines = [(alpha_label(alpha), alpha_color(alpha), "-", curves.where(alpha=alpha, search="search"))
                     for alpha in curves.unique("alpha")]
            for search, (label, color, style) in CONTROLS.items():
                lines.append((label, color, style, curves.where(alpha=0.0, search=search)))
            for label, color, style, rows in lines:
                if not len(rows):
                    continue
                by_ef = sorted(rows.split("ef").items())
                cost = [float(group_rows["cost"].mean()) for _, group_rows in by_ef]
                recall = [float(group_rows["recall"].mean()) for _, group_rows in by_ef]
                ax.plot(cost, recall, color=color, linestyle=style, marker="o" if style == "-" else None,
                        markersize=2.5, label=label)
            log_scale(ax)
            ax.set_title(title)
            ax.set_xlabel("distance computations per query")
            ax.set_ylabel(f"recall@{k}")
    axes[0][0].legend()
    return save(figure, context, "F6_quality_cost",
                "F6. Quality against cost (iNaturalist; mean over replicates): the band between the controls "
                "is what any layer policy could gain")


@register("F9_embedding", "Same-class and other-class recall against the embedding ceiling", ("E1", "E3"), (MAIN,))
def embedding_figure(context: Context) -> list[Path]:
    """F9: embedding ceiling, same-class recall and other-class recall@10 at the confirmatory ef by size range (macro)."""
    runs = [run.identity for run in context.runs(MAIN)]
    quality = populated(context.table("quality").where(run=runs, fraction=1.0, search="search", k=CONFIRMATORY_K,
                                                       ef=CONFIRMATORY_EF, beta=MACRO))
    ceiling = context.table("entry").where(run=runs, fraction=1.0, beta=MACRO, alpha=0.0)
    ranges, position = range_positions(quality.unique("group"))
    quality = quality.where(group=ranges)
    figure, axes = panels(1, 2, width=3.6)
    for ax, column, label in ((axes[0][0], "same_class_recall", "same-class recall@10"),
                              (axes[0][1], "other_class_recall", "other-class recall@10")):
        alphas = quality.unique("alpha")
        for index, alpha in enumerate(alphas):
            summary = over_replicates(quality.where(alpha=alpha), ("group",), column)
            keys = sorted(summary, key=lambda key: position[key[0]])
            errorbar(ax, [position[key[0]] for key in keys], [summary[key] for key in keys], alpha_color(alpha),
                     alpha_label(alpha), offset=(index - (len(alphas) - 1) / 2) * 0.08)
        categorical_axis(ax, ranges, "class size range")
        ax.set_ylabel(label)
    purity = over_replicates(ceiling.where(group=ranges), ("group",), f"purity_{CONFIRMATORY_K}")
    keys = sorted(purity, key=lambda key: position[key[0]])
    axes[0][0].plot([position[key[0]] for key in keys], [purity[key][0] for key in keys], color=REFERENCE,
                    linestyle="--", linewidth=1.0, label="embedding ceiling (purity@10)")
    axes[0][0].legend()
    return save(figure, context, "F9_embedding",
                f"F9. Embedding against index (iNaturalist, ef = {CONFIRMATORY_EF}, macro): "
                "same-class gains should not cost other-class recall")
