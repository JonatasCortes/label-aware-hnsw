"""Text reports: the confirmatory tests with the manipulation check, and every experiment's paired effects.

``confirmatory.md`` holds the single table of PLANNING.md §8 (C1-C4:
estimate, interval, adjusted p-value, decision, margin), the power of the
design at the observed spread (§9.6), the manipulation check M1 (§4.3) and
the descriptive per-class analyses (§9.7). ``experiments.md`` reports, for
every complete experiment, the paired effects of each ``alpha`` against
``alpha = 0`` with intervals and their practical relevance; it never states
significance for exploratory results.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.analysis.aggregation import ALL, MACRO, MICRO, TAIL
from src.analysis.analyses import Context, register
from src.analysis.contrasts import difference, matched_cost, per_class
from src.analysis.load import ConditionData, RunRecord, pairs, read_condition, read_promoted, read_top_layers
from src.analysis.statistics import (Paired, class_bootstrap, detectable_effect, equivalence, holm,
                                     non_inferiority, paired, relevance, significance_threshold, superiority,
                                     weighted_slope)
from src.analysis.structure import inside_band, promoted_per_class
from src.analysis.tables import Table
from src.protocol.constants import (CONFIRMATORY, CONFIRMATORY_EF, CONFIRMATORY_K, COST_MARGIN,
                                    DEFAULT_MAX_NEIGHBORS, FAMILY_LEVEL, RECALL_MARGIN)

MAIN = "main_inaturalist"
POLICY = "order_policy"
_POINTS = 100.0
_UNDERPOWERED_SD = 0.0045


@dataclass(frozen=True)
class Test:
    """One confirmatory test.

    Attributes
    ----------
    name : str
        ``"C1"`` to ``"C4"``.
    quantity : str
        What is compared.
    differences : Table
        One paired difference per replicate (``difference`` column).
    summary : Paired
        Summary over replicates.
    p_value : float
        Unadjusted one-sided p-value.
    passed : str
        Decision wording when significant after Holm.
    failed : str
        Decision wording otherwise.
    show : Callable[[float], str]
        Formats a value in the test's unit.
    margin : str
        Margin of the test, in words.
    """

    name: str
    quantity: str
    differences: Table
    summary: Paired
    p_value: float
    passed: str
    failed: str
    show: Callable[[float], str]
    margin: str


def _points(value: float) -> str:
    return f"{value * _POINTS:+.2f} pt"


def _percent(log_ratio: float) -> str:
    return f"{(math.exp(log_ratio) - 1) * 100:+.2f}%"


def _log_rank(value: float) -> str:
    return f"{value:+.3f}"


def confirmatory_pairs(context: Context) -> list[tuple[RunRecord, RunRecord]]:
    """The ``alpha = 1`` against ``alpha = 0`` pairs of the main experiment."""
    return pairs(run for run in context.runs(MAIN) if run.alpha in (0.0, 1.0))


def confirmatory_tests(context: Context) -> list[Test]:
    """Compute C1-C4 (PLANNING.md §4.3, §9.3) on the main experiment."""
    chosen = confirmatory_pairs(context)
    quality = context.table("quality")
    c1 = difference(context.table("entry"), chosen, "median_log_rank", fraction=1.0, group=TAIL, beta=MACRO)
    c2 = matched_cost(quality, chosen, fraction=1.0, k=CONFIRMATORY_K, ef_ref=CONFIRMATORY_EF, group=TAIL,
                      beta=MACRO)
    c3 = matched_cost(quality, chosen, fraction=1.0, k=CONFIRMATORY_K, ef_ref=CONFIRMATORY_EF, group=ALL,
                      beta=MICRO)
    c4 = difference(context.table("builds"), chosen, "distance_computations", log_ratio=True)
    summaries = [paired(table["difference"]) for table in (c1, c2, c3, c4)]
    return [
        Test("C1", "median log10 rank of the entry node, tail, macro", c1, summaries[0],
             superiority(summaries[0], greater=False), "rank decreases", "no decrease shown", _log_rank, "superiority"),
        Test("C2", f"recall@{CONFIRMATORY_K} at the cost of α = 0 with ef = {CONFIRMATORY_EF}, tail, macro", c2,
             summaries[1], superiority(summaries[1]), "recall increases", "no increase shown", _points, "superiority"),
        Test("C3", f"recall@{CONFIRMATORY_K} at the same cost, all queries, micro", c3, summaries[2],
             non_inferiority(summaries[2], RECALL_MARGIN), "non-inferior", "non-inferiority not shown", _points,
             f"non-inferiority, -{RECALL_MARGIN * _POINTS:g} pt"),
        Test("C4", "build distance computations (ratio)", c4, summaries[3],
             equivalence(summaries[3], COST_MARGIN), "equivalent", "equivalence not shown", _percent,
             f"equivalence, ±{COST_MARGIN * 100:g}%"),
    ]


@register("confirmatory", "Confirmatory tests C1-C4 with Holm's correction, power and the manipulation check",
          ("C1", "C2", "C3", "C4", "M1"), (MAIN, POLICY))
def confirmatory_report(context: Context) -> list[Path]:
    """Write ``reports/confirmatory.md``."""
    tests = confirmatory_tests(context)
    adjusted, significant = holm(np.array([test.p_value for test in tests]), FAMILY_LEVEL)
    lines = ["# Confirmatory tests", "",
             f"Main experiment (iNaturalist, random order, M = {DEFAULT_MAX_NEIGHBORS}), α = 1 against α = 0, "
             f"paired by replicate. Holm's procedure over {', '.join(CONFIRMATORY)} at family level {FAMILY_LEVEL}.",
             "", "| Test | Quantity | B | Estimate | 95% CI | p | Holm p | Decision | Test and margin |",
             "|---|---|---|---|---|---|---|---|---|"]
    for test, adjusted_p, passed in zip(tests, adjusted, significant, strict=True):
        summary = test.summary
        lines.append(f"| {test.name} | {test.quantity} | {summary.count} | {test.show(summary.mean)} | "
                     f"[{test.show(summary.low)}, {test.show(summary.high)}] | {test.p_value:.4f} | "
                     f"{adjusted_p:.4f} | {test.passed if passed else test.failed} | {test.margin} |")
    for test in tests:
        missing = len(test.differences) - test.summary.count
        if missing:
            lines.append(f"\n{test.name}: {missing} of {len(test.differences)} replicates have no value (the "
                         "reference cost lies outside the curve of α = 1, which is never extrapolated).")
    lines += ["", "## Practical relevance (PLANNING.md §9.5)", ""]
    for test, margin in ((tests[1], RECALL_MARGIN), (tests[2], RECALL_MARGIN), (tests[3], math.log(1 + COST_MARGIN))):
        summary = test.summary
        lines.append(f"- {test.name}: {relevance(summary.low, summary.high, margin)} "
                     f"(d_z = {summary.effect:.2f}, α = 1 better in {summary.positive:.0%} of replicates).")
    lines += ["", "## Power at the observed spread (PLANNING.md §9.6)", "",
              "| Test | s_D | Significance threshold | Effect detected with 80% power |", "|---|---|---|---|"]
    strictest = FAMILY_LEVEL / len(tests)
    for test in tests[1:3]:
        summary = test.summary
        if summary.count < 2:
            continue
        threshold = significance_threshold(summary.sd, summary.count, strictest)
        detectable = detectable_effect(summary.sd, summary.count, strictest)
        lines.append(f"| {test.name} | {summary.sd * _POINTS:.2f} pt | {threshold * _POINTS:.2f} pt | "
                     f"{detectable * _POINTS:.2f} pt |")
        if summary.sd > _UNDERPOWERED_SD:
            lines.append(f"\n{test.name}: s_D exceeds 0.45 points, so the design is underpowered for the "
                         "0.5-point margin; a null result is not evidence of no effect.\n")
    lines += ["", *_manipulation_check(context), "", *_per_class(context)]
    path = context.output("reports", "confirmatory", "md")
    path.write_text("\n".join(lines) + "\n")
    return [path]


def _manipulation_check(context: Context) -> list[str]:
    """M1: elasticity against -alpha, and agreement of built layers with the simulated ones."""
    builds = context.runs(MAIN)
    simulations = [run for run in context.runs(POLICY, "simulation")
                   if run.order == "random" and run.max_neighbors == DEFAULT_MAX_NEIGHBORS]
    policy = context.table("policy")
    lines = ["## Manipulation check M1 (not part of the family)", "",
             "| α | Elasticity, built (mean [CI]) | Elasticity, simulated | Within ±0.05 of -α | "
             "Classes equal to the same-stream simulation | Classes inside the 95% range of the other simulations |",
             "|---|---|---|---|---|---|"]
    agreement = _agreement(context, builds, simulations)
    for alpha in sorted({run.alpha for run in builds}):
        built = paired(policy.where(run=[run.identity for run in builds if run.alpha == alpha])["elasticity_1"])
        simulated = paired(policy.where(run=[run.identity for run in simulations if run.alpha == alpha])["elasticity_1"])
        within = abs(built.mean + alpha) <= 0.05
        equal, inside = agreement.get(alpha, (math.nan, math.nan))
        lines.append(f"| {alpha:g} | {built.mean:+.3f} [{built.low:+.3f}, {built.high:+.3f}] | {simulated.mean:+.3f} | "
                     f"{'yes' if within else 'no'} | {equal:.1%} | {inside:.1%} |")
    lines += ["", "Elasticity is fitted on classes with at least 32 vectors, pooled in bins of 0.25 in ln n_c. "
              "A build and the simulation with the same streams draw the same layers, so the first agreement "
              "column must be 100%; the second compares each build with the simulations of the other replicates "
              "(central 95% of their per-class counts, so with few simulations it is below 95% by construction)."]
    return lines


def _agreement(context: Context, builds: tuple[RunRecord, ...], simulations: list[RunRecord]) -> dict[float, tuple[float, float]]:
    """Mean over builds, per alpha, of the two agreement fractions for layer >= 1.

    Simulations are compared only with builds of the same materialised
    condition: where the data stream draws the data, each replicate has its
    own condition and the band of the other replicates is undefined.
    """
    catalogue = context.catalogue
    by_key: dict[tuple[str, float], dict[int, RunRecord]] = {}
    for run in simulations:
        by_key.setdefault((run.condition, run.alpha), {})[run.replicate] = run
    conditions: dict[str, ConditionData] = {}
    results: dict[float, list[tuple[float, float]]] = {}
    for build in builds:
        replicas = by_key.get((build.condition, build.alpha), {})
        if build.replicate not in replicas:
            continue
        if build.condition not in conditions:
            conditions[build.condition] = read_condition(catalogue, build.condition, context.settings.data_dir)
        node_ids, top_layers = read_top_layers(catalogue, build)
        classes, _, promoted = promoted_per_class(conditions[build.condition].labels[node_ids], top_layers, 1)
        simulated = {replicate: read_promoted(catalogue, run) for replicate, run in replicas.items()}
        same_classes, same = simulated[build.replicate]
        if not np.array_equal(same_classes, classes):
            continue
        others = [counts[:, 0] for replicate, (_, counts) in simulated.items() if replicate != build.replicate]
        band = inside_band(promoted[:, 0], np.vstack(others)) if len(others) >= 2 else math.nan
        results.setdefault(build.alpha, []).append((float((same[:, 0] == promoted[:, 0]).mean()), band))
    return {alpha: (float(np.mean([value[0] for value in values])), _mean_defined([value[1] for value in values]))
            for alpha, values in results.items()}


def _mean_defined(values: list[float]) -> float:
    defined = [value for value in values if math.isfinite(value)]
    return float(np.mean(defined)) if defined else math.nan


def _per_class(context: Context) -> list[str]:
    """Slope of per-class differences against log class size, and the class bootstrap (descriptive, §9.7)."""
    chosen = confirmatory_pairs(context)
    differences, _, sizes = per_class(context.table("classes"), chosen, "recall_10")
    if not len(chosen) or differences.size == 0:
        return []
    log_sizes = np.log(sizes)
    slopes = paired(np.array([weighted_slope(log_sizes, row, np.ones_like(row)) for row in differences]))
    low, high = class_bootstrap(differences, np.ones(differences.shape[1]))
    return ["## Per-class analyses (descriptive, PLANNING.md §9.7)", "",
            f"- Slope of the per-class change in recall@{CONFIRMATORY_K} at ef = {CONFIRMATORY_EF} against ln n_c, "
            f"per build, then over builds: {slopes.mean * _POINTS:+.3f} pt per unit of ln n_c "
            f"[{slopes.low * _POINTS:+.3f}, {slopes.high * _POINTS:+.3f}] (negative: rarer classes gain more).",
            f"- Macro change at equal ef when classes are resampled (bootstrap over classes): "
            f"[{low * _POINTS:+.2f}, {high * _POINTS:+.2f}] pt. Describes heterogeneity across classes; "
            "never used for decisions."]


@register("experiments", "Paired effects of every complete experiment, with intervals and relevance",
          ("E0", "E1", "E2", "E3", "E4", "E5", "M2", "M4"), ())
def experiments_report(context: Context) -> list[Path]:
    """Write ``reports/experiments.md``: one section per experiment."""
    lines = ["# Experiments", "", "Paired differences against α = 0 of the same replicate: mean [95% CI] over "
             "replicates. Exploratory: no p-values; relevance against 0.5 points of recall and 3% of cost.", ""]
    for name, experiment in context.catalogue.experiments.items():
        lines += [f"## {name}", "", experiment.question, ""]
        missing = context.catalogue.missing([name])
        if missing:
            lines += [f"Incomplete: {len(missing)} of {len(experiment.runs)} runs missing.", ""]
            continue
        lines += _simulation_section(context, name) if experiment.kind == "simulation" else \
            _index_section(context, name, experiment.fractions)
        lines.append("")
    path = context.output("reports", "experiments", "md")
    path.write_text("\n".join(lines) + "\n")
    return [path]


def _cell(summary: Paired, show: Callable[[float], str]) -> str:
    return f"{show(summary.mean)} [{show(summary.low)}, {show(summary.high)}]"


def _index_section(context: Context, name: str, fractions: tuple[float, ...]) -> list[str]:
    quality, entry, builds = context.table("quality"), context.table("entry"), context.table("builds")
    lines = ["| Condition | Order | M | Fraction | α | B | Δ recall@10 tail macro | relevance | "
             "Δ recall@10 micro | Δ recall@1 tail macro (ef_ref 1) | Δ median log rank, tail | Build cost |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    all_pairs = pairs(context.runs(name))
    groups: dict[tuple[str, str, int, float], list[tuple[RunRecord, RunRecord]]] = {}
    for pair in all_pairs:
        run = pair[0]
        groups.setdefault((run.label, run.order, run.max_neighbors, run.alpha), []).append(pair)
    for (label, order, max_neighbors, alpha), chosen in groups.items():
        for fraction in fractions:
            tail = paired(matched_cost(quality, chosen, fraction=fraction, k=CONFIRMATORY_K, ef_ref=CONFIRMATORY_EF,
                                       group=TAIL, beta=MACRO)["difference"])
            micro = paired(matched_cost(quality, chosen, fraction=fraction, k=CONFIRMATORY_K, ef_ref=CONFIRMATORY_EF,
                                        group=ALL, beta=MICRO)["difference"])
            low_budget = paired(matched_cost(quality, chosen, fraction=fraction, k=1, ef_ref=1, group=TAIL,
                                             beta=MACRO)["difference"])
            rank = paired(difference(entry, chosen, "median_log_rank", fraction=fraction, group=TAIL,
                                     beta=MACRO)["difference"])
            cost = paired(difference(builds, chosen, "distance_computations", log_ratio=True)["difference"])
            lines.append(f"| {label} | {order} | {max_neighbors} | {fraction:g} | {alpha:g} | {tail.count} | "
                         f"{_cell(tail, _points)} | {relevance(tail.low, tail.high, RECALL_MARGIN)} | "
                         f"{_cell(micro, _points)} | {_cell(low_budget, _points)} | {_cell(rank, _log_rank)} | "
                         f"{_cell(cost, _percent)} |")
    return lines


def _simulation_section(context: Context, name: str) -> list[str]:
    policy = context.table("policy")
    runs = context.runs(name, "simulation")
    by_run = {run.identity: run for run in runs}
    rows = policy.where(run=list(by_run))
    lines = ["| Order | M | α | B | Layer 1 size vs α = 0 | Layer 2 size vs α = 0 | Elasticity, layer 1 |",
             "|---|---|---|---|---|---|---|"]
    by_key = {by_run[identity].pair_key + (by_run[identity].alpha,): (layer_1, layer_2, slope)
              for identity, layer_1, layer_2, slope in zip(rows["run"], rows["layer_1"], rows["layer_2"],
                                                           rows["elasticity_1"], strict=True)}
    for order in sorted({run.order for run in runs}):
        for max_neighbors in sorted({run.max_neighbors for run in runs}):
            for alpha in sorted({run.alpha for run in runs}):
                chosen = [run for run in runs if (run.order, run.max_neighbors, run.alpha) == (order, max_neighbors, alpha)]
                ratios = [[by_key[run.pair_key + (alpha,)][layer] / by_key[run.pair_key + (0.0,)][layer]
                           for run in chosen if by_key.get(run.pair_key + (0.0,), (0, 0))[layer] > 0
                           and by_key[run.pair_key + (alpha,)][layer] > 0]
                          for layer in (0, 1)]
                slope = paired(np.array([by_key[run.pair_key + (alpha,)][2] for run in chosen]))
                first, second = (paired(np.log(np.array(values))) for values in ratios)
                lines.append(f"| {order} | {max_neighbors} | {alpha:g} | {len(chosen)} | {_cell(first, _percent)} | "
                             f"{_cell(second, _percent)} | {slope.mean:+.3f} [{slope.low:+.3f}, {slope.high:+.3f}] |")
    return lines
