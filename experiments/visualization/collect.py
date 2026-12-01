"""Reduz as runs salvas a poucos números por dataset e por razão.

Nada aqui desenha. Se faltar uma run (ou o dataset inteiro), o resultado
vira ``None`` em vez de gerar erro, e quem desenha mostra um espaço vazio.
"""

from dataclasses import dataclass, field
from pathlib import Path

from src.core.types import ClassGroup
from src.evaluation.comparison import Selection, recall_at_cost, shared_costs

from experiments.aggregate import pool_records, seed_gains
from experiments.run import variant_name
from experiments.stats import wilcoxon_p
from experiments.storage import RunRecord, load_run, run_path
from experiments.visualization.stats import (GainSummary, build_ratio_summary,
                                             gain_summary, overhead_summary)

# Recall that defines "the same quality" when comparing the search cost.
SEARCH_TARGET = 0.95
GROUPS: tuple[Selection, ...] = (
    None, ClassGroup.FEW, ClassGroup.MEDIUM, ClassGroup.MANY)


@dataclass(frozen=True)
class DatasetConfig:
    """A dataset slot in the figures, filled or not.

    Attributes
    ----------
    experiment : str
        Folder name inside ``experiments/`` (also the folder in ``results/``).
    label : str
        Name shown in the figures.
    ratios : tuple[float | None, ...]
        Ratios this dataset is expected to have; ``None`` is the natural one.
    params : dict[str, object]
        ``--set`` parameters that identify the variant.
    """

    experiment: str
    label: str
    ratios: tuple[float | None, ...]
    params: dict[str, object] = field(  # type: ignore[no-untyped-def]
        default_factory=dict)


@dataclass(frozen=True)
class RatioResult:
    """Everything the figures need about one dataset at one ratio.

    Attributes
    ----------
    ratio : float | None
        Imbalance ratio.
    seeds : int
        How many seeds were found.
    gains : dict[Selection, GainSummary | None]
        Gain of the challenger in pp, overall and per class group.
    p_few : float | None
        Wilcoxon p-value of the gain on the rarest third.
    search_overhead : GainSummary | None
        Extra distances per query to reach ``SEARCH_TARGET``, in %.
    build_overhead : GainSummary
        Extra distances to build the index, in %.
    gap_baseline, gap_challenger : float | None
        Recall of the most frequent third minus the rarest, in pp, at the
        cheapest cost both algorithms cover (where gaps are largest).
    """

    ratio: float | None
    seeds: int
    gains: dict[Selection, GainSummary | None]
    p_few: float | None
    search_overhead: GainSummary | None
    build_overhead: GainSummary
    gap_baseline: float | None
    gap_challenger: float | None


@dataclass(frozen=True)
class DatasetResults:
    """Results of one dataset; ``results[ratio]`` is ``None`` when not run."""

    config: DatasetConfig
    results: dict[float | None, RatioResult | None]

    @property
    def has_data(self) -> bool:
        return any(result is not None for result in self.results.values())


def collect_all(configs: list[DatasetConfig], seeds: list[int],
                results_dir: Path = Path("results")) -> list[DatasetResults]:
    """Collect every configured dataset, whether it has runs or not."""
    return [collect_dataset(config, seeds, results_dir) for config in configs]


def collect_dataset(config: DatasetConfig, seeds: list[int],
                    results_dir: Path = Path("results")) -> DatasetResults:
    """Collect one dataset. Ratios without usable runs map to ``None``."""
    raw = results_dir / config.experiment / variant_name(config.params) / "raw"
    results = {ratio: _collect_ratio(_load_existing(raw, ratio, seeds), ratio)
               for ratio in config.ratios}
    return DatasetResults(config, results)


def _load_existing(raw: Path, ratio: float | None, seeds: list[int]) -> list[RunRecord]:
    records: list[RunRecord] = []
    for seed in seeds:
        path = run_path(raw, ratio, seed)
        if not path.exists():
            continue
        try:
            records.append(load_run(path))
        except (ValueError, KeyError, OSError):
            continue  # unfinished or corrupted file: treat as not run
    return records


def _collect_ratio(records: list[RunRecord], ratio: float | None) -> RatioResult | None:
    if not records:
        return None
    # With a balanced base the thirds of classes are arbitrary: only overall.
    balanced = ratio == 1.0
    try:
        gains = {group: (gain_summary(records, group)
                         if group is None or not balanced else None)
                 for group in GROUPS}
        few_gains = [] if balanced else seed_gains(records, ClassGroup.FEW)
        gap_baseline, gap_challenger = (
            None, None) if balanced else _gaps(records)
        return RatioResult(
            ratio, len(records), gains,
            wilcoxon_p(few_gains) if few_gains else None,
            overhead_summary(records, SEARCH_TARGET),
            build_ratio_summary(records),
            gap_baseline, gap_challenger)
    except ValueError:  # curves that do not overlap in cost, etc.
        return None


def _gaps(records: list[RunRecord]) -> tuple[float | None, float | None]:
    baseline, challenger = pool_records(records)[:2]
    cost = shared_costs(baseline, challenger)[0]

    def gap(result) -> float | None:  # type: ignore[no-untyped-def]

        many = recall_at_cost(result.curve, cost,  # type: ignore[no-untyped-def]
                              ClassGroup.MANY)
        few = recall_at_cost(result.curve,  # type: ignore[no-untyped-def]
                             cost, ClassGroup.FEW)
        return None if many is None or few is None else 100.0 * (many - few)

    return gap(baseline), gap(challenger)
