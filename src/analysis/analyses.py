"""The analyses (figures and reports), what each needs, and running them.

An analysis is registered with the experiments it **requires** (it is
skipped, naming the missing jobs, until all their runs are complete) and the
experiments it **uses** when they are complete (a panel per experiment, for
instance). It draws only from the derived tables, so it never builds an
index and can be redrawn at any time.
"""

import logging
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from src.analysis.load import Catalogue, RunRecord
from src.analysis.tables import Table, Tables

_LOGGER = logging.getLogger(__name__)
_SHOWN_MISSING = 5


@dataclass(frozen=True)
class Settings:
    """Where results are and how figures are written.

    Attributes
    ----------
    results_dir : Path
        Results root: ``plan.json``, ``conditions/``, ``jobs/``; the
        analysis writes ``derived/``, ``figures/`` and ``reports/``.
    data_dir : Path
        Prepared datasets, for labels.
    image_format : str
        ``"png"`` or ``"svg"``.
    """

    results_dir: Path
    data_dir: Path
    image_format: str = "png"


class Context:
    """What an analysis draws from: the plan, the derived tables, and where to write.

    Parameters
    ----------
    settings : Settings
        Folders and format.
    catalogue : Catalogue
        The plan and the state of its runs.
    """

    def __init__(self, settings: Settings, catalogue: Catalogue) -> None:
        self.settings = settings
        self.catalogue = catalogue
        self.tables = Tables(catalogue, settings.data_dir)

    def table(self, name: str) -> Table:
        """A derived table (brought up to date on first use)."""
        return self.tables[name]

    def runs(self, experiment: str, kind: str = "build") -> tuple[RunRecord, ...]:
        """Runs of an experiment of one kind."""
        return tuple(run for run in self.catalogue.runs_of(experiment) if run.kind == kind)

    def complete(self, experiment: str) -> bool:
        """Whether every run of a planned experiment is complete."""
        return experiment in self.catalogue.experiments and not self.catalogue.missing([experiment])

    def output(self, folder: str, name: str, suffix: str) -> Path:
        """Path of an output file, creating its folder."""
        directory = self.settings.results_dir / folder
        directory.mkdir(parents=True, exist_ok=True)
        return directory / f"{name}.{suffix}"


@dataclass(frozen=True)
class Analysis:
    """A figure or report.

    Attributes
    ----------
    name : str
        Identifier and output file name, such as ``"F4_entry"``.
    title : str
        What it shows, in one line.
    hypotheses : tuple[str, ...]
        Hypotheses it addresses.
    requires : tuple[str, ...]
        Experiments whose runs must all be complete.
    uses : tuple[str, ...]
        Experiments drawn when complete.
    produce : Callable[[Context], list[Path]]
        Writes the outputs and returns their paths.
    """

    name: str
    title: str
    hypotheses: tuple[str, ...]
    requires: tuple[str, ...]
    uses: tuple[str, ...]
    produce: Callable[[Context], list[Path]]


_REGISTRY: dict[str, Analysis] = {}


def register(name: str, title: str, hypotheses: tuple[str, ...], requires: tuple[str, ...],
             uses: tuple[str, ...] = ()) -> Callable[[Callable[[Context], list[Path]]], Callable[[Context], list[Path]]]:
    """Register the decorated function as an analysis."""
    def decorate(produce: Callable[[Context], list[Path]]) -> Callable[[Context], list[Path]]:
        if name in _REGISTRY:
            raise ValueError(f"analysis {name!r} is registered twice.")
        _REGISTRY[name] = Analysis(name, title, hypotheses, requires, uses, produce)
        return produce
    return decorate


def all_analyses() -> tuple[Analysis, ...]:
    """Every registered analysis, by name."""
    import src.analysis.figures  # noqa: F401  # pyright: ignore[reportUnusedImport]
    import src.analysis.reports  # noqa: F401  # pyright: ignore[reportUnusedImport]

    return tuple(_REGISTRY[name] for name in sorted(_REGISTRY))


@dataclass(frozen=True)
class AnalysisStatus:
    """Whether an analysis can be produced.

    Attributes
    ----------
    analysis : Analysis
        The analysis.
    missing : tuple[RunRecord, ...]
        Incomplete runs of its required experiments.
    unknown : tuple[str, ...]
        Required experiments absent from the plan.
    """

    analysis: Analysis
    missing: tuple[RunRecord, ...]
    unknown: tuple[str, ...]

    @property
    def ready(self) -> bool:
        """Whether every required run is complete."""
        return not self.missing and not self.unknown


def list_analyses(settings: Settings) -> list[AnalysisStatus]:
    """Return every analysis with the runs it still misses."""
    catalogue = Catalogue.read(settings.results_dir)
    return [_status(catalogue, analysis) for analysis in all_analyses()]


def _status(catalogue: Catalogue, analysis: Analysis) -> AnalysisStatus:
    unknown = tuple(name for name in analysis.requires if name not in catalogue.experiments)
    known = [name for name in analysis.requires if name in catalogue.experiments]
    return AnalysisStatus(analysis, catalogue.missing(known), unknown)


def run_analyses(settings: Settings, names: tuple[str, ...] = ()) -> int:
    """Produce the named analyses (all when empty) whose data are complete.

    Parameters
    ----------
    settings : Settings
        Folders and format.
    names : tuple[str, ...]
        Analyses to produce; empty means every one whose data are complete.

    Returns
    -------
    int
        Number of analyses that failed, plus named analyses that were
        skipped for incomplete data.

    Raises
    ------
    KeyError
        When a name is not a registered analysis.
    """
    known = {analysis.name: analysis for analysis in all_analyses()}
    unknown = sorted(set(names) - set(known))
    if unknown:
        raise KeyError(f"unknown analyses: {', '.join(unknown)}.")
    catalogue = Catalogue.read(settings.results_dir)
    context = Context(settings, catalogue)
    problems = 0
    for name in names or tuple(known):
        state = _status(catalogue, known[name])
        if not state.ready:
            _LOGGER.info("skipping %s: %s", name, _describe_missing(state))
            problems += bool(names)
            continue
        try:
            for path in known[name].produce(context):
                _LOGGER.info("%s: wrote %s", name, path)
        except Exception:
            _LOGGER.error("%s failed:\n%s", name, traceback.format_exc())
            problems += 1
    return problems


def _describe_missing(state: AnalysisStatus) -> str:
    if state.unknown:
        return f"experiments not in the plan: {', '.join(state.unknown)}"
    shown = ", ".join(run.identity for run in state.missing[:_SHOWN_MISSING])
    more = len(state.missing) - _SHOWN_MISSING
    return f"{len(state.missing)} runs incomplete ({shown}{f' and {more} more' if more > 0 else ''})"
