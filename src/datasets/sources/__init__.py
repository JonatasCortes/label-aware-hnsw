"""Dataset sources: where each dataset comes from and how it is prepared or generated.

Every public module of this package defines one ``SOURCE``, found
automatically: adding a dataset means adding a module. A prepared source
obtains its raw data once (download, embedding), keeps the expensive
intermediate results under ``<data_dir>/raw/<name>/`` so an interruption
loses little, and writes the prepared dataset with ``store``. A generated
source draws its vectors from the data stream of each replicate and needs no
preparation.
"""

import importlib
import logging
import pkgutil
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.core.types import FloatArray, Labels
from src.datasets._registry import Registry
from src.datasets.dataset import Dataset, QueryMask
from src.datasets.store import load_prepared, read_manifest, write_prepared

_LOGGER = logging.getLogger(__name__)


class Source(ABC):
    """One dataset: how to make it available and how to open it.

    Attributes
    ----------
    name : str
        Name used by experiments and by ``prepare.py``.
    description : str
        One line shown by ``prepare.py --list``.
    """

    name: str
    description: str

    @abstractmethod
    def is_ready(self, data_dir: Path) -> bool:
        """Return whether ``load`` can run without preparing anything."""

    @abstractmethod
    def status(self, data_dir: Path) -> str:
        """Return one line saying whether the dataset is available, and its size."""

    @abstractmethod
    def prepare(self, data_dir: Path, force: bool) -> None:
        """Make the dataset available under ``data_dir``.

        Parameters
        ----------
        data_dir : Path
            Root of the prepared datasets.
        force : bool
            Prepare again even when a complete copy exists. Intermediate raw
            results (downloads, embeddings) are reused.
        """

    @abstractmethod
    def load(self, data_dir: Path, generator: np.random.Generator, **params: float) -> Dataset:
        """Open the dataset.

        Parameters
        ----------
        data_dir : Path
            Root of the prepared datasets.
        generator : np.random.Generator
            Data stream of the replicate; used only by generated sources.
        **params : float
            Parameters of a generated source; none for a prepared one.

        Returns
        -------
        Dataset
            The dataset, with its fingerprint.
        """


@dataclass(frozen=True, eq=False)
class Assembled:
    """Arrays and description of a dataset ready to be written.

    Attributes
    ----------
    vectors : FloatArray
        One row per vector.
    labels : Labels
        Class of each vector.
    is_query : QueryMask
        Whether each vector belongs to the query split.
    details : dict[str, Any]
        How the dataset was made, recorded in the manifest.
    """

    vectors: FloatArray
    labels: Labels
    is_query: QueryMask
    details: dict[str, Any]


class PreparedSource(Source):
    """A source prepared once by ``prepare.py`` and read from disk afterwards."""

    def directory(self, data_dir: Path) -> Path:
        """Return the folder of the prepared dataset."""
        return data_dir / self.name

    def raw_directory(self, data_dir: Path) -> Path:
        """Return the folder of the intermediate raw results of this source."""
        return data_dir / "raw" / self.name

    def is_ready(self, data_dir: Path) -> bool:
        return read_manifest(self.directory(data_dir)) is not None

    def status(self, data_dir: Path) -> str:
        manifest = read_manifest(self.directory(data_dir))
        if manifest is None:
            return "not prepared"
        return (f"prepared: {manifest['base']:,} base, {manifest['queries']:,} queries, "
                f"{manifest['classes']:,} classes, dimension {manifest['dimension']}")

    def prepare(self, data_dir: Path, force: bool) -> None:
        if self.is_ready(data_dir) and not force:
            return
        assembled = self.assemble(data_dir)
        write_prepared(self.directory(data_dir), assembled.vectors, assembled.labels,
                       assembled.is_query, {"source": self.name, **assembled.details})

    def load(self, data_dir: Path, generator: np.random.Generator, **params: float) -> Dataset:
        if params:
            raise ValueError(f"{self.name} takes no parameters, got {sorted(params)}.")
        return load_prepared(self.name, self.directory(data_dir))

    @abstractmethod
    def assemble(self, data_dir: Path) -> Assembled:
        """Obtain the raw data, reusing intermediate results, and build the arrays."""


_SOURCES: Registry[Source] = Registry("dataset")
_discovered = False


def source(name: str) -> Source:
    """Return the source registered under ``name``.

    Raises
    ------
    KeyError
        When no source has that name.
    """
    _discover()
    return _SOURCES.get(name)


def source_names() -> tuple[str, ...]:
    """Return the names of every source."""
    _discover()
    return _SOURCES.names()


def prepare(names: tuple[str, ...], data_dir: Path, force: bool) -> list[str]:
    """Prepare the named datasets, one after the other.

    A failure in one dataset is logged and does not stop the others.

    Parameters
    ----------
    names : tuple[str, ...]
        Datasets to prepare; empty means every source.
    data_dir : Path
        Root of the prepared datasets.
    force : bool
        Prepare again even when a complete copy exists.

    Returns
    -------
    list[str]
        Names of the datasets whose preparation failed.
    """
    failed: list[str] = []
    for name in names or source_names():
        started = time.perf_counter()
        _LOGGER.info("preparing %s", name)
        try:
            source(name).prepare(data_dir, force)
        except Exception:
            _LOGGER.exception("preparing %s failed", name)
            failed.append(name)
            continue
        _LOGGER.info("%s ready in %.0f s", name, time.perf_counter() - started)
    return failed


def _discover() -> None:
    global _discovered
    if _discovered:
        return
    for module_info in pkgutil.iter_modules(__path__):
        if module_info.name.startswith("_"):
            continue
        module = importlib.import_module(f"{__name__}.{module_info.name}")
        found: Source = getattr(module, "SOURCE")
        _SOURCES.add(found.name, found)
    _discovered = True
