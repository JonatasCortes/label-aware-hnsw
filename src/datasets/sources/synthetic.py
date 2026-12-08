"""Synthetic Gaussian classes, drawn anew for every replicate.

Each class has a centre drawn from a normal distribution with spread
``spread`` in every coordinate; each vector is its centre plus standard
normal noise. The ratio of ``spread`` to the unit noise sets how separated the
classes are. Every class has the same number of vectors; the long tail is
made afterwards by the ``matched_long_tail`` transformation, exactly as for
CIFAR-100.
"""

import hashlib
from pathlib import Path

import numpy as np
from numpy import float32, int64

from src.core.types import FloatArray, Labels
from src.datasets.dataset import Dataset
from src.datasets.sources import Source
from src.datasets.store import FINGERPRINT_LENGTH

CLASSES = 100
PER_CLASS = 600
QUERIES_PER_CLASS = 100
DIMENSION = 32


class Synthetic(Source):
    """Generated source of Gaussian classes (see the module description)."""

    name = "synthetic"
    description = "Gaussian classes drawn per replicate; no preparation needed"

    def is_ready(self, data_dir: Path) -> bool:
        return True

    def status(self, data_dir: Path) -> str:
        return "generated per replicate"

    def prepare(self, data_dir: Path, force: bool) -> None:
        return None

    def load(self, data_dir: Path, generator: np.random.Generator, **params: float) -> Dataset:
        """Draw a dataset from the data stream.

        Parameters
        ----------
        data_dir : Path
            Unused.
        generator : np.random.Generator
            Data stream of the replicate.
        **params : float
            ``spread`` (required): standard deviation of the class centres.
            Optional ``classes`` (100), ``per_class`` (600),
            ``queries_per_class`` (100) and ``dimension`` (32).

        Returns
        -------
        Dataset
            Rows grouped by class; the first ``queries_per_class`` rows of
            each class form the query split. The fingerprint is a hash of the
            drawn arrays, so it identifies the draw.
        """
        settings = {"classes": CLASSES, "per_class": PER_CLASS,
                    "queries_per_class": QUERIES_PER_CLASS, "dimension": DIMENSION}
        unknown = set(params) - set(settings) - {"spread"}
        if "spread" not in params or unknown:
            raise ValueError(f"synthetic needs 'spread' and accepts {sorted(settings)}; "
                             f"got {sorted(params)}.")
        spread = float(params["spread"])
        classes, per_class, queries, dimension = (
            int(params.get(key, default)) for key, default in settings.items())
        if spread <= 0 or not 0 < queries < per_class:
            raise ValueError("spread must be positive and 0 < queries_per_class < per_class.")
        centres = generator.normal(0.0, spread, (classes, dimension))
        labels: Labels = np.repeat(np.arange(classes, dtype=int64), per_class)
        vectors: FloatArray = (centres[labels]
                               + generator.normal(size=(len(labels), dimension))).astype(float32)
        is_query = np.tile(np.arange(per_class) < queries, classes)
        digest = hashlib.sha256()
        for array in (vectors, labels, is_query):
            digest.update(np.ascontiguousarray(array).tobytes())
        return Dataset(self.name, vectors, labels, is_query, digest.hexdigest()[:FINGERPRINT_LENGTH])


SOURCE = Synthetic()
