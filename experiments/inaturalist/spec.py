"""iNaturalist 2018 embeddings: natural long tail, held-out species queries.

The base keeps the natural class sizes (no artificial long tail), so run it
with ``--ratio natural``. Seeds only change the insertion order and the
classic policy. Queries are 3 images per species held out by ``build_npz``.
"""

from pathlib import Path

import numpy as np
from numpy import intp

from src.config import IndexConfig
from src.core.space import Metric
from src.core.types import LabeledVectors
from src.evaluation.benchmark import BenchmarkSettings
from src.evaluation.datasets import load_npz

from experiments.spec import ExperimentSpec


def build(data_dir: str = "data", dimension: int = 384, max_neighbors: int = 16,
          construction_candidates: int = 200,
          species: int | None = None) -> ExperimentSpec:
    """Create the spec. Every argument can be overridden with ``--set``.

    Parameters
    ----------
    data_dir : str, default "data"
        Folder with ``inaturalist_train.npz`` and ``inaturalist_val.npz``.
    dimension : int, default 384
        Number of components of each embedding.
    max_neighbors : int, default 16
        ``max_neighbors`` of the index, also used as the growth factor.
    construction_candidates : int, default 200
        ``construction_candidates`` of the index.
    species : int | None, default None
        Pilot mode: keep only this many randomly drawn species (the same
        ones in the base and in the queries), each with its natural size.
        The draw is fixed, so every seed uses the same species.
    """
    folder = Path(data_dir)

    def chosen_species(labels: np.ndarray) -> np.ndarray:
        every = np.unique(labels)
        if species is None or species >= len(every):
            return every
        return np.random.default_rng(0).choice(every, size=species, replace=False)

    def restrict(data: LabeledVectors) -> LabeledVectors:
        if species is None:
            return data
        labels = data.require_labels()
        keep = np.flatnonzero(np.isin(labels, chosen_species(
            load_npz(folder / "inaturalist_train.npz").require_labels())))
        return data.subset(keep.astype(intp))

    def load(seed: int) -> LabeledVectors:
        return restrict(load_npz(folder / "inaturalist_train.npz"))

    def load_queries(seed: int) -> LabeledVectors:
        return restrict(load_npz(folder / "inaturalist_val.npz"))

    config = IndexConfig(dimension, Metric.COSINE, max_neighbors,
                         construction_candidates)
    return ExperimentSpec("inaturalist", load, config, BenchmarkSettings(),
                          ratios=(None,), load_queries=load_queries)
