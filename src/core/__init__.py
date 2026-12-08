"""Label-aware HNSW: an approximate nearest neighbor index whose layers depend on class frequency.

Only the names below are public. Modules whose name starts with an
underscore hold the compiled kernels and the array layouts they share, and
are not part of the interface.

``kernel``, ``parallel_kernel`` and ``prange`` are the compiler entry points
that other packages must use for their own compiled loops, so that every
kernel of the repository is compiled with the same settings.
``prepare_vectors`` turns vectors into the form the index compares, so exact
search elsewhere measures distances exactly as the index does.
"""

from src.core._distance import Metric, prepare_vectors
from src.core._jit import kernel, parallel_kernel, prange
from src.core.config import IndexConfig, SearchConfig
from src.core.index import HnswIndex, warm_up
from src.core.policy import LabelAwarePolicy
from src.core.results import BuildStats, SearchResult
from src.core.structure import GraphSnapshot, LayerLinks
from src.core.types import LabeledVectors

__all__ = [
    "BuildStats",
    "GraphSnapshot",
    "HnswIndex",
    "IndexConfig",
    "LabelAwarePolicy",
    "LabeledVectors",
    "LayerLinks",
    "Metric",
    "SearchConfig",
    "SearchResult",
    "kernel",
    "parallel_kernel",
    "prange",
    "prepare_vectors",
    "warm_up",
]
