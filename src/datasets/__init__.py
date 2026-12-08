"""Datasets: where vectors come from, which of them an experiment uses, and in which order.

A **source** makes a dataset available (prepared once on disk, or generated
per replicate) and opens it as a ``Dataset``. A **transformation** chooses
the base and query rows of a ``Dataset`` (a ``Selection``). An **order**
gives the insertion sequence of the base. Sources, transformations and orders
are looked up by the names experiments use; all their randomness comes from
generators passed in, so the same seeds always give the same data.
"""

from src.datasets.dataset import Dataset, Selection, tail_classes
from src.datasets.orders import Order, order, order_names
from src.datasets.sources import Source, prepare, source, source_names
from src.datasets.transforms import Transform, transform, transform_names

__all__ = [
    "Dataset",
    "Order",
    "Selection",
    "Source",
    "Transform",
    "order",
    "order_names",
    "prepare",
    "source",
    "source_names",
    "tail_classes",
    "transform",
    "transform_names",
]
