"""Insertion orders: in which sequence the base of an index is inserted.

Each order is a pure function ``(base_labels, generator) -> permutation``
registered by name. ``base_labels`` are the classes of the base in dataset id
order; the result lists positions of that array in insertion order. All
randomness comes from ``generator``, the order stream of the replicate.

Adding an order means adding a function here decorated with
``@register("name")``; experiments then refer to it by that name.
"""

from collections.abc import Callable

import numpy as np

from src.core.types import IndexArray, Labels
from src.datasets._registry import Registry
from src.datasets.dataset import tail_classes

Order = Callable[[Labels, np.random.Generator], IndexArray]

_ORDERS: Registry[Order] = Registry("insertion order")
register = _ORDERS.register


def order(name: str) -> Order:
    """Return the insertion order registered under ``name``.

    Raises
    ------
    KeyError
        When no order has that name.
    """
    return _ORDERS.get(name)


def order_names() -> tuple[str, ...]:
    """Return the names of every registered insertion order."""
    return _ORDERS.names()


@register("random")
def random_order(base_labels: Labels, generator: np.random.Generator) -> IndexArray:
    """Insert the base in a uniformly random order.

    Parameters
    ----------
    base_labels : Labels
        Class of each base vector.
    generator : np.random.Generator
        Order stream of the replicate.

    Returns
    -------
    IndexArray
        Permutation of ``range(len(base_labels))``.
    """
    permutation: IndexArray = generator.permutation(len(base_labels))
    return permutation


@register("rare_last")
def rare_last(base_labels: Labels, generator: np.random.Generator) -> IndexArray:
    """Insert the tail classes after all other classes, each part in random order.

    The tail is defined by ``tail_classes``: classes whose base size is at
    or below the 25th percentile of class sizes.

    Parameters
    ----------
    base_labels : Labels
        Class of each base vector.
    generator : np.random.Generator
        Order stream of the replicate.

    Returns
    -------
    IndexArray
        Permutation whose last positions are exactly the tail vectors.
    """
    in_tail = np.isin(base_labels, tail_classes(base_labels))
    head = generator.permutation(np.flatnonzero(~in_tail))
    tail = generator.permutation(np.flatnonzero(in_tail))
    permutation: IndexArray = np.concatenate([head, tail])
    return permutation


@register("class_blocks")
def class_blocks(base_labels: Labels, generator: np.random.Generator) -> IndexArray:
    """Insert one class at a time: classes in random order, vectors in random order within each.

    Parameters
    ----------
    base_labels : Labels
        Class of each base vector.
    generator : np.random.Generator
        Order stream of the replicate.

    Returns
    -------
    IndexArray
        Permutation in which the vectors of each class are consecutive.
    """
    classes, inverse = np.unique(base_labels, return_inverse=True)
    class_rank = generator.permutation(len(classes))
    within = generator.random(len(base_labels))
    permutation: IndexArray = np.lexsort((within, class_rank[inverse]))
    return permutation
