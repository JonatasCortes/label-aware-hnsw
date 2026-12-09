"""Metrics of the index structure: layers by class, and the layer-0 graph (PROTOCOL.md §7.1; M6 in §3.1).

They take the top layer of every node with its class (from a build), or the
promoted nodes per class and layer (from a simulation of the policy alone).
The running counts the policy saw at insertion time are not stored: they are
replayed from the insertion order of the labels.
"""

import numpy as np
from numpy import float64, int64
from numpy.typing import NDArray

from src.analysis.aggregation import range_names, size_range
from src.analysis.statistics import weighted_slope
from src.protocol.constants import ELASTICITY_MIN_CLASS_SIZE

_ELASTICITY_BIN = 0.25
_BYTES_PER_LINK = 4


def promoted_per_class(labels: NDArray[np.integer], top_layers: NDArray[np.integer], layers: int) -> tuple[NDArray[int64], NDArray[int64], NDArray[int64]]:
    """Count, for each class, its nodes and its nodes with top layer ``>= l``.

    Parameters
    ----------
    labels : NDArray
        Class of every node.
    top_layers : NDArray
        Top layer of every node.
    layers : int
        Number of layers ``l = 1 .. layers`` to count.

    Returns
    -------
    tuple[NDArray[int64], NDArray[int64], NDArray[int64]]
        Classes (increasing), their sizes, and promoted nodes of shape
        ``(classes, layers)``.
    """
    classes, inverse, sizes = np.unique(labels, return_inverse=True, return_counts=True)
    promoted = np.zeros((len(classes), layers), dtype=int64)
    for layer in range(1, layers + 1):
        promoted[:, layer - 1] = np.bincount(inverse[top_layers >= layer], minlength=len(classes))
    return classes.astype(int64), sizes.astype(int64), promoted


def intended(sizes: NDArray[np.integer], alpha: float, max_neighbors: int, layer: int) -> NDArray[float64]:
    """Expected promoted nodes per class to layer ``>= l`` with the final class sizes (LAHNSW.md §4.3).

    Notes
    -----
    ``n_c · min(1, q_c / M^l)`` with ``q_c = (N/S) n_c^(-alpha)`` and
    ``S = Σ_j n_j^(1-alpha)``: what the policy asks for when the counts it
    sees equal the final ones.
    """
    counts = sizes.astype(float64)
    multiplier = counts.sum() / np.power(counts, 1.0 - alpha).sum() * np.power(counts, -alpha)
    result: NDArray[float64] = counts * np.minimum(1.0, multiplier / float(max_neighbors) ** layer)
    return result


def promotion_by_range(sizes: NDArray[np.integer], promoted: NDArray[np.integer], alpha: float, max_neighbors: int) -> dict[str, NDArray[np.generic]]:
    """Pool classes by size range: nodes, promoted and intended promoted nodes per layer.

    Parameters
    ----------
    sizes : NDArray
        Size of each class.
    promoted : NDArray
        Promoted nodes per class and layer ``>= 1``, shape ``(classes, layers)``.
    alpha : float
        Strength of the adjustment (for the intended promotion).
    max_neighbors : int
        ``M``.

    Returns
    -------
    dict[str, NDArray]
        Columns ``layer``, ``group``, ``classes``, ``nodes``, ``promoted``,
        ``intended`` and ``log_size`` (mean ``ln n_c`` of the classes), one
        row per layer and non-empty range.
    """
    ranges = size_range(sizes)
    names = range_names()
    columns: dict[str, list[object]] = {key: [] for key in
                                        ("layer", "group", "classes", "nodes", "promoted", "intended", "log_size")}
    for layer in range(1, promoted.shape[1] + 1):
        wanted = intended(sizes, alpha, max_neighbors, layer)
        for index, name in enumerate(names):
            inside = ranges == index
            if not inside.any():
                continue
            for key, value in (("layer", layer), ("group", name), ("classes", int(inside.sum())),
                               ("nodes", int(sizes[inside].sum())), ("promoted", int(promoted[inside, layer - 1].sum())),
                               ("intended", float(wanted[inside].sum())),
                               ("log_size", float(np.log(sizes[inside]).mean()))):
                columns[key].append(value)
    return {key: np.array(values) for key, values in columns.items()}


def elasticity(sizes: NDArray[np.integer], promoted: NDArray[np.integer]) -> float:
    """Log-log slope of the promotion rate against class size, on classes of at least 32 vectors.

    Parameters
    ----------
    sizes : NDArray
        Size of each class.
    promoted : NDArray
        Promoted nodes of each class to the layer studied.

    Returns
    -------
    float
        Slope (expected ``-alpha``), ``nan`` with fewer than two usable bins.

    Notes
    -----
    Classes are pooled in bins of width 0.25 in ``ln n_c`` before the fit,
    so that classes without any promoted node (frequent for large classes at
    high ``alpha``) do not need ``ln 0``: each bin's rate is its promoted
    nodes over its nodes, placed at the size-weighted mean ``ln n_c``. The
    fit is weighted least squares with weights equal to the bin's nodes,
    as for per-class weights ``n_c`` (PROTOCOL.md §7.1).
    """
    keep = sizes >= ELASTICITY_MIN_CLASS_SIZE
    counts = sizes[keep].astype(float64)
    hits = promoted[keep].astype(float64)
    log_sizes = np.log(counts)
    bins = np.floor(log_sizes / _ELASTICITY_BIN).astype(int64)
    xs: list[float] = []
    ys: list[float] = []
    weights: list[float] = []
    for value in np.unique(bins):
        inside = bins == value
        nodes = counts[inside].sum()
        if hits[inside].sum() > 0:
            xs.append(float((log_sizes[inside] * counts[inside]).sum() / nodes))
            ys.append(float(np.log(hits[inside].sum() / nodes)))
            weights.append(float(nodes))
    return weighted_slope(np.array(xs), np.array(ys), np.array(weights))


def inside_band(observed: NDArray[np.integer], simulated: NDArray[np.integer]) -> float:
    """Fraction of classes whose observed count lies inside the central 95% of the simulated counts.

    Parameters
    ----------
    observed : NDArray
        Count per class in one build.
    simulated : NDArray
        Counts per class in independent simulations, shape ``(simulations, classes)``.
    """
    low, high = np.quantile(simulated, [0.025, 0.975], axis=0)
    return float(((observed >= low) & (observed <= high)).mean())


def layer_composition(labels: NDArray[np.integer], top_layers: NDArray[np.integer]) -> dict[str, NDArray[np.generic]]:
    """Size, class coverage and effective number of classes of every layer ``>= 1``.

    Returns
    -------
    dict[str, NDArray]
        Columns ``layer``, ``size``, ``coverage`` (fraction of the base's
        classes with a node at that layer or above), ``ceiling``
        (``min(1, size / C)``) and ``effective_classes`` (``exp(H) / C`` with
        ``H`` the entropy of the class shares of the layer).
    """
    classes, inverse = np.unique(labels, return_inverse=True)
    total = len(classes)
    rows: dict[str, list[float]] = {key: [] for key in ("layer", "size", "coverage", "ceiling", "effective_classes")}
    for layer in range(1, int(top_layers.max(initial=0)) + 1):
        counts = np.bincount(inverse[top_layers >= layer], minlength=total).astype(float64)
        size = counts.sum()
        shares = counts[counts > 0] / size
        rows["layer"].append(layer)
        rows["size"].append(size)
        rows["coverage"].append(float((counts > 0).mean()))
        rows["ceiling"].append(min(1.0, size / total))
        rows["effective_classes"].append(float(np.exp(-(shares * np.log(shares)).sum()) / total))
    return {key: np.array(values) for key, values in rows.items()}


def running_multipliers(labels: NDArray[np.integer], alpha: float) -> NDArray[float64]:
    """Replay the multiplier ``q_i`` the policy computed for each node, in insertion order.

    Notes
    -----
    ``q_i = (t / S_t) · k_i^(-alpha)`` where ``t`` is the number of nodes
    inserted so far including node ``i``, ``k_i`` the count of its class so
    far including it, and ``S_t = Σ_j n_j(t)^(1-alpha)``. When class ``c``
    goes from ``k - 1`` to ``k`` nodes, ``S`` grows by ``k^(1-alpha) -
    (k-1)^(1-alpha)`` (by 1 for a new class).
    """
    order = np.argsort(labels, kind="stable")
    sorted_labels = labels[order]
    starts = np.flatnonzero(np.r_[True, sorted_labels[1:] != sorted_labels[:-1]])
    run_start = np.repeat(starts, np.diff(np.r_[starts, len(labels)]))
    counts = np.empty(len(labels), dtype=float64)
    counts[order] = np.arange(len(labels)) - run_start + 1
    exponent = 1.0 - alpha
    growth = np.where(counts == 1, 1.0, np.power(counts, exponent) - np.power(counts - 1, exponent))
    normaliser = np.cumsum(growth)
    inserted = np.arange(1, len(labels) + 1, dtype=float64)
    result: NDArray[float64] = inserted / normaliser * np.power(counts, -alpha)
    return result


def capped_mass(multipliers: NDArray[float64], max_neighbors: int, layer: int) -> float:
    """Fraction of the intended layer lost to capping: ``Σ_i (q_i/M^l - min(1, q_i/M^l)) / (N/M^l)``."""
    probability = multipliers / float(max_neighbors) ** layer
    intended_size = len(multipliers) / float(max_neighbors) ** layer
    return float((probability - np.minimum(1.0, probability)).sum() / intended_size)


def graph_by_range(sizes: NDArray[np.integer], in_degree: NDArray[np.integer], unreachable: NDArray[np.bool_]) -> dict[str, NDArray[np.generic]]:
    """Layer-0 in-degree, orphan and unreachable fractions of the nodes of each class-size range.

    Parameters
    ----------
    sizes : NDArray
        Size of the class of every node.
    in_degree : NDArray
        Layer-0 in-degree of every node.
    unreachable : NDArray[bool]
        Whether each node cannot be reached from the entry point.

    Returns
    -------
    dict[str, NDArray]
        Columns ``group`` (``"all"`` and every non-empty range), ``nodes``,
        ``in_degree`` (mean), ``orphans`` and ``unreachable`` (fractions).
    """
    ranges = size_range(sizes)
    members = [("all", np.ones(len(sizes), dtype=bool))]
    members += [(name, ranges == index) for index, name in enumerate(range_names())]
    rows: dict[str, list[object]] = {key: [] for key in ("group", "nodes", "in_degree", "orphans", "unreachable")}
    for name, inside in members:
        if not inside.any():
            continue
        rows["group"].append(name)
        rows["nodes"].append(int(inside.sum()))
        rows["in_degree"].append(float(in_degree[inside].mean()))
        rows["orphans"].append(float((in_degree[inside] == 0).mean()))
        rows["unreachable"].append(float(unreachable[inside].mean()))
    return {key: np.array(values) for key, values in rows.items()}


def upper_memory(top_layers: NDArray[np.integer], max_neighbors: int) -> int:
    """Bytes of the upper-layer links: ``Σ_i top_i · M · 4`` (PROTOCOL.md §7.4)."""
    return int(top_layers.astype(int64).sum()) * max_neighbors * _BYTES_PER_LINK
