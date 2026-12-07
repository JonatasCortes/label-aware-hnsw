"""Builders of the three kinds of study, with the question each one answers."""

from collections.abc import Mapping, Sequence

from experiments.spec import Axis, Condition, Study


def class_count_study(name: str, counts: Sequence[int | None], tail_ratio: float | None = None, checkpoints: Mapping[int | None, tuple[float, ...]] | None = None) -> Study:
    """Vary the number of classes, keeping every vector of the chosen classes.

    Question: from which number of classes does the label-aware index stop
    helping, and does it ever beat the classic one? The base grows with the
    number of classes, so read the results against the base size and the mean
    class size as well.

    Parameters
    ----------
    name : str
        Name of the study.
    counts : Sequence[int | None]
        Numbers of classes to draw. ``None`` is every class.
    tail_ratio : float | None, default None
        Long tail applied to every condition, or ``None`` for natural sizes.
    checkpoints : Mapping[int | None, tuple[float, ...]] | None, default None
        Base fractions at which to also measure the condition of a given
        number of classes. Lets a base size study share that condition.
    """
    checkpoints = checkpoints or {}
    return Study(
        name,
        "How do recall and class based scores change with the number of classes?",
        Axis.CLASSES,
        tuple(Condition(count, tail_ratio, checkpoints.get(count, (1.0,)))
              for count in counts))


def base_size_study(name: str, classes: int | None, fractions: tuple[float, ...], tail_ratio: float | None = None) -> Study:
    """Vary the size of the base with the number of classes fixed.

    Question: is the effect of the number of classes really an effect of the
    mean class size? One index is built once and measured when it holds each
    fraction of the base, so this costs one run. The queries of classes that
    have no vector yet are left out of that checkpoint.

    Parameters
    ----------
    name : str
        Name of the study.
    classes : int | None
        Number of classes drawn, or ``None`` for every class.
    fractions : tuple[float, ...]
        Fractions of the base to measure at, ending in 1.
    tail_ratio : float | None, default None
        Long tail, or ``None`` for natural sizes.
    """
    return Study(
        name,
        "How do the scores change with the size of the base when the number "
        "of classes is fixed?",
        Axis.BASE_SIZE,
        (Condition(classes, tail_ratio, fractions),))


def imbalance_study(name: str, ratios: Sequence[float], classes: int | None = None, checkpoints: Mapping[float, tuple[float, ...]] | None = None) -> Study:
    """Vary the imbalance between the largest and the smallest class.

    Question: does the label-aware index help more as the rare classes get
    rarer? Only for datasets with balanced classes, where the tail is made
    by ``make_long_tail``.

    Parameters
    ----------
    name : str
        Name of the study.
    ratios : Sequence[float]
        Ratios between the largest and the smallest class.
    classes : int | None, default None
        Number of classes drawn, or ``None`` for every class.
    checkpoints : Mapping[float, tuple[float, ...]] | None, default None
        Base fractions at which to also measure the condition of a given
        ratio. Lets a base size study share that condition.
    """
    checkpoints = checkpoints or {}
    return Study(
        name,
        "Does the effect of the label-aware policy grow with the imbalance?",
        Axis.IMBALANCE,
        tuple(Condition(classes, ratio, checkpoints.get(ratio, (1.0,)))
              for ratio in ratios))
