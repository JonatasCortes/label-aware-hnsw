"""Discovery of the experiment declarations: one ``experiments/<name>.py`` per experiment."""

import importlib.util
from pathlib import Path

from src.protocol.spec import Experiment

DECLARATION = "EXPERIMENT"


def load_experiments(directory: Path) -> tuple[Experiment, ...]:
    """Import every declaration in ``directory`` and return the experiments by priority.

    A declaration is a module whose name does not start with ``_`` and that
    defines ``EXPERIMENT``, an ``Experiment`` whose ``name`` equals the file
    name. Declarations only build literals, so importing them runs nothing.

    Parameters
    ----------
    directory : Path
        Folder of the declarations.

    Returns
    -------
    tuple[Experiment, ...]
        Experiments ordered by priority, then by name.

    Raises
    ------
    ValueError
        When a file does not declare a valid experiment or the name does not
        match the file. All problems are reported together.
    """
    experiments: list[Experiment] = []
    problems: list[str] = []
    for path in sorted(directory.glob("*.py")):
        if path.stem.startswith("_"):
            continue
        try:
            experiment = _declared(path)
        except Exception as error:
            problems.append(f"{path.name}: {error}")
            continue
        if experiment.name != path.stem:
            problems.append(f"{path.name}: declares {experiment.name!r}, expected {path.stem!r}")
            continue
        experiments.append(experiment)
    if problems:
        raise ValueError("invalid experiment declarations:\n  " + "\n  ".join(problems))
    return tuple(sorted(experiments, key=lambda experiment: (experiment.priority, experiment.name)))


def _declared(path: Path) -> Experiment:
    spec = importlib.util.spec_from_file_location(f"_experiment_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise ImportError("cannot be imported")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    declared: object = getattr(module, DECLARATION, None)
    if not isinstance(declared, Experiment):
        raise TypeError(f"must define {DECLARATION} as an Experiment")
    return declared
