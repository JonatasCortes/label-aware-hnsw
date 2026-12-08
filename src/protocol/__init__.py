"""Protocol: experiments described as data, the runs they expand into, and the fixed numbers of the plan.

The package imports nothing else from the repository, so experiment
declarations, ``run.py`` and ``plot.py`` can read it without loading the
index or any dataset. Names of datasets, transformations and orders are
checked against their registries by the execution, which knows them.
"""

from src.protocol import constants
from src.protocol.registry import load_experiments
from src.protocol.spec import (FULL, BuildSpec, Condition, Experiment, Measurement,
                               RunSpec, SimulationSpec, Streams, canonical_json)

__all__ = [
    "FULL",
    "BuildSpec",
    "Condition",
    "Experiment",
    "Measurement",
    "RunSpec",
    "SimulationSpec",
    "Streams",
    "canonical_json",
    "constants",
    "load_experiments",
]
