"""Execution: turn the declared experiments into jobs, run them, and store their raw results.

``run.py`` uses ``run_experiments`` and ``list_status``; the analysis reads
stored results only through ``storage``.
"""

from src.execution.plan import ConditionJob, Plan, RunJob, make_plan
from src.execution.scheduler import ExperimentStatus, Settings, list_status, run_experiments
from src.execution.storage import Status, load_arrays, read_manifest

__all__ = [
    "ConditionJob",
    "ExperimentStatus",
    "Plan",
    "RunJob",
    "Settings",
    "Status",
    "list_status",
    "load_arrays",
    "make_plan",
    "read_manifest",
    "run_experiments",
]
