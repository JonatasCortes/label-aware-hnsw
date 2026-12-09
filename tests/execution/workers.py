"""Build stand-ins whose worker process dies, imported by the spawned workers of the scheduler tests."""

import os

from src.execution.plan import RunJob
from src.execution.scheduler import Settings


def die_on_first_attempt(settings: Settings, run: RunJob) -> tuple[float, int]:
    """Kill the worker the first time a build runs; succeed afterwards."""
    marker = settings.results_dir / f"attempted_{run.identity}"
    if not marker.exists():
        marker.touch()
        os._exit(1)
    return 0.0, 0


def always_die(settings: Settings, run: RunJob) -> tuple[float, int]:
    """Kill the worker every time."""
    os._exit(1)
