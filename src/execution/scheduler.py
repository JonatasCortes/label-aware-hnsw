"""Running the plan: conditions first, then simulations, then builds in parallel within a memory budget.

- Conditions run one by one in the main process, where matrix products use
  every core.
- Simulations are short (a fraction of a second) and run in the main process.
- Builds run in worker processes, one fresh process per build so its peak
  memory can be measured and is returned to the system. Workers use one
  thread each (set through the environment before they start), so they do
  not compete for cores. A build starts only if the estimated memory of the
  running builds plus its own stays within the budget.

A failing job is logged with its traceback and does not stop the others. A
worker process that dies (killed by the system, for instance) takes the
builds running at that moment with it; those builds go back to the queue and
new workers start, up to three attempts per build. If any folder holds
results of an older version of a planned job (stale), the run stops before
doing anything and lists them.
"""

import logging
import os
import platform
import resource
import sys
import time
import traceback
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import metadata
from multiprocessing import get_context
from pathlib import Path
from typing import Any

from src.execution.conditions import compute_condition
from src.execution.plan import ConditionJob, Plan, RunJob, make_plan
from src.execution.revision import code_revision
from src.execution.runs import run_build, run_simulation
from src.execution.storage import (CONDITIONS, JOBS, Status, job_directory, load_arrays,
                                   read_manifest, remove_temporary_files, status, write_job,
                                   write_plan)
from src.protocol import BuildSpec, Experiment, SimulationSpec, load_experiments
from src.protocol.constants import CORE_VERSION, PROTOCOL_VERSION

_LOGGER = logging.getLogger(__name__)
_SINGLE_THREAD = ("NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS",
                  "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
_LIBRARIES = ("numpy", "numba", "llvmlite")
_MAX_ATTEMPTS = 3
Work = Callable[["Settings", RunJob], tuple[float, int]]


@dataclass(frozen=True)
class Settings:
    """Where things are and how much of the machine to use.

    Attributes
    ----------
    experiments_dir : Path
        Folder of the experiment declarations.
    data_dir : Path
        Root of the prepared datasets.
    results_dir : Path
        Root of the results.
    workers : int
        Builds running at the same time.
    memory_bytes : int
        Budget for the estimated memory of concurrent builds.
    """

    experiments_dir: Path
    data_dir: Path
    results_dir: Path
    workers: int
    memory_bytes: int


@dataclass(frozen=True)
class ExperimentStatus:
    """How far an experiment is.

    Attributes
    ----------
    experiment : Experiment
        The declaration.
    runs : int
        Runs it needs (shared runs count for every experiment that needs them).
    done : int
        Runs already complete.
    """

    experiment: Experiment
    runs: int
    done: int


def plan_all(settings: Settings) -> Plan:
    """Load every declaration, plan every job, and record the plan for the analysis."""
    plan = make_plan(load_experiments(settings.experiments_dir), settings.data_dir)
    write_plan(settings.results_dir, plan_record(plan))
    return plan


def plan_record(plan: Plan) -> dict[str, Any]:
    """Describe the plan in plain JSON values: experiments, conditions and runs.

    The analysis reads this record to find the runs of each experiment, the
    declared measurement fractions of each experiment, and the fingerprint a
    complete run must carry.
    """
    return {
        "protocol_version": PROTOCOL_VERSION, "core_version": CORE_VERSION,
        "written_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "experiments": [{
            "name": experiment.name, "question": experiment.question,
            "hypotheses": list(experiment.hypotheses), "priority": experiment.priority,
            "kind": experiment.kind, "droppable": experiment.droppable,
            "fractions": [measurement.fraction for measurement in experiment.measurements],
            "runs": [run.identity for run in plan.runs_of([experiment.name])],
        } for experiment in plan.experiments],
        "conditions": [{
            "identity": job.identity, "condition": job.condition.as_dict(),
            "label": job.condition.label, "data_seed": job.data_seed,
            "dataset_fingerprint": job.dataset_fingerprint, "base": job.base, "queries": job.queries,
        } for job in plan.conditions],
        "runs": [{
            "identity": run.identity, "fingerprint": run.fingerprint, "spec": run.spec.as_dict(),
            "condition_identity": run.condition.identity, "experiments": list(run.experiments),
        } for run in plan.runs],
    }


def list_status(settings: Settings) -> list[ExperimentStatus]:
    """Return, for every experiment, how many of its runs are complete."""
    plan = plan_all(settings)
    result: list[ExperimentStatus] = []
    for experiment in plan.experiments:
        runs = plan.runs_of([experiment.name])
        done = sum(_run_status(settings, run) is Status.COMPLETE for run in runs)
        result.append(ExperimentStatus(experiment, len(runs), done))
    return result


def run_experiments(settings: Settings, names: tuple[str, ...], pilot: bool = False, dry_run: bool = False) -> int:
    """Run the jobs of the named experiments (all when empty) that are not complete.

    Parameters
    ----------
    settings : Settings
        Folders and resources.
    names : tuple[str, ...]
        Experiments to run; empty means all, in priority order.
    pilot : bool, default False
        Run only the pilot builds, and report their time and memory.
    dry_run : bool, default False
        Only log the jobs that would run, with estimated memory.

    Returns
    -------
    int
        Number of jobs that failed.
    """
    plan = plan_all(settings)
    chosen = names or tuple(experiment.name for experiment in plan.experiments)
    selected = plan.pilot_runs(chosen) if pilot else plan.runs_of(chosen)
    stale = [run for run in selected if _run_status(settings, run) is Status.STALE]
    if stale:
        listing = "\n  ".join(str(job_directory(settings.results_dir, JOBS, run.identity)) for run in stale)
        raise RuntimeError(f"stale results of an older version; delete them to run again:\n  {listing}")
    pending = [run for run in selected if _run_status(settings, run) is Status.MISSING]
    conditions = {run.condition.identity: run.condition for run in pending}
    _LOGGER.info("%d of %d runs to do, %d conditions needed", len(pending), len(selected), len(conditions))
    if dry_run:
        for run in pending:
            _LOGGER.info("would run %s %s (%.1f GB)", run.identity, _describe(run), run.memory_bytes / 2**30)
        return 0

    remove_temporary_files(settings.results_dir)
    failures = sum(not _ensure_condition(settings, job) for job in conditions.values())
    ready = [run for run in pending if _condition_complete(settings, run.condition)]
    failures += len(pending) - len(ready)
    cache: dict[str, dict[str, Any]] = {}
    for run in [run for run in ready if not run.is_build]:
        failures += not _run_in_process(settings, run, cache)
    failures += _run_builds(settings, [run for run in ready if run.is_build])
    if pilot:
        _report_pilot(settings, selected)
    return failures


def _run_status(settings: Settings, run: RunJob) -> Status:
    return status(job_directory(settings.results_dir, JOBS, run.identity), run.fingerprint)


def _condition_complete(settings: Settings, job: ConditionJob) -> bool:
    directory = job_directory(settings.results_dir, CONDITIONS, job.identity)
    return status(directory, job.identity) is Status.COMPLETE


def _ensure_condition(settings: Settings, job: ConditionJob) -> bool:
    if _condition_complete(settings, job):
        return True
    started = time.perf_counter()
    _LOGGER.info("condition %s %s: start", job.identity, job.condition.label)
    try:
        arrays, details = compute_condition(job.condition, job.data_seed, settings.data_dir)
        if details["identity"] != job.identity:
            raise ValueError("the condition's content changed since the plan was made.")
        write_job(job_directory(settings.results_dir, CONDITIONS, job.identity), arrays,
                  {"fingerprint": job.identity, **details, **_environment(started)})
    except Exception:
        _LOGGER.error("condition %s failed:\n%s", job.identity, traceback.format_exc())
        return False
    _LOGGER.info("condition %s: done in %.0f s", job.identity, time.perf_counter() - started)
    return True


def _run_in_process(settings: Settings, run: RunJob, cache: dict[str, dict[str, Any]]) -> bool:
    try:
        execute_run(settings, run, cache)
    except Exception:
        _LOGGER.error("run %s failed:\n%s", run.identity, traceback.format_exc())
        return False
    return True


def execute_run(settings: Settings, run: RunJob,
                cache: dict[str, dict[str, Any]] | None = None) -> tuple[float, int]:
    """Run one job and store it; returns its duration in seconds and the process peak memory in bytes.

    ``cache`` keeps the arrays of each condition between calls, so the
    hundreds of simulations of one condition read it once.
    """
    started = time.perf_counter()
    identity = run.condition.identity
    if cache is not None and identity in cache:
        condition = cache[identity]
    else:
        condition = load_arrays(job_directory(settings.results_dir, CONDITIONS, identity))
        if cache is not None:
            cache.clear()
            cache[identity] = condition
    fingerprint = run.condition.dataset_fingerprint
    if isinstance(run.spec, BuildSpec):
        arrays = run_build(run.spec, condition, settings.data_dir, fingerprint)
    elif isinstance(run.spec, SimulationSpec):
        arrays = run_simulation(run.spec, condition, settings.data_dir, fingerprint)
    else:
        raise TypeError(f"unknown run {type(run.spec).__name__}.")
    seconds = time.perf_counter() - started
    peak = _peak_memory()
    streams = run.spec.streams
    write_job(job_directory(settings.results_dir, JOBS, run.identity), arrays, {
        "fingerprint": run.fingerprint, "identity": run.identity, "spec": run.spec.as_dict(),
        "condition_identity": run.condition.identity, "experiments": list(run.experiments),
        "dataset_fingerprint": fingerprint,
        "seeds": {"data": streams.data, "order": streams.order, "policy": streams.policy},
        "seconds": seconds, "peak_memory_bytes": peak, **_environment(started)})
    return seconds, peak


def _run_builds(settings: Settings, runs: list[RunJob], work: Work = execute_run) -> int:
    """Run builds in worker processes; returns how many failed.

    ``work`` runs one build in a worker; replaceable in tests.
    """
    if not runs:
        return 0
    from src.core import warm_up

    warm_up()
    saved = {name: os.environ.get(name) for name in _SINGLE_THREAD}
    os.environ.update(dict.fromkeys(_SINGLE_THREAD, "1"))
    failures = 0
    waiting = list(runs)
    attempts: dict[str, int] = {}
    try:
        while waiting:
            failures += _run_pool(settings, waiting, attempts, work)
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    return failures


def _run_pool(settings: Settings, waiting: list[RunJob], attempts: dict[str, int], work: Work) -> int:
    """Run waiting builds in one pool of workers until none is left or a worker dies.

    When a worker dies the pool is unusable: the builds it was running go
    back to ``waiting`` (or fail after their last attempt) and the caller
    starts a new pool. Returns the number of builds that failed.
    """
    failures = 0
    running: dict[Future[tuple[float, int]], RunJob] = {}
    with ProcessPoolExecutor(settings.workers, mp_context=get_context("spawn"),
                             max_tasks_per_child=1) as pool:
        while waiting or running:
            while waiting and len(running) < settings.workers:
                budget = settings.memory_bytes - sum(run.memory_bytes for run in running.values())
                position = next((i for i, run in enumerate(waiting) if run.memory_bytes <= budget), None)
                if position is None and not running:
                    position = 0
                if position is None:
                    break
                run = waiting.pop(position)
                attempts[run.identity] = attempts.get(run.identity, 0) + 1
                attempt = attempts[run.identity]
                _LOGGER.info("build %s %s: start%s", run.identity, _describe(run),
                             f" (attempt {attempt})" if attempt > 1 else "")
                running[pool.submit(work, settings, run)] = run
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            broken = False
            for future in done:
                run = running.pop(future)
                try:
                    seconds, peak = future.result()
                except BrokenProcessPool:
                    broken = True
                    failures += _retry_or_fail(run, waiting, attempts)
                    continue
                except Exception:
                    failures += 1
                    _LOGGER.error("build %s failed:\n%s", run.identity, traceback.format_exc())
                    continue
                _LOGGER.info("build %s: done in %.0f s, peak %.2f GB (estimate %.2f GB)",
                             run.identity, seconds, peak / 2**30, run.memory_bytes / 2**30)
            if broken:
                _LOGGER.warning("a worker process died; restarting the workers")
                for run in running.values():
                    failures += _retry_or_fail(run, waiting, attempts)
                return failures
    return failures


def _retry_or_fail(run: RunJob, waiting: list[RunJob], attempts: dict[str, int]) -> int:
    """Put a build lost with its worker back in front of the queue; 1 when it has no attempt left."""
    if attempts[run.identity] >= _MAX_ATTEMPTS:
        _LOGGER.error("build %s lost its worker %d times; giving up", run.identity, attempts[run.identity])
        return 1
    _LOGGER.warning("build %s lost its worker; it will run again", run.identity)
    waiting.insert(0, run)
    return 0


def _report_pilot(settings: Settings, runs: tuple[RunJob, ...]) -> None:
    for run in runs:
        manifest = read_manifest(job_directory(settings.results_dir, JOBS, run.identity))
        if manifest is None:
            _LOGGER.info("pilot %s: not complete", _describe(run))
            continue
        _LOGGER.info("pilot %s: %.0f s, peak %.2f GB", _describe(run), manifest["seconds"],
                     manifest["peak_memory_bytes"] / 2**30)


def _describe(run: RunJob) -> str:
    spec = run.spec
    return (f"[{','.join(run.experiments)}] {spec.condition.label} order={spec.order} "
            f"M={spec.max_neighbors} alpha={spec.alpha} replicate={spec.replicate}")


def _peak_memory() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def _environment(started: float) -> dict[str, Any]:
    return {
        "protocol_version": PROTOCOL_VERSION, "core_version": CORE_VERSION,
        "code_revision": code_revision(),
        "libraries": {name: metadata.version(name) for name in _LIBRARIES},
        "python": platform.python_version(), "machine": f"{platform.system()} {platform.machine()}",
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "wall_seconds": time.perf_counter() - started,
    }
