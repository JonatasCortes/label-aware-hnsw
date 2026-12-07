"""Runs every study of a dataset, then writes the reports and the tables.

Nothing is read from the command line apart from which datasets to run. A
dataset is any folder ``experiments/<name>/`` whose ``spec.py`` defines
``SPEC``, so adding a dataset needs no change here.

Running again is safe: runs already saved are reused, and only the missing
ones are executed. To redo a run, delete its files in ``results/<name>/raw``.
"""

import csv
import importlib
import logging
import sys
import time
import traceback
from collections.abc import Sequence
from functools import partial
from pathlib import Path

from experiments.runner import ensure_run, plan_labels, run_fingerprint
from experiments.spec import RESULTS_ROOT, Condition, ExperimentSpec
from experiments.storage import RunRecord, StaleRunError, check_run, load_run
from experiments.summary import (ConditionView, build_view, condition_report,
                                 study_report)
from experiments.tables import write_tables

_LOG_FORMAT = "%(asctime)s [%(processName)s] %(levelname)s %(message)s"

logger = logging.getLogger(__name__)


def discover_specs() -> dict[str, ExperimentSpec]:
    """Find the experiment of every dataset folder of this package.

    Returns
    -------
    dict[str, ExperimentSpec]
        ``SPEC`` of each ``experiments/<name>/spec.py``, by dataset name.

    Raises
    ------
    ValueError
        When a ``SPEC`` is missing or its name differs from its folder.
    """
    specs: dict[str, ExperimentSpec] = {}
    for folder in sorted(Path(__file__).parent.iterdir()):
        if not (folder / "spec.py").exists():
            continue
        module = importlib.import_module(f"experiments.{folder.name}.spec")
        spec = getattr(module, "SPEC", None)
        if not isinstance(spec, ExperimentSpec):
            raise ValueError(
                f"experiments/{folder.name}/spec.py defines no SPEC.")
        if spec.name != folder.name:
            raise ValueError(
                f"SPEC of experiments/{folder.name} is named {spec.name!r}.")
        specs[spec.name] = spec
    return specs


def configure_logging(log_path: Path) -> None:
    """Send the log to the console and to ``log_path``, replacing old handlers.

    Also used as the initializer of the worker processes, so that they log to
    the same file whether they are forked or spawned.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.INFO)
    formatter = logging.Formatter(_LOG_FORMAT, "%H:%M:%S")
    for handler in (logging.StreamHandler(),
                    logging.FileHandler(log_path, encoding="utf-8")):
        handler.setFormatter(formatter)
        root.addHandler(handler)


def init_worker(log_path: str) -> None:
    """Initializer of the worker processes of ``run_benchmark``."""
    configure_logging(Path(log_path))


def run_experiment(spec: ExperimentSpec, root: Path = RESULTS_ROOT) -> int:
    """Run every missing run of a dataset and write its reports and tables.

    Parameters
    ----------
    spec : ExperimentSpec
        Experiment of the dataset.
    root : Path, default RESULTS_ROOT
        Results folder.

    Returns
    -------
    int
        Number of runs that failed.

    Raises
    ------
    ValueError
        Before running anything, when the plan is invalid or when saved runs
        were made with another configuration.
    """
    log_path = root / spec.name / "run.log"
    configure_logging(log_path)
    logger.info("=== %s: %d studies, %d conditions, seeds %s ===", spec.name,
                len(spec.studies), len(spec.conditions), spec.seeds)

    spec.check_plan(plan_labels(spec))
    jobs = [(condition, seed) for condition in spec.conditions
            for seed in spec.seeds]
    pending = _pending_jobs(spec, root, jobs)
    logger.info("%d runs in total, %d already saved, %d to run",
                len(jobs), len(jobs) - len(pending), len(pending))

    failures = _run_pending(spec, root, pending, str(log_path))
    _write_outputs(spec, root, failures)
    return len(failures)


def _pending_jobs(spec: ExperimentSpec, root: Path, jobs: Sequence[tuple[Condition, int]]) -> list[tuple[Condition, int]]:
    """Return the jobs without a saved run, refusing all stale ones at once."""
    pending: list[tuple[Condition, int]] = []
    stale: list[str] = []
    for condition, seed in jobs:
        try:
            if not check_run(root, spec.name, condition, seed,
                             run_fingerprint(spec, condition)):
                pending.append((condition, seed))
        except StaleRunError as error:
            stale.append(str(error))
    if stale:
        raise ValueError(
            "saved runs cannot be reused. Delete them (each .json and its "
            ".npz) to run again:\n- " + "\n- ".join(stale))
    return pending


def _run_pending(spec: ExperimentSpec, root: Path, pending: Sequence[tuple[Condition, int]], log_path: str) -> dict[tuple[str, int], str]:
    failures: dict[tuple[str, int], str] = {}
    worker_init = partial(init_worker, log_path)
    started = time.perf_counter()
    for number, (condition, seed) in enumerate(pending, start=1):
        logger.info("--- run %d/%d: %s, seed %d ---", number, len(pending),
                    condition.key, seed)
        run_started = time.perf_counter()
        try:
            ensure_run(spec, condition, seed, root, worker_init)
        except KeyboardInterrupt:
            logger.warning(
                "interrupted. Saved runs are kept: run again to resume.")
            raise
        except Exception as error:
            logger.error("run FAILED: %s, seed %d\n%s", condition.key, seed,
                         traceback.format_exc())
            failures[(condition.key, seed)
                     ] = f"{type(error).__name__}: {error}"
            continue
        elapsed = time.perf_counter() - started
        done = number
        logger.info("run done in %s. Elapsed %s, about %s left "
                    "(rough: assumes every run costs the average)",
                    _duration(time.perf_counter() - run_started),
                    _duration(elapsed),
                    _duration(elapsed / done * (len(pending) - done)))
    return failures


def _write_outputs(spec: ExperimentSpec, root: Path, failures: dict[tuple[str, int], str]) -> None:
    folder = root / spec.name
    records_of = _load_records(spec, root)
    complete = {condition.key: build_view(condition, records_of[condition.key])
                for condition in spec.conditions
                if len(records_of[condition.key]) == len(spec.seeds)}
    incomplete = [condition.key for condition in spec.conditions
                  if condition.key not in complete]

    all_records = [record for records in records_of.values()
                   for record in records]
    if all_records:
        for path in write_tables(folder / "tables", all_records):
            logger.info("wrote %s", path)
    _write_studies_csv(spec, folder / "tables" / "studies.csv")

    reports = folder / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    for key, view in complete.items():
        _write_text(reports / f"{key}.md", condition_report(view))
    for study in spec.studies:
        if all(condition.key in complete for condition in study.conditions):
            _write_text(reports / f"study_{study.name}.md",
                        study_report(study, _views_of(study.conditions, complete)))
        else:
            logger.warning("study %s skipped: it has incomplete conditions.",
                           study.name)
    logger.info("reports in %s", reports)

    if incomplete:
        logger.warning("incomplete conditions (no report): %s",
                       ", ".join(incomplete))
    for (key, seed), message in failures.items():
        logger.error("failed: %s, seed %d: %s", key, seed, message)
    logger.info("=== %s finished: %d failed run(s) ===",
                spec.name, len(failures))


def _load_records(spec: ExperimentSpec, root: Path) -> dict[str, list[RunRecord]]:
    records: dict[str, list[RunRecord]] = {}
    for condition in spec.conditions:
        fingerprint = run_fingerprint(spec, condition)
        found = [load_run(root, spec.name, condition, seed, fingerprint)
                 for seed in spec.seeds]
        records[condition.key] = [
            record for record in found if record is not None]
    return records


def _views_of(conditions: Sequence[Condition], views: dict[str, ConditionView]) -> dict[str, ConditionView]:
    return {condition.key: views[condition.key] for condition in conditions}


def _write_studies_csv(spec: ExperimentSpec, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["dataset", "study", "axis", "question",
                         "condition", "position"])
        for study in spec.studies:
            for position, condition in enumerate(study.conditions):
                writer.writerow([spec.name, study.name, study.axis.value,
                                 study.question, condition.key, position])


def _write_text(path: Path, text: str) -> None:
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def _duration(seconds: float) -> str:
    minutes, rest = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    return f"{minutes}m{rest:02d}s" if minutes else f"{rest}s"


def main(names: Sequence[str]) -> int:
    """Run the given datasets, or all of them when none is given.

    Returns
    -------
    int
        Process exit code: 0 when every run succeeded.
    """
    specs = discover_specs()
    unknown = [name for name in names if name not in specs]
    if unknown:
        print(f"unknown dataset(s): {', '.join(unknown)}. "
              f"Available: {', '.join(specs)}", file=sys.stderr)
        return 2
    failed = 0
    try:
        for name in names or list(specs):
            failed += run_experiment(specs[name])
    except KeyboardInterrupt:
        return 130
    return 1 if failed else 0
