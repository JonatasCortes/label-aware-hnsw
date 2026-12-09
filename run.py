"""Run the declared experiments and store their raw results.

Running again is always safe: complete jobs are skipped, interrupted ones run
again, and results of an older version stop the run until they are deleted.

A run refuses to start while files that affect results (code, declarations,
pinned libraries) differ from the last commit, so every stored result can be
traced to a commit; ``--allow-modified`` overrides this for trials. While it
runs, the log is also written to ``results/logs/`` and, on macOS, the
computer is kept from sleeping.
"""

import argparse
import logging
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from src.execution import Settings, list_status, run_experiments
from src.execution.revision import modified_files

ROOT = Path(__file__).resolve().parent
_FORMAT = "%(asctime)s %(levelname)s %(message)s"


def main() -> int:
    """Parse the arguments and run, list or dry-run the experiments.

    Returns
    -------
    int
        0 on success, 1 when a job failed, 2 on invalid arguments or
        uncommitted changes.
    """
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiments", nargs="*", metavar="EXPERIMENT",
                        help="experiments to run (default: all, in priority order)")
    parser.add_argument("--list", action="store_true", help="show experiments and their progress")
    parser.add_argument("--dry-run", action="store_true", help="show the jobs that would run")
    parser.add_argument("--pilot", action="store_true", help="run only the pilot builds")
    parser.add_argument("--workers", type=int, default=4, help="builds at the same time (default 4)")
    parser.add_argument("--memory-gb", type=float, default=10.0,
                        help="memory budget for concurrent builds (default 10)")
    parser.add_argument("--allow-modified", action="store_true",
                        help="run even if code or declarations differ from the last commit")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    arguments = parser.parse_args()
    if arguments.workers < 1 or arguments.memory_gb <= 0:
        parser.print_usage(sys.stderr)
        print("--workers and --memory-gb must be positive.", file=sys.stderr)
        return 2
    executing = not (arguments.list or arguments.dry_run)
    if executing and not arguments.allow_modified:
        modified = modified_files()
        if modified:
            print("these files differ from the last commit, so results could not be traced to it:\n  "
                  + "\n  ".join(modified)
                  + "\ncommit them, or pass --allow-modified for a trial run.", file=sys.stderr)
            return 2
    logging.basicConfig(level=logging.INFO, format=_FORMAT)
    settings = Settings(ROOT / "experiments", arguments.data_dir, arguments.results_dir,
                        arguments.workers, int(arguments.memory_gb * 2**30))

    if arguments.list:
        for entry in list_status(settings):
            experiment = entry.experiment
            print(f"{experiment.priority}  {experiment.name:24} {entry.done:4}/{entry.runs:<4} "
                  f"{'(droppable) ' if experiment.droppable else ''}{experiment.question}")
        return 0
    if executing:
        _log_to_file(arguments.results_dir)
        _keep_awake()
    try:
        failures = run_experiments(settings, tuple(arguments.experiments), arguments.pilot,
                                   arguments.dry_run)
    except KeyError as error:
        print(error.args[0], file=sys.stderr)
        return 2
    except RuntimeError as error:
        print(error, file=sys.stderr)
        return 1
    return 1 if failures else 0


def _log_to_file(results_dir: Path) -> None:
    """Copy the log to ``results/logs/run_<local time>.log``, so it survives a closed terminal."""
    directory = results_dir / "logs"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"run_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.log"
    handler = logging.FileHandler(path)
    handler.setFormatter(logging.Formatter(_FORMAT))
    logging.getLogger().addHandler(handler)
    logging.getLogger(__name__).info("log written to %s", path)


def _keep_awake() -> None:
    """On macOS, keep the computer awake until this process ends (idle sleep always; system sleep on power)."""
    if sys.platform != "darwin":
        return
    try:
        subprocess.Popen(["caffeinate", "-i", "-s", "-w", str(os.getpid())])
    except OSError:
        logging.getLogger(__name__).warning("caffeinate is unavailable; the computer may sleep")
        return
    logging.getLogger(__name__).info("keeping the computer awake while the run lasts")


if __name__ == "__main__":
    sys.exit(main())
