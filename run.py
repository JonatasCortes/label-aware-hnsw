"""Run the declared experiments and store their raw results.

Running again is always safe: complete jobs are skipped, interrupted ones run
again, and results of an older version stop the run until they are deleted.
"""

import argparse
import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / "results" / ".cache" / "compiled"))

from src.execution import Settings, list_status, run_experiments  # noqa: E402


def main() -> int:
    """Parse the arguments and run, list or dry-run the experiments.

    Returns
    -------
    int
        0 on success, 1 when a job failed, 2 on invalid arguments.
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
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    arguments = parser.parse_args()
    if arguments.workers < 1 or arguments.memory_gb <= 0:
        parser.print_usage(sys.stderr)
        print("--workers and --memory-gb must be positive.", file=sys.stderr)
        return 2
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = Settings(ROOT / "experiments", arguments.data_dir, arguments.results_dir,
                        arguments.workers, int(arguments.memory_gb * 2**30))

    if arguments.list:
        for entry in list_status(settings):
            experiment = entry.experiment
            print(f"{experiment.priority}  {experiment.name:24} {entry.done:4}/{entry.runs:<4} "
                  f"{'(droppable) ' if experiment.droppable else ''}{experiment.question}")
        return 0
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


if __name__ == "__main__":
    sys.exit(main())
