"""Compute metrics, statistics, figures and reports from the stored results.

Nothing is built or searched: everything comes from the jobs ``run.py``
stored. An analysis whose required jobs are incomplete is skipped with a
message naming them. Per-run metrics are kept in ``results/derived/`` and
reused, so drawing again is fast.
"""

import argparse
import logging
import sys
from pathlib import Path

from src.analysis import Settings, list_analyses, run_analyses

ROOT = Path(__file__).resolve().parent


def main() -> int:
    """Parse the arguments and list or produce the analyses.

    Returns
    -------
    int
        0 on success, 1 when an analysis failed or a named one was skipped,
        2 on invalid arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("analyses", nargs="*", metavar="ANALYSIS",
                        help="figures or reports to produce (default: all whose data are complete)")
    parser.add_argument("--list", action="store_true", help="show analyses and whether their data are complete")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--format", choices=("png", "svg"), default="png", help="image format of figures")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = Settings(arguments.results_dir, arguments.data_dir, arguments.format)
    try:
        if arguments.list:
            for state in list_analyses(settings):
                analysis = state.analysis
                ready = "ready" if state.ready else f"waiting for {len(state.missing) or len(state.unknown)}"
                print(f"{analysis.name:24} {','.join(analysis.hypotheses):22} {ready:18} {analysis.title}")
            return 0
        return 1 if run_analyses(settings, tuple(arguments.analyses)) else 0
    except KeyError as error:
        print(error.args[0], file=sys.stderr)
        return 2
    except (FileNotFoundError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
