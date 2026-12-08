"""Prepare the datasets: download, embed and store them under the data folder.

Run ``python prepare.py --list`` to see every dataset and whether it is
ready. Preparation is resumable: expensive intermediate results (downloads,
embeddings) are kept under ``<data-dir>/raw/`` and reused.
"""

import argparse
import logging
import sys
from pathlib import Path

from src.datasets import prepare, source, source_names


def main() -> int:
    """Parse the arguments and prepare the requested datasets.

    Returns
    -------
    int
        0 on success, 1 when a dataset failed, 2 on invalid arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datasets", nargs="*", metavar="DATASET",
                        help="datasets to prepare (default: all)")
    parser.add_argument("--list", action="store_true", help="show datasets and their status")
    parser.add_argument("--force", action="store_true",
                        help="prepare again even when an up-to-date copy exists")
    parser.add_argument("--data-dir", type=Path, default=Path("data"),
                        help="where prepared datasets are written (default: data/)")
    arguments = parser.parse_args()
    unknown = sorted(set(arguments.datasets) - set(source_names()))
    if unknown:
        parser.print_usage(sys.stderr)
        print(f"unknown datasets: {', '.join(unknown)}; known: {', '.join(source_names())}",
              file=sys.stderr)
        return 2

    if arguments.list:
        for name in source_names():
            found = source(name)
            print(f"{name:12} {found.status(arguments.data_dir)}\n{'':12} {found.description}")
        return 0
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    failed = prepare(tuple(arguments.datasets), arguments.data_dir, arguments.force)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
