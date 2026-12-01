"""Command line entry point of the experiments.

Examples, from the project root:

    python -m experiments.run synthetic --ratio 1000 --seeds 0
    python -m experiments.run synthetic --seeds 0-4 --set separation=0.4
    python -m experiments.run cifar100 --ratio 1 10 100 --seeds 0-9

Raw results go to ``results/<experiment>/<variant>/raw`` and the reports to
``results/<experiment>/<variant>``. The variant is ``default`` or the list of
``--set`` values, so different parameters never share saved runs. Runs that
are already saved are reused; add ``--force`` to repeat them.
"""

import argparse
import ast
import importlib
import time
from pathlib import Path

from experiments.runner import run_seed
from experiments.spec import ExperimentSpec
from experiments.storage import load_runs, ratio_tag
from experiments.summary import summarize


def parse_seeds(text: str) -> list[int]:
    """Parse seeds such as ``0-4``, ``0,2,5`` or ``0-2,7``."""
    seeds: list[int] = []
    for part in text.split(","):
        first, _, last = part.partition("-")
        seeds.extend(range(int(first), int(last or first) + 1))
    return seeds


def parse_ratios(items: list[str]) -> tuple[float | None, ...]:
    """Parse ratios; the word ``natural`` keeps the dataset unchanged."""
    return tuple(None if item == "natural" else float(item) for item in items)


def parse_params(items: list[str]) -> dict[str, object]:
    """Parse ``key=value`` pairs; values are Python literals when possible."""
    params: dict[str, object] = {}
    for item in items:
        key, separator, value = item.partition("=")
        if not separator:
            raise ValueError(f"expected key=value, got {item!r}.")
        try:
            params[key] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            params[key] = value
    return params


def variant_name(params: dict[str, object]) -> str:
    """Name the folder of a parameter set."""
    if not params:
        return "default"
    return "_".join(f"{key}={params[key]}" for key in sorted(params))


def load_spec(experiment: str, params: dict[str, object]) -> ExperimentSpec:
    """Import ``experiments.<experiment>.spec`` and call its ``build``."""
    module = importlib.import_module(f"experiments.{experiment}.spec")
    return module.build(**params)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", help="folder name inside experiments/")
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--ratio", nargs="+", default=None,
                        help="imbalance ratios, or 'natural'; defaults to the spec")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="parameter of the experiment's build function")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    params = parse_params(args.set)
    spec = load_spec(args.experiment, params)
    seeds = parse_seeds(args.seeds)
    ratios = spec.ratios if args.ratio is None else parse_ratios(args.ratio)
    root = args.results_dir / spec.name / variant_name(params)

    for ratio in ratios:
        for seed in seeds:
            started = time.perf_counter()
            run_seed(spec, ratio, seed, root / "raw", args.force)
            print(f"ratio={ratio_tag(ratio)} seed={seed} "
                  f"done in {time.perf_counter() - started:.0f}s", flush=True)
        records = load_runs(root / "raw", ratio, seeds)
        report = summarize(f"{spec.name} ({variant_name(params)}), ratio {ratio_tag(ratio)}",
                           records)
        (root / f"report_ratio_{ratio_tag(ratio)}.md").write_text(report)
        print(report)


if __name__ == "__main__":
    main()
