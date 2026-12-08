# Label-Aware HNSW

An HNSW index whose layer assignment depends on the class of each vector, and the experiments that measure it. A parameter `α` shifts the random draw of each node's top layer by its class frequency: nodes of rare classes move up, nodes of frequent classes move down, and the layer sizes stay those of the standard HNSW. With `α = 0` the index is the standard HNSW.

The experiments test whether this helps queries of rare classes at equal search cost, what it costs the frequent ones, and how the effect depends on imbalance, class separation, the number of classes, the base size, the insertion order and `M`.

## Documentation

- [docs/PLANNING.md](docs/PLANNING.md): the scientific plan, covering hypotheses, datasets, experiments, metrics, statistics and the decision rules fixed before running.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): how the repository is organised, what each package does and how data flows from datasets to figures.

## Setup

Python 3.14 is required:

```
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Usage

Three programs at the root, each with `--help`:

```
python prepare.py            # download, embed and store the datasets under data/
python run.py                # run every experiment; complete jobs are skipped, so it can be resumed
python plot.py               # figures and reports under results/, from the stored results
```

`python run.py --list` shows the progress of each experiment. `python plot.py --list` shows which analyses have complete data.

Tests: `python -m pytest` from the root.
