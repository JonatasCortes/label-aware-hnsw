# Label-Aware HNSW

An HNSW index whose layer assignment depends on the class of each vector, and the experiments that measure it. A parameter `α` shifts the random draw of each node's top layer by how common its class is: nodes of rare classes move up, nodes of common classes move down, and the layer sizes stay those of the standard HNSW. With `α = 0` the index is the standard HNSW.

The experiments test whether this helps queries of rare classes at equal search cost, what it costs the common ones, and how the effect depends on imbalance, class separation, the number of classes, the base size, the insertion order and `M`.

## Documentation

| Document | Read it for |
|---|---|
| [docs/LAHNSW.md](docs/LAHNSW.md) | The method, from nearest-neighbour search to HNSW to the label-aware HNSW, with worked examples |
| [docs/PROTOCOL.md](docs/PROTOCOL.md) | The study: question, expectations, datasets, experiments, metrics, statistics, and the confirmatory tests registered before their data existed |
| [docs/RESULTS.md](docs/RESULTS.md) | What the study found: the confirmatory tests, every expectation, and the conclusions |
| [docs/GRAPHICS.md](docs/GRAPHICS.md) | How to read each of the eleven figures |
| [docs/FUNCTIONING.md](docs/FUNCTIONING.md) | How the code works, from images to figures, and its optimisations |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Where everything is: directories, files, and which parts may import which |

## Requirements

- Python 3.14.
- Git: `run.py` records the commit of the code in every result and refuses to run with uncommitted changes.
- About 20 GB of free disk: 2 GB for the prepared datasets and their intermediate files, 14 GB for the results. The image archives are streamed and never stored.
- A GPU helps preparation: Apple silicon (MPS) or CUDA is used when available, otherwise the CPU.
- A network connection for preparation. iNaturalist streams about 130 GB, Places-LT about 27 GB.

## Supported systems

| System | Status |
|---|---|
| macOS | Supported. The study was run on an Apple silicon laptop under macOS. |
| Linux | Supported by the code (it handles the differences from macOS), but the study itself was not run on it. |
| Windows | **Not supported natively.** The scheduler imports Python's `resource` module, which exists only on Unix, so `run.py`, `plot.py` and the tests stop at import with `ModuleNotFoundError: No module named 'resource'`. Only `prepare.py` would start. Use WSL 2, where everything works as on Linux. |

The only behaviour that differs between macOS and Linux is sleep: on macOS, `run.py` keeps the computer awake while jobs remain; on Linux it does not, so prevent sleep yourself (see below).

## Setup

All commands are run from the repository root.

### macOS

1. Install Python 3.14, from [python.org](https://www.python.org/downloads/) or with Homebrew (`brew install python@3.14`), and Git (`xcode-select --install` provides it).
2. Create the environment and install the pinned dependencies:

   ```
   python3.14 -m venv .venv
   .venv/bin/pip install -r requirements.txt
   ```

3. Activate it in each new terminal: `source .venv/bin/activate`.

Preparation uses the Apple silicon GPU (MPS) automatically. A run keeps the computer awake by itself (with `caffeinate`), but closing the lid on battery may still put it to sleep; keep it on power for long runs.

### Linux

1. Install Python 3.14 with its `venv` module, and Git. If the distribution does not package 3.14 yet, use [pyenv](https://github.com/pyenv/pyenv) or [uv](https://docs.astral.sh/uv/) (`uv python install 3.14`).
2. Create the environment and install the pinned dependencies:

   ```
   python3.14 -m venv .venv
   .venv/bin/pip install -r requirements.txt
   ```

3. Activate it in each new terminal: `source .venv/bin/activate`.

Preparation uses an NVIDIA GPU when PyTorch detects CUDA, otherwise the CPU. A run does not keep the computer awake; on a laptop or desktop, start it under `systemd-inhibit` so the system does not sleep while it lasts:

```
systemd-inhibit --what=sleep:idle python run.py
```

### Windows (through WSL 2)

1. Install WSL 2 with an Ubuntu distribution: `wsl --install` in an administrator PowerShell, then restart.
2. Open the Ubuntu terminal and follow the Linux steps above inside it.
3. Clone the repository inside the Linux file system (for example under `~/`), not under `/mnt/c/`: the study writes many small files, and access to the Windows drive from WSL is much slower.
4. WSL cannot keep Windows awake: in Windows' power settings, set sleep to *Never* while a run lasts.

An NVIDIA GPU is visible inside WSL 2 when the Windows NVIDIA driver is installed; otherwise preparation uses the CPU.

The commands below assume the virtual environment is active; otherwise replace `python` with `.venv/bin/python`.

## Running the study

There are three programs, run from the repository root in this order. Each has `--help`, and each can be interrupted and run again: it continues where it stopped.

### 1. Prepare the datasets

```
python prepare.py --list          # every dataset and whether it is ready
python prepare.py                 # prepare all of them
python prepare.py places_lt       # or only some
```

This downloads the images, turns each one into a vector with the image model, and stores the vectors, labels and base/query split under `data/`. Expensive intermediate results (the embeddings, saved as they are computed) are kept under `data/raw/`, so an interruption loses little work and `--force` rebuilds a dataset from them in seconds.

| Dataset | Time, roughly | Notes |
|---|---|---|
| `cifar100` | minutes | 160 MB download |
| `places_lt` | about an hour | read in parallel from two Places365 archives |
| `inaturalist` | several hours | a single 130 GB stream |
| `synthetic` | none | generated per replicate at run time |

### 2. Run the experiments

```
python run.py --list              # every experiment and its progress
python run.py --dry-run           # what would run, without running it
python run.py                     # run everything that is not done
python run.py main_places_lt      # or only some experiments
```

Complete jobs are skipped, so running again after an interruption, or after adding an experiment, does only the missing work. The whole study is a little over a thousand jobs; with the default 4 workers it takes several hours. The log is printed and also written to `results/logs/`.

| Option | Meaning |
|---|---|
| `--workers N` | Builds at the same time (default 4) |
| `--memory-gb G` | Memory budget shared by the builds running at once (default 10) |
| `--pilot` | Run only the pilot builds, to check timing and memory |
| `--allow-modified` | Run even if code or declarations differ from the last commit (for trials only) |
| `--results-dir`, `--data-dir` | Other locations than `results/` and `data/` |

Two safeguards may stop a run before it starts:

- **Uncommitted changes.** `run.py` refuses to run while the code, the experiment declarations or `requirements.txt` differ from the last commit, so every result can be traced to a commit. Commit first, or use `--allow-modified` for a trial.
- **Outdated results.** If stored results were produced by an older version of the index or the protocol, the run stops and lists their folders. Delete them to have them computed again.

### 3. Produce figures and reports

```
python plot.py --list             # every analysis and whether its data are complete
python plot.py                    # all analyses whose data are complete
python plot.py promotion confirmatory
python plot.py --format svg
```

Figures are written to `results/figures/` and reports to `results/reports/`. Nothing is built or searched: everything comes from the stored results. Metrics of each run are computed once and kept in `results/derived/`, so drawing again takes seconds. An analysis whose experiments are not complete is skipped, with a message saying what is missing; it never draws partial data.

## Tests

```
python -m pytest
```

They run in about half a minute on small generated data and need no prepared dataset.
