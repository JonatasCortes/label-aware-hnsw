# Repository architecture

This document describes how the repository is laid out: every directory and file, what each one holds, and which parts may import which. It describes the structure only, not how the parts work together at run time.

---

## Contents

1. [Top level](#1-top-level)
2. [`src/core/`: the index](#2-srccore-the-index)
3. [`src/datasets/`: where vectors come from](#3-srcdatasets-where-vectors-come-from)
4. [`src/protocol/`: experiments as data](#4-srcprotocol-experiments-as-data)
5. [`experiments/`: the declarations](#5-experiments-the-declarations)
6. [`src/execution/`: running the experiments](#6-srcexecution-running-the-experiments)
7. [`src/analysis/`: metrics, statistics, figures](#7-srcanalysis-metrics-statistics-figures)
8. [`tests/`](#8-tests)
9. [`data/`: prepared datasets](#9-data-prepared-datasets)
10. [`results/`: everything the programs produce](#10-results-everything-the-programs-produce)
11. [Dependency rules](#11-dependency-rules)
12. [Naming rules](#12-naming-rules)

---

## 1. Top level

```
.
├── prepare.py              # program: download, embed and store the datasets
├── run.py                  # program: run the experiments, store raw results
├── plot.py                 # program: metrics, statistics, figures and reports
├── requirements.txt        # pinned dependencies
├── README.md
├── docs/                   # documentation
│
├── src/                    # the library
│   ├── core/               # the index; knows nothing about experiments
│   ├── datasets/           # dataset sources, base/query selections, insertion orders
│   ├── protocol/           # experiments as data, run specifications, fixed numbers
│   ├── execution/          # planning, running and storing jobs
│   └── analysis/           # metrics, statistics, figures, reports
│
├── experiments/            # one file per experiment: declarations only, no logic
├── tests/                  # mirrors src/ and experiments/
│
├── data/                   # prepared datasets (generated, not versioned)
└── results/                # raw results, derived tables, figures, reports, logs (generated, not versioned)
```

The three programs only parse arguments, set up logging and call one public function of a package; no logic lives in them. `src/` is a library of five packages. Each package's `__init__.py` re-exports its public names in `__all__`, and a module whose name starts with an underscore is private to its package.

---

## 2. `src/core/`: the index

The approximate nearest-neighbour index and its layer policy. It knows vectors, labels and graphs, and nothing about datasets, experiments or files. Seven public modules form the interface; six private modules hold the compiled algorithm.

| File | Holds |
|---|---|
| `__init__.py` | Public names: `HnswIndex`, `IndexConfig`, `SearchConfig`, `Metric`, `LabelAwarePolicy`, `LabeledVectors`, `SearchResult`, `BuildStats`, `GraphSnapshot`, `LayerLinks`, `warm_up`, and for other packages `kernel`, `parallel_kernel`, `prange`, `prepare_vectors` |
| `types.py` | Array type aliases and `LabeledVectors` (vectors with one class label each) |
| `config.py` | `IndexConfig` (dimension, metric, `M`, construction list size, layer-0 factor) and `SearchConfig` (`k`, `ef`) |
| `policy.py` | `LabelAwarePolicy`: the top layer of each node from its class, with its compiled drawing loop; usable alone, without a graph |
| `index.py` | `HnswIndex`: `add`, `search`, `search_from`, `snapshot`, `layer_sizes`, `build_stats`; and `warm_up`, which compiles every kernel |
| `results.py` | Layout of the counter arrays the kernels fill, and the read-only results built from them: `SearchResult`, `BuildStats` |
| `structure.py` | `GraphSnapshot` and `LayerLinks`: top layers, entry point, links per layer, layer-0 in-degree, unreachable nodes, with the compiled traversal behind them |
| `_jit.py` | The only import of the compiler; the `kernel` and `parallel_kernel` decorators and the location of the compiled-code cache |
| `_distance.py` | `Metric`, vector preparation per metric, and the one function that computes and counts distances |
| `_graph.py` | Array storage of the layered adjacency and its accessors |
| `_search.py` | Search primitives shared by insertion and queries: reusable workspace, binary heaps, best-first search in one layer, greedy descent |
| `_insert.py` | Insertion of a batch of nodes: candidate search, neighbour selection, link pruning |
| `_query.py` | Batches of queries: full search (descent then layer 0) or layer-0 search from given nodes |

Private imports go upward in this order: `_jit`, `types` and `results`; then `_distance` and `_graph`; then `_search`; then `_insert` and `_query`, which never import each other; then `index`.

---

## 3. `src/datasets/`: where vectors come from

Three kinds of named objects, each in a registry looked up by the names the experiments use: **sources** (a dataset, prepared once on disk or generated per replicate), **transformations** (which rows form the base and the queries) and **orders** (the insertion sequence of the base).

| File | Holds |
|---|---|
| `__init__.py` | Public names: `Dataset`, `Selection`, `Source`, `Transform`, `Order`, `source`, `source_names`, `prepare`, `transform`, `transform_names`, `order`, `order_names`, `tail_classes` |
| `dataset.py` | `Dataset` (vectors, labels, base/query split, fingerprint), `Selection` (chosen base and query rows), and shared label utilities: the definition of the tail, random ranks within each class |
| `store.py` | On-disk format of a prepared dataset: three arrays and a manifest written last, checksums, fingerprint, memory-mapped reading |
| `transforms.py` | Transformations and their registry: `all`, `stratified_classes` (one class per size stratum), `matched_long_tail` (exponential class sizes with a fixed total) |
| `orders.py` | Insertion orders and their registry: `random`, `rare_last`, `class_blocks` |
| `_registry.py` | The name-to-object table shared by the three registries |

`sources/` has one module per dataset plus private helpers:

| File | Holds |
|---|---|
| `sources/__init__.py` | `Source` (abstract: `is_ready`, `status`, `prepare`, `load`), `PreparedSource` (prepared once and read from disk; subclasses implement `assemble`), discovery of the source modules, and `prepare` |
| `sources/inaturalist.py` | iNaturalist 2018: streamed extraction of embeddings into shards, then assembly |
| `sources/places_lt.py` | Places-LT: parallel ranged extraction of two Places365 archives into parts, then assembly |
| `sources/cifar100.py` | CIFAR-100: embeddings of the official train and test splits |
| `sources/synthetic.py` | Gaussian classes generated from the data stream of each replicate |
| `sources/_embedding.py` | The DINOv2-small image model; the only module that imports the model and its libraries |
| `sources/_download.py` | A remote file read as a stream that reconnects and resumes, from any starting byte |
| `sources/_tar.py` | Reading the files of an uncompressed tar archive starting at any byte |

---

## 4. `src/protocol/`: experiments as data

The experiments described as values, the runs they expand into, and every number fixed in advance. It imports nothing from the rest of the repository, so declarations and listings load instantly.

| File | Holds |
|---|---|
| `__init__.py` | Public names: `Experiment`, `Condition`, `Measurement`, `FULL`, `RunSpec`, `BuildSpec`, `SimulationSpec`, `Streams`, `canonical_json`, `load_experiments`, and the module `constants` |
| `constants.py` | Every fixed number: index settings, `ef` grids, `k` values, stored exact answers, size ranges, query mixes `β`, reference and confirmatory points, margins, family level, hypothesis names, the round 2 settings, and the versions that enter job identity |
| `spec.py` | `Condition`, `Measurement`, `Experiment` and its expansion into `BuildSpec` and `SimulationSpec`; `Streams`, the three random streams of a run; canonical JSON |
| `registry.py` | `load_experiments`: imports every file of `experiments/`, checks them and returns them by priority |

---

## 5. `experiments/`: the declarations

One file per experiment, each defining `EXPERIMENT`, an `Experiment` whose `name` equals the file name. The files contain only literal values and import only from `src.protocol`. The folder is not a package: the registry reads each file by path.

| File | Experiment |
|---|---|
| `main_inaturalist.py` | X1, main experiment, with the round 1 confirmatory tests and the pilot builds |
| `imbalance_cifar100.py` | X2, three imbalance ratios of CIFAR-100-LT |
| `separation_synthetic.py` | X3, two calibrated class separations; holds the calibration procedure and its result |
| `classes_inaturalist.py` | X4a, subsets of 30 to 3,000 classes |
| `base_size_inaturalist.py` | X4b, measurements of the X1 builds after inserting part of the base; adds no build |
| `order_policy.py` | X5a, the policy alone under three insertion orders (simulation) |
| `order_index.py` | X5b, the full index under the two adverse orders |
| `sensitivity_m.py` | X6, `M` = 8 and 32 |
| `main_places_lt.py` | X7, Places-LT, round 2 |
| `policy_places_lt.py` | X7, the policy alone on Places-LT with the same random streams, for the manipulation check (simulation) |
| `fresh_inaturalist.py` | X8, new iNaturalist replicates 10 to 19, round 2 |

---

## 6. `src/execution/`: running the experiments

Turns the declarations into jobs, runs them and stores their raw outputs.

| File | Holds |
|---|---|
| `__init__.py` | Public names: `Settings`, `run_experiments`, `list_status`, `ExperimentStatus`, `make_plan`, `Plan`, `ConditionJob`, `RunJob`, and the readers `read_manifest`, `load_arrays`, `Status` |
| `plan.py` | Job types (`ConditionJob`, `RunJob`) and `make_plan`: identities, fingerprints, shared builds merged, memory and duration estimates, order of execution |
| `conditions.py` | Materialising a condition (its base and queries), its content identity, the exact answers and the entry-rank sample |
| `runs.py` | One build with all its searches, or one simulation of the policy alone |
| `storage.py` | Job folders on disk: atomic writes, manifest last, status, readers, and the plan record |
| `scheduler.py` | The order of work (conditions, simulations, builds), worker processes within a memory budget, recovery from dead workers, pilot report, manifest metadata |
| `revision.py` | The files that affect results, whether they differ from the last commit, and the code revision recorded in every manifest |

---

## 7. `src/analysis/`: metrics, statistics, figures

Reads stored results; never builds or searches an index.

| File | Holds |
|---|---|
| `__init__.py` | Public names: `Settings`, `run_analyses`, `list_analyses`, `all_analyses`, `Analysis`, `AnalysisStatus` |
| `load.py` | The catalogue (the recorded plan, typed) and which runs are complete; typed readers of conditions, builds and simulations; pairing of each run with the `α = 0` run of its replicate |
| `aggregation.py` | Class sizes, size ranges, the tail, and the query weights of every group and query mix |
| `queries.py` | Per-query metrics: recall (tie-aware), same-class and other-class recall, purity, entry rank and class of the entry node |
| `structure.py` | Metrics of the structure: promotion per class and layer, slope against class size, layer composition and coverage, layer-0 graph by size range, upper-layer memory |
| `contrasts.py` | Paired contrasts against `α = 0`: recall at equal cost, cost to reach a recall, differences and log ratios, per-class differences |
| `statistics.py` | Paired summaries and intervals, one-sided, non-inferiority and equivalence tests, Holm, relevance, power, weighted slope, class bootstrap |
| `tables.py` | The `Table` type and the derived tables: scoring each run once into rows, kept up to date incrementally |
| `analyses.py` | The registry of analyses, the `Context` they draw from, `list_analyses` and `run_analyses` |
| `reports.py` | Text reports: `confirmatory` (C1 to C4), `confirmatory_round_2` (C5 to C8) and `experiments` (every experiment's paired effects) |

`figures/` holds the figures F1 to F12, grouped by the tables they draw from:

| File | Holds |
|---|---|
| `figures/__init__.py` | Imports the three figure modules so their figures register |
| `figures/_plot.py` | Shared style and helpers: palette, panels, titles with a reading guide, legends outside the data, plain-number logarithmic axes, means with intervals over builds |
| `figures/mechanism.py` | F1 promotion by class size, F2 composition and coverage of the upper layers, F3 insertion order, F5 layer-0 graph |
| `figures/search.py` | F4 entry node, F6 recall against cost, F9 what the embedding allows |
| `figures/effects.py` | F7 regimes, F8 query mix, F10 conditions, F11 costs, F12 confirmatory tests |

---

## 8. `tests/`

Mirrors the packages; run in seconds on small data.

| Folder | Files |
|---|---|
| `tests/core/` | `test_index.py`, `test_policy.py`, `test_structure.py` |
| `tests/datasets/` | `test_selection.py` (transformations, orders, the tail), `test_sources.py`, `test_tar.py`, `test_places_lt.py` |
| `tests/protocol/` | `test_spec.py`, `test_registry.py` |
| `tests/experiments/` | `test_declarations.py`: the real declarations expand into the planned runs |
| `tests/execution/` | `test_execution.py` (end to end with worker processes); `workers.py`, stand-in jobs that crash on purpose |
| `tests/analysis/` | `test_metrics.py`, `test_statistics.py`, `test_analyses.py` (every analysis end to end) |

---

## 9. `data/`: prepared datasets

Created by `prepare.py`.

```
data/
├── <dataset>/              # one folder per prepared dataset
│   ├── vectors.npy         # float32, one unit-length row per vector
│   ├── labels.npy          # int64, one class per vector
│   ├── split.npy           # int8: 0 = base, 1 = query
│   └── manifest.json       # source, model, counts, checksums; written last
└── raw/                    # expensive intermediate results, reused by a new preparation
    ├── inaturalist/shards/             # shard_*.npz: embeddings and image names
    ├── places_lt/
    │   ├── Places_LT_train.txt         # the published lists, checked by SHA-256
    │   ├── Places_LT_test.txt
    │   └── chunks/                     # layout.json, and <split>_<part>.npz per 64 MiB part
    ├── cifar100/                       # embeddings_train.npz, embeddings_test.npz
    └── cifar-100-python/               # the downloaded CIFAR-100 images
```

The prepared datasets are `inaturalist`, `places_lt` and `cifar100`. The synthetic dataset is generated per replicate and has no folder.

---

## 10. `results/`: everything the programs produce

Created by `run.py` and `plot.py`.

```
results/
├── plan.json               # the plan last made: experiments, conditions, runs and fingerprints
├── conditions/<id>/        # one materialised condition: arrays.npz, manifest.json
├── jobs/<id>/              # one build or simulation: arrays.npz, manifest.json
├── derived/                # <table>.csv per kind of result, and sources.json
├── figures/                # <figure>.png or .svg
├── reports/                # <report>.md
├── logs/                   # run_<date>_<time>.log, one per execution of run.py
└── .cache/compiled/        # compiled machine code of the kernels
```

`<id>` is the identity of the job: a hash of its specification. A folder is complete when its `manifest.json` exists and names the expected fingerprint.

| Derived table | One row per |
|---|---|
| `quality` | measurement point, search (normal, no hierarchy, best entry), `ef`, `k` and query group |
| `entry` | measurement point and query group |
| `layers` | measurement point and upper layer |
| `graph` | measurement point and size range |
| `builds` | build |
| `promotion` | build or simulation, layer and size range |
| `policy` | build or simulation |
| `classes` | build and class |

---

## 11. Dependency rules

An arrow means "may import".

```
prepare.py ──► datasets
run.py     ──► protocol, execution
plot.py    ──► protocol, analysis

execution  ──► core, datasets, protocol
analysis   ──► datasets (labels only), protocol, execution.storage (readers and the plan record only)
datasets   ──► core.types
protocol   ──► nothing from this repository
core       ──► numpy, numba; nothing from this repository
experiments/*.py ──► protocol
```

- `core` and `protocol` import nothing else from the repository.
- `analysis` never imports the index: it works on stored arrays only, so figures can be redrawn without running anything.
- No package imports a private module of another package.
- The image model and its libraries are imported only inside `datasets.sources`, and only while embedding. `run.py` and `plot.py` work without them.
- There are no import cycles.

---

## 12. Naming rules

- Full words, no abbreviations, except the standard symbols `ef`, `k`, `M` and `alpha` for `α`.
- Private modules, functions and attributes start with an underscore.
- Compiled kernels sit in the module that uses them; a kernel shared within `core` sits in one of its private modules. Other packages compile their own loops only through `core.kernel` and `core.parallel_kernel`.
- An experiment file, its `name` and the name used on the command line are the same.
- Figures are named `F<number>_<subject>`; reports by their subject.
