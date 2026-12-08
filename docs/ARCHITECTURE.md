# Label-Aware HNSW — Repository Architecture

This document describes how the repository is organised: what each part does, what it may depend on, how data flows from raw datasets to figures, and the conventions every file follows. It is written for a reader who knows nothing about the project. The scientific content (what is measured and why) is in [PLANNING.md](PLANNING.md); this document only explains how the software that carries it out is structured.

---

## Table of contents

1. [Purpose and scope](#1-purpose-and-scope)
2. [Repository layout](#2-repository-layout)
3. [Entry points](#3-entry-points)
4. [Packages and modules](#4-packages-and-modules)
5. [Dependency rules](#5-dependency-rules)
6. [Data flow and files on disk](#6-data-flow-and-files-on-disk)
7. [Resumable execution and safe writing](#7-resumable-execution-and-safe-writing)
8. [Parallelism and memory](#8-parallelism-and-memory)
9. [Determinism and randomness](#9-determinism-and-randomness)
10. [Code conventions](#10-code-conventions)
11. [Tests](#11-tests)
12. [Extending the repository](#12-extending-the-repository)
13. [Glossary](#13-glossary)

---

## 1. Purpose and scope

The repository contains:

- **the index**: an HNSW (Hierarchical Navigable Small World) graph for approximate nearest-neighbour search, whose layer assignment depends on the class of each vector through a parameter `α` (with `α = 0` it is the standard HNSW). The algorithm is fixed;
- **dataset preparation**: turning public image collections into labelled embedding files, and generating synthetic data;
- **experiment execution**: building indexes under many conditions, running searches and storing raw results;
- **analysis**: computing metrics, statistics and figures from the stored results.

Three command-line programs at the root are the only way a user interacts with it.

---

## 2. Repository layout

```
.
├── prepare.py              # CLI: prepare datasets (download, embed, store)
├── run.py                  # CLI: run experiments, store raw results
├── plot.py                 # CLI: analyses, statistics, figures
├── requirements.txt        # pinned dependencies
├── README.md               # what the project is and how to run it
├── docs/
│   ├── PLANNING.md         # scientific plan
│   └── ARCHITECTURE.md     # this document
│
├── src/
│   ├── core/               # the index (no knowledge of experiments)
│   ├── datasets/           # dataset sources and transformations
│   ├── protocol/           # experiments as data, run specs, seeds, fixed numbers
│   ├── execution/          # job planning, running, storage
│   └── analysis/           # metrics, statistics, figures
│
├── experiments/            # one file per experiment (pure declarations)
├── tests/                  # mirrors src/
│
├── data/                   # prepared datasets and raw/ intermediates (generated, not versioned)
└── results/                # raw results, derived tables, figures (generated)
```

`data/` and `results/` are created by the programs and excluded from version control.

---

## 3. Entry points

The three programs are plain scripts at the root, run as `python <name>.py`. Each has `--help`, a flat list of options (no sub-commands), and returns exit code 0 on success, 1 when any job failed, 2 on invalid arguments. Each one only parses arguments, configures logging, and calls one public function of a package; no logic lives in the scripts.

### 3.1 Why `prepare.py` and not `setup.py`

A file named `setup.py` at the root of a Python project is, by long convention, the build script of the package: `pip install .` and many tools execute it automatically. A data-preparation script with that name would be run by accident (downloading tens of gigabytes during an install) and would confuse anyone who reads it as packaging. The repository is not packaged (the programs run from the root, dependencies are pinned in `requirements.txt`); data preparation lives in `prepare.py`.

### 3.2 `prepare.py`

```
python prepare.py [DATASET ...] [--list] [--force] [--data-dir PATH]
```

| Option | Meaning |
|---|---|
| `DATASET ...` | Datasets to prepare (default: all registered) |
| `--list` | Show registered datasets, their status (prepared or not) and size |
| `--force` | Prepare again even if an up-to-date copy exists |
| `--data-dir` | Where prepared datasets are written (default `data/`) |

Preparation is resumable: an interrupted embedding extraction continues from its last saved shard, and expensive intermediate results are kept under `<data-dir>/raw/` (Section 6.1). Heavy dependencies (the image model and its libraries) are imported only here. `--list` also shows generated datasets, which need no preparation.

### 3.3 `run.py`

```
python run.py [EXPERIMENT ...] [--list] [--dry-run] [--pilot]
              [--workers N] [--memory-gb G] [--results-dir PATH] [--data-dir PATH]
```

| Option | Meaning |
|---|---|
| `EXPERIMENT ...` | Experiments to run (default: all, in priority order) |
| `--list` | Show experiments, their question, number of jobs and how many are done |
| `--dry-run` | Print the jobs that would run, with estimated memory, without running |
| `--pilot` | Run the pilot jobs declared by each experiment and print timing and memory |
| `--workers N` | Number of worker processes (default 4) |
| `--memory-gb G` | Memory budget for concurrent jobs (default 10) |
| `--results-dir` | Results root (default `results/`) |
| `--data-dir` | Prepared datasets (default `data/`) |

Running again is always safe: finished jobs are skipped (Section 7).

### 3.4 `plot.py`

```
python plot.py [ANALYSIS ...] [--list] [--results-dir PATH] [--data-dir PATH] [--format png|svg]
```

| Option | Meaning |
|---|---|
| `ANALYSIS ...` | Figures or reports to produce (default: all whose data are complete) |
| `--list` | Show analyses, the hypothesis each one addresses and whether its data are complete |
| `--results-dir` | Results root (default `results/`) |
| `--data-dir` | Prepared datasets, read for labels (default `data/`) |
| `--format` | Image format of figures |

An analysis whose input jobs are incomplete is skipped with a message naming the missing jobs; it never draws partial data silently.

---

## 4. Packages and modules

Modules whose name starts with an underscore are private to their package. Each package's `__init__.py` re-exports its public names and declares them in `__all__`; nothing else is imported from outside the package.

### 4.1 `src/core/` — the index

Knows vectors, labels and graphs; knows nothing about datasets, experiments or files.

Each file holds one responsibility; a helper or kernel used by a single module lives in that module instead of a file of its own. Seven public modules form the interface and six private modules hold the compiled algorithm.

| File | Responsibility |
|---|---|
| `__init__.py` | Public names: `HnswIndex`, `IndexConfig`, `SearchConfig`, `Metric`, `LabelAwarePolicy`, `LabeledVectors`, `SearchResult`, `BuildStats`, `GraphSnapshot`, `LayerLinks`, `warm_up`; and, for other packages that compile their own loops or compare distances, `kernel`, `parallel_kernel`, `prange` and `prepare_vectors` |
| `types.py` | Array type aliases and `LabeledVectors` (vectors plus one class label per vector) |
| `config.py` | `IndexConfig` (dimension, metric, `M`, construction list size, layer-0 factor) and `SearchConfig` (neighbours returned, list size `ef`) |
| `policy.py` | `LabelAwarePolicy`: draws the top layer of each node from its class (formula in PLANNING.md §3.2), with its compiled drawing loop. Usable alone, without a graph, for policy simulations |
| `index.py` | `HnswIndex`, the facade: `add`, `search`, `search_from`, `snapshot`, `layer_sizes`, `build_stats`; and `warm_up`, which compiles every kernel |
| `results.py` | Layout of the counter arrays the kernels increment, and the read-only views returned to callers: `SearchResult` (ids, distances, layer-0 entry node, descent and layer-0 counters per query) and `BuildStats` |
| `structure.py` | `GraphSnapshot` and `LayerLinks`: top layer per node, entry point, links of layers ≥ 1 (and of layer 0 on request), layer-0 in-degree, nodes unreachable from the entry point, with the compiled breadth-first traversal behind it |
| `_jit.py` | The only place that imports the compiler; defines the `kernel` and `parallel_kernel` decorators |
| `_distance.py` | `Metric`, vector preparation for each metric, and the single function that computes and counts distances |
| `_graph.py` | Array storage of the layered adjacency and its accessors |
| `_search.py` | Search primitives shared by construction and queries: preallocated workspace, binary heaps, best-first search inside one layer, greedy descent |
| `_insert.py` | Construction: insertion of a batch of nodes, neighbour selection heuristic, link pruning |
| `_query.py` | Answering: a batch of queries with descent and layer-0 search, or layer-0 search from given start nodes; per-phase counters |

`_search.py` is the only module both drivers (`_insert.py` and `_query.py`) depend on; neither driver imports the other. The private import graph is `_jit`, `types` and `results` at the bottom, then `_distance` and `_graph`, then `_search`, then `_insert` and `_query`, then `index`.

Public surface of `HnswIndex`:

| Method | Returns | Notes |
|---|---|---|
| `add(vectors, labels)` | ids assigned | Batches can be of any size; the result does not depend on how the base is split into batches |
| `search(queries, config)` | `SearchResult` | Normal search. Records, per query, the layer-0 entry node, the descent cost (distance computations and expansions per upper layer) and the layer-0 cost, separately |
| `search_from(queries, starts, config)` | `SearchResult` | Layer-0 search starting from given nodes, no descent. Used for the no-hierarchy and best-entry controls |
| `snapshot()` | `GraphSnapshot` | Read-only copy of the structure |
| `layer_sizes()` | tuple of int | Nodes per layer |
| `build_stats` | `BuildStats` | Accumulated construction counters |

Counting rule: every distance is computed in one function, which is the only place where distances are counted. Structure statistics (in-degree, reachability) do not touch the counters.

### 4.2 `src/datasets/` — dataset sources and transformations

Makes datasets available and decides which of their rows an experiment uses and in which order. Three kinds of named objects, each looked up by the name experiments use:

- a **source** makes one dataset available (prepared once on disk, or generated per replicate) and opens it as a `Dataset`: vectors, labels, a base/query split and a fingerprint;
- a **transformation** chooses the base and query rows of a `Dataset` (a `Selection` of dataset ids);
- an **order** gives the insertion sequence of the selected base.

Transformations and orders read only labels and the split, never vectors, so they are instantaneous even on the memory-mapped iNaturalist vectors. All their randomness comes from the generator passed in (the data or order stream of the replicate, Section 9).

| File | Responsibility |
|---|---|
| `__init__.py` | Public names: `Dataset`, `Selection`, `Source`, `Transform`, `Order`, `source`, `source_names`, `prepare`, `transform`, `transform_names`, `order`, `order_names`, `tail_classes` |
| `dataset.py` | `Dataset` and `Selection`, and the label utilities shared by the modules below: `tail_classes` (the single definition of the tail, also used by the analyses) and random ranks within each class |
| `store.py` | On-disk format of a prepared dataset (Section 6.1): atomic writes, manifest written last, checksums, fingerprint, memory-mapped reading |
| `transforms.py` | The transformations and their registry: `all` (the whole split), `stratified_classes` (one class per size stratum, PLANNING.md §5.6), `matched_long_tail` (exponential profile with matched total size, PLANNING.md §5.2) |
| `orders.py` | The insertion orders and their registry: `random`, `rare_last`, `class_blocks` (PLANNING.md §5.5). Each is a function `(base labels, generator) → permutation` |
| `_registry.py` | Name-to-object table shared by sources, transformations and orders, with errors that list the known names |
| `sources/__init__.py` | `Source` (abstract: `is_ready`, `status`, `prepare`, `load`), `PreparedSource` (prepared once, read from disk; subclasses only implement `assemble`), discovery of the source modules, and `prepare` for `prepare.py` |
| `sources/inaturalist.py` | iNaturalist 2018: resumable streamed extraction of embeddings into shards, then assembly (rows sorted by image path, species from the path, 3 queries per species held out with a fixed seed) |
| `sources/cifar100.py` | CIFAR-100: embeddings of the official train (base) and test (query) splits. The long tail is not made here but by `matched_long_tail`, per replicate |
| `sources/synthetic.py` | Gaussian classes generated from the data stream of each replicate (parameter `spread`); the long tail is again `matched_long_tail`, exactly as for CIFAR-100 |
| `sources/_embedding.py` | DINOv2-small wrapper; the only module that touches the image model and its libraries, imported only when an embedder is created |
| `sources/_download.py` | A remote file read as a stream that reconnects and resumes after dropped connections |

**Why this granularity.** The three transformations and the three orders are short functions of the same shape, so each kind lives in one module with its registry instead of a package with one file per function; adding one is adding a decorated function. Each source, in contrast, is a self-contained unit (a download protocol, an embedding procedure, a split rule), so sources stay one module each, and adding a dataset is adding a module. `_download.py` has a single user but a responsibility of its own (resumable HTTP); `_embedding.py` is shared by both image sources.

**Why synthetic data are a source.** A synthetic dataset is drawn with all classes of equal size and then shaped by the same `matched_long_tail` transformation as CIFAR-100, so the two experiments on controlled data share one code path and differ only in where the vectors come from.

### 4.3 `src/protocol/` — experiment description

Experiments described as data, the runs they expand into, and every number the plan fixes. The package imports nothing else from the repository (not even `core`, whose import loads the compiler), so experiment declarations, `run.py --list` and `plot.py` read it instantly. Names of datasets, transformations and orders are plain strings here; the execution checks them against the registries of `datasets`.

| File | Responsibility |
|---|---|
| `__init__.py` | Public names: `Experiment`, `Condition`, `Measurement`, `FULL`, `RunSpec`, `BuildSpec`, `SimulationSpec`, `Streams`, `canonical_json`, `load_experiments`, and the module `constants` |
| `constants.py` | Every number of PLANNING.md written once: index settings (metric, `M`, `efC`, layer-0 factor), search grids (`EF_GRID`, the reduced grid of prefix measurements, `KS`, `MAX_RETURNED`), stored exact answers and entry-rank sample size, size ranges, `β` values, reference and confirmatory `ef`, target recalls, margins, family level, hypothesis identifiers, and `PROTOCOL_VERSION` / `CORE_VERSION` |
| `spec.py` | `Condition` (dataset, transformation and their parameters); `Measurement` (fraction of the base inserted, `ef` grid, whether the controls run); `Experiment` (question, hypotheses, priority, conditions, replicate count per `α`, `M` values, orders, measurements, pilot `α` values, droppable flag, kind: index or policy simulation) and its expansion into `BuildSpec` / `SimulationSpec`, one per run; `Streams`, the derivation of the three random streams of a run (Section 9); canonical JSON, the basis of job identity |
| `registry.py` | `load_experiments`: imports every `experiments/*.py`, checks that each defines `EXPERIMENT` with the file's name, reports all problems at once, returns the experiments by priority |

**Why this granularity.** Fixed grids and version constants are the same kind of thing (numbers frozen by the plan), so they share `constants.py`. The derivation of streams is about thirty lines and exists to give each run its seeds, so it lives with the run specs in `spec.py`. Discovery stays separate because it touches files and imports code, which the specification types never do.

**Runs, not jobs.** An experiment expands into specs: pure values describing one build or one simulation. Turning specs into jobs (identity with versions and dataset fingerprints, dependencies, memory estimates, scheduling) is the work of `execution`. A `BuildSpec` has two keys: `key` (everything, including measurements) and `build_key` (the index alone). Builds with the same `build_key` in different experiments are one index; the execution runs it once with the union of their measurements. This is how the base-size study (X4b) reuses the main builds: it declares the same builds with prefix measurements only, and adds no build.

**Parameters.** Condition parameters are frozen at construction and whole numbers become integers (`10.0` and `10` are the same condition), so equal declarations always produce equal identities.

### 4.4 `experiments/` — experiment declarations

One file per experiment, each defining a module-level `EXPERIMENT: Experiment` whose `name` equals the file name. These files contain no logic: only literal values passed to the `Experiment` constructor, and they import only from `src.protocol` (types and `constants`). The eight files are the experiments of PLANNING.md §5.6:

| File | Experiment |
|---|---|
| `main_inaturalist.py` | X1, with the confirmatory tests and the pilot builds |
| `order_policy.py` | X5a, policy simulation (kind `simulation`) |
| `imbalance_cifar100.py` | X2, three ratios of the matched long tail |
| `separation_synthetic.py` | X3, two calibrated spreads |
| `base_size_inaturalist.py` | X4b, prefix measurements on X1 builds (adds no build) |
| `classes_inaturalist.py` | X4a, stratified class subsets |
| `order_index.py` | X5b, adverse orders on the full index |
| `sensitivity_m.py` | X6, droppable |

**Why outside `src/`.** `src/` is the library: code that other code imports. The declarations are the opposite: content that the library reads, like configuration files, and that nothing imports. Keeping them apart means changing what is run never touches what runs it, and the folder is not a package (no `__init__.py`): `load_experiments` reads each file by path. They are Python rather than YAML or JSON so the type checker and the constructors validate them, and so they can name the constants of the plan instead of repeating numbers.

**Values decided outside the plan's text.** The two spreads of the synthetic dataset (PLANNING.md §11, point 2) were calibrated once, on seeds no replicate uses, by bisection on the macro normalised purity@10 of exact cosine search; the procedure and its result are written in `separation_synthetic.py`, and a test recomputes both purities. Fallbacks of the decision rules (PLANNING.md §5.8: fewer replicates, a 2,000-class subset) are applied by editing the declaration, which changes the affected job identities.

### 4.5 `src/execution/` — running experiments

Turns the declared experiments into jobs, runs them and stores their raw results.

| File | Responsibility |
|---|---|
| `__init__.py` | Public names: `Settings`, `run_experiments`, `list_status`, `ExperimentStatus`, `make_plan`, `Plan`, `ConditionJob`, `RunJob`, and the readers `read_manifest`, `load_arrays`, `Status` |
| `plan.py` | Job types and the plan. `ConditionJob` (one materialised condition, identified by its content) and `RunJob` (one build or simulation, with identity, fingerprint, estimated memory and relative cost). `make_plan` always plans **every** declared experiment, checks dataset, transformation and order names, merges builds with the same `build_key` (uniting their measurements), and orders runs by priority and then by decreasing cost; a selection of experiments only filters the plan, so identities never depend on what a command names |
| `conditions.py` | Materialising a condition (dataset with the data stream, then its transformation), its content identity, exact answers (top-100 with distances, top-10 within the query's class), the shared entry-rank sample, and the distance function every stored distance comes from |
| `runs.py` | Executing a run. Both kinds share the preparation (dataset, selected ids, permutation from the order stream, labels in insertion order). A build inserts the base, stops at each measurement point, records the structure, runs one descent per query and then every `ef` from that entry node, plus the controls; a simulation draws the layers of the policy alone and counts promoted nodes per class and layer |
| `storage.py` | Job folders on disk (Section 7): atomic writes, manifest last, status (missing, complete, stale), the readers used by the analysis, and the plan record `results/plan.json` |
| `scheduler.py` | Orchestration: plan (and record the plan for the analysis), refuse stale results, conditions, simulations, then builds in worker processes within the memory budget; pilot report; manifest metadata (versions, code revision, libraries, machine, time, peak memory) |

**Why this granularity.** Job types exist only to be planned and scheduled, so they live with the plan instead of a `jobs.py` of their own. Exact search is the ground truth of a condition (and of a prefix, which `runs.py` asks for), so it lives in `conditions.py`; it needs no compiled kernel, because blocked matrix products followed by a float64 re-ranking of the candidates are fast and exact. Builds and simulations share their whole preparation, so they share `runs.py`. Storage and scheduling are separate responsibilities (disk format, processes) and keep their own modules.

**Consistent distances.** Exact search ranks candidates with float32 matrix products and recomputes their distances in float64 (ties broken by id); every stored distance (exact answers, entry nodes, entry-rank sample) comes from the same float64 function, so equal pairs always get equal stored values and the `1 + 10⁻⁶` tolerance of tie-aware recall is not defeated by rounding. Distances of the answers returned by the index are not stored: a returned id is either in the stored exact top-100, whose distances are stored, or at least as far as the 100th, so recall@k for `k ≤ 10` needs nothing more. This halves the size of a build.

### 4.6 `src/analysis/` — metrics, statistics, figures

Reads stored results and never builds an index. It finds the jobs of each experiment through the plan the execution wrote (`results/plan.json`), scores each complete run once into derived tables, and draws every figure and report from those tables.

| File | Responsibility |
|---|---|
| `__init__.py` | Public names: `Settings`, `run_analyses`, `list_analyses`, `all_analyses`, `Analysis`, `AnalysisStatus` |
| `load.py` | The **catalogue** (the plan as typed records: experiments, conditions, runs with fingerprints and `ef` grids) and whether each run is complete; typed readers of conditions (with the dataset's labels, checked against its fingerprint), builds (one `MeasurementData` per measurement point, with the exact answers of that point) and simulations; pairing of every run with the `α = 0` run of the same replicate |
| `aggregation.py` | Who counts and how much (PLANNING.md §7.4): class sizes of the inserted base, size ranges, the tail, and the aggregates (group × weighting `n_c^β / m_c`, micro and macro for every group, every `β` for all queries) as one weight matrix; weighted means (over eligible queries only), counts and weighted medians |
| `queries.py` | Per-query metrics from ids (§7.2, §7.4): tie-aware recall, same-class and other-class recall with their eligibility, purity difference, embedding ceiling, entry rank (exact in the top-100, estimated from the shared sample outside), entry in the top-100, same-class entry |
| `structure.py` | Metrics of the structure (§7.1, §7.3): promoted nodes per class and layer, intended promotion with final counts, pooled promotion by size range, elasticity, the simulated band, layer composition (size, coverage and its ceiling, effective classes), replay of the running multipliers and the capped mass, layer-0 graph by size range, upper-layer memory |
| `statistics.py` | Statistics over builds (§9): paired summaries with t intervals and `d_z`, one-sided superiority, non-inferiority and equivalence (TOST) p-values, Holm, relevance against a margin, significance threshold and detectable effect, weighted slope, descriptive class bootstrap |
| `contrasts.py` | Paired contrasts of each `α` against `α = 0` (§7.5): quality at matched cost (log-cost interpolation, running maximum, no extrapolation), cost at a recall target, plain differences and log ratios of any table column, per-class differences |
| `tables.py` | The `Table` type (columns by name, filters, grouping, CSV) and the derived tables of Section 6.4: scoring one build or simulation into rows of every table, computed once per run and updated incrementally |
| `analyses.py` | The registry of analyses (each with the experiments it requires and those it uses when complete), the `Context` an analysis draws from, `list_analyses` and `run_analyses` |
| `reports.py` | `confirmatory.md` (C1–C4 with Holm, relevance, power at the observed spread, the M1 manipulation check, per-class analyses) and `experiments.md` (paired effects of every complete experiment) |
| `figures/` | F1–F12 of PLANNING.md §8 in three modules by what they draw from: `mechanism.py` (F1, F2, F3, F5), `search.py` (F4, F6, F9), `effects.py` (F7, F8, F10, F11, F12); `_plot.py` holds the style (palette by the job of each colour, faded thin data) and the drawing helpers they share |

**Why this granularity.** The first design had twenty-five files (thirteen modules, a `figures/` package with one module per figure); there are fifteen. Entry and retrieval metrics are both per-query scores computed from the same ids and exact answers, so they share `queries.py`. Size ranges, the tail and weights decide together which queries count and how much, so they are one module (`aggregation.py`), used by the query and the structure metrics alike. Matched-cost interpolation is used only to build paired contrasts, so it lives in `contrasts.py` with them. The compiled kernels foreseen for scoring are not needed: every metric is a vectorised comparison of id arrays (an iNaturalist build scores in about one second), and the analysis does not import the compiler. Figures are grouped by the table they draw from, three modules of four or five figures, rather than twelve files that would repeat the same loading code; a figure is one decorated function. The registry and the orchestration of analyses are one responsibility (`analyses.py`), distinct from the reports and figures that register into it.

**How the analysis finds its jobs.** Planning needs the index code (exact search identifies conditions by content), which the analysis must not import. The execution therefore writes the plan it made to `results/plan.json` every time it plans, even for `run.py --list`; the analysis reads it as the catalogue. A run is used only when its folder is complete for the fingerprint in the plan, so results of an older version are never mixed in.

## 5. Dependency rules

Arrows mean "may import".

```
prepare.py ──► datasets
run.py     ──► protocol, execution
plot.py    ──► protocol, analysis

execution  ──► core, datasets, protocol
analysis   ──► datasets (labels only), protocol, execution.storage (readers and the plan record only)
datasets   ──► core.types
protocol   ──► (nothing from this repository)
core       ──► numpy, numba (nothing from this repository)
experiments/*.py ──► protocol (and nothing else)
```

Rules:

- `core` never imports from any other package of the repository.
- `analysis` never imports `core` index code: it works only on stored arrays. This guarantees that figures can be redrawn without running anything and that a change in the index cannot silently change an analysis.
- No package imports a private (`_`) module of another package.
- Heavy optional libraries (image model, its framework, image decoding) are imported only inside the functions of `datasets.sources` that embed images, and only when `prepare.py` needs them. `run.py` and `plot.py` work without them.
- Cycles are forbidden; the import graph above is a tree plus the shared leaf `core.types`. `protocol` is a leaf: it imports nothing from the repository.

---

## 6. Data flow and files on disk

```
raw images / generator
      │  prepare.py
      ▼
data/<dataset>/                     prepared dataset
      │  run.py: ConditionJob
      ▼
results/conditions/<id>/            base and query ids, exact neighbours
      │  run.py: BuildJob / SimulationJob
      ▼
results/jobs/<id>/                  raw per-build or per-simulation outputs
results/plan.json                   the plan: runs of each experiment, fingerprints
      │  plot.py: load + metrics
      ▼
results/derived/<table>.csv         long-format tables (cache, recomputable)
      │  plot.py: figures, reports
      ▼
results/figures/, results/reports/
```

### 6.1 `data/<dataset>/` and `data/raw/<dataset>/`

| File | Content |
|---|---|
| `vectors.npy` | float32, one row per vector, unit length, memory-mapped when read |
| `labels.npy` | int64, one label per vector |
| `split.npy` | int8: 0 = base, 1 = query |
| `manifest.json` | source, embedding model, split seed and other preparation details, counts (vectors, dimension, classes, base, queries), SHA-256 of the three arrays; written last |

Row numbering is fixed by the source and does not depend on how raw data were obtained (iNaturalist rows are sorted by image path). The **fingerprint** of a prepared dataset is a hash of its three checksums; it enters the identity of every job that uses the dataset, so preparing a dataset again with different content marks those jobs as stale.

`data/raw/<dataset>/` keeps the expensive intermediate results of a preparation: the iNaturalist embedding shards (`shards/shard_*.npz`, with image names) and the CIFAR-100 embeddings of each split (`embeddings_<split>.npz`), next to the downloaded CIFAR-100 images. `prepare.py --force` rebuilds the prepared dataset from them in seconds without embedding again; deleting them forces a new extraction.

### 6.2 `results/conditions/<id>/`

One directory per distinct materialised condition, named by its content identity (dataset fingerprint and selected ids, plus the versions). Replicates whose data stream does not change the selection share one directory: the ten replicates of iNaturalist with all classes need one exact search, not ten. Generated datasets (synthetic) are not stored: they are drawn again from the data stream, which is deterministic and takes well under a second.

Same two files as a job (Section 6.3). Arrays, ids in dataset numbering: `base_ids`, `query_ids`; `exact_ids`, `exact_distances` (queries × 100); `class_exact_ids` (queries × 10, `-1` where the class is smaller); `sample_ids` and `sample_distances` (queries × 1,000, sorted): one random set of base vectors shared by every query and every build of the condition, from which the analysis estimates entry ranks outside the top-100 (PLANNING.md §7.2).

### 6.3 `results/jobs/<id>/`

| File | Content |
|---|---|
| `arrays.npz` | All arrays of the job (PLANNING.md §6.3–6.5), uncompressed, with fixed key names (below) |
| `manifest.json` | Job specification, identity, fingerprint, condition id, metadata (PLANNING.md §6.6), list of array keys with shapes and dtypes, checksum of `arrays.npz`; written last |

Every id is in dataset numbering. Index node `i` is the `i`-th inserted vector; `node_ids[i]` is its dataset id, so arrays indexed by node stay interpretable.

| Keys | Content |
|---|---|
| `permutation`, `node_ids` | Insertion order (positions in `base_ids`) and dataset id of each node. Stored in every build rather than once per order stream: 2 MB at most, and each build folder is self-contained |
| `build_distance_computations`, `build_nodes_visited`, `build_hops_per_layer`, `build_seconds` | Construction counters (final) |
| `m<i>_top_layers`, `m<i>_entry_point`, `m<i>_upper_layer_sizes`, `m<i>_upper_nodes`, `m<i>_upper_degrees`, `m<i>_upper_neighbors`, `m<i>_bottom_in_degree`, `m<i>_unreachable` | Structure at measurement `i` (the order of `spec.measurements` in the manifest); upper-layer links are the layers' adjacency lists concatenated |
| `m<i>_entry_ids`, `m<i>_entry_distances`, `m<i>_descent_distance_computations`, `m<i>_descent_hops` | One descent per query: layer-0 entry node and its distance, descent cost (hops per upper layer) |
| `m<i>_<search>_ids` (`ef` × queries × 10), `_distance_computations`, `_nodes_visited`, `_hops` (`ef` × queries), `_seconds` (`ef`) | Layer-0 searches for every `ef`, for `<search>` = `search`, and when the measurement has controls `no_hierarchy` and `best_entry` |
| `m<i>_exact_ids`, `m<i>_exact_distances`, `m<i>_class_exact_ids` | Exact answers among the inserted part, only for measurements before the full base |
| `classes`, `promoted` | Simulations only: promoted nodes per class and layer `≥ 1` |

### 6.4 `results/derived/`, `results/figures/`, `results/reports/`, `results/logs/`

`results/derived/` holds one long-format CSV per kind of result. Every row starts with the columns describing its run (`run`, `condition`, `order`, `max_neighbors`, `alpha`, `replicate`):

| Table | One row per |
|---|---|
| `quality` | measurement point, search (normal and the two controls), `ef`, `k`, aggregate: recall, same-class and other-class recall, purity difference, cost (distance computations, descent included for the normal search), queries |
| `entry` | measurement point and aggregate: median and mean log10 entry rank, entry in the top-100, same-class entry and the same for the exact nearest neighbour, embedding ceiling at `k = 1` and `10`, descent cost |
| `layers` | measurement point and layer `≥ 1`: size, coverage and its ceiling, effective classes, capped mass, intended size |
| `graph` | measurement point and size range: layer-0 in-degree, orphans, unreachable |
| `builds` | build: construction counters, number of layers, upper-layer memory |
| `promotion` | build or simulation, layer (1, 2) and size range: classes, nodes, promoted and intended nodes |
| `policy` | build or simulation: elasticity at layers 1 and 2, layer sizes |
| `classes` | build and class (full base): recall@10 at the confirmatory `ef` (16), recall@1 at `ef = 1`, mean log entry rank |

Aggregates are the groups `all`, `tail` and every size range with `beta` = 0 (macro) and 1 (micro), plus every `β` of the plan for `all`. `derived/sources.json` records the runs the tables hold, with their fingerprints, and `ANALYSIS_VERSION`: an update scores only new or changed runs, drops the rows of runs no longer complete, and recomputes everything when the version changes. Figures and reports are written to `results/figures/<name>.<format>` and `results/reports/<name>.md`.

---

## 7. Resumable execution and safe writing

**Job identity.** A run's folder is named by the hash of the canonical JSON of its spec (everything that changes its output: condition, replicate index, `α`, `M`, order type, grids, measurement points, controls). Its **fingerprint** adds the identity of its condition (which contains the dataset fingerprint) and `PROTOCOL_VERSION` and `CORE_VERSION`; the fingerprint is what decides whether stored results are current. Because the plan always covers every declared experiment, the measurements of a shared build (and therefore its identity) do not depend on which experiments a command names; adding or removing a declaration that shares builds does change them. The code revision is recorded in the manifest but is not part of the identity, so a change that does not alter results does not force re-running. Whoever changes the index or the protocol in a way that alters outputs must increase the corresponding version constant.

**Completion.** A job is complete if and only if its `manifest.json` exists, parses, and its fingerprint equals the expected one. `run.py` skips complete jobs and runs the rest.

**Stale results.** If a directory exists with a different fingerprint, the job is reported as stale and `run.py` stops before running anything, listing every stale directory. Old and new results are never mixed silently; the user deletes stale directories explicitly.

**Safe writing.** Every file is written to a temporary name in the same directory and renamed into place (atomic on the same file system). Arrays are written before the manifest. A crash therefore leaves either no manifest (the job reruns) or a complete job, never a half-written one that looks complete. Temporary files left by a crash are removed at the next start.

**Failure isolation.** A failing job is logged with its traceback and does not stop other jobs; the program's exit code reports that something failed.

---

## 8. Parallelism and memory

- Conditions run first, one at a time, in the main process, where matrix products use every core. Simulations (a fraction of a second each) run next in the main process.
- Builds run in worker processes (`--workers`), one fresh process per build, so its peak memory is measured (recorded in the manifest) and returned to the system when it ends. The scheduler sets the compiler and the linear-algebra libraries to one thread through the environment before starting workers, so workers do not compete for cores.
- Each build has an estimated peak memory (vectors in insertion order, the index's copy, links, queries, a fixed margin). The scheduler starts a build only if the sum of running estimates stays within `--memory-gb`; a build larger than the whole budget runs alone.
- Jobs are ordered by experiment priority, then by estimated duration, longest first, so that the slowest job does not start last.
- Compiled code is cached on disk under `results/.cache/compiled/`, set by the entry points through the compiler's cache-directory environment variable, never inside the source tree. The main process compiles every kernel once before starting workers.

---

## 9. Determinism and randomness

- All randomness comes from generators created from seeds. No function uses global random state or the clock to decide anything.
- A replicate index `s` and the condition's identity produce, through a seed sequence, three independent streams: **data** (which classes and vectors), **order** (insertion permutation), **policy** (the uniform numbers that decide layers). The condition's canonical JSON, prefixed by a fixed root seed, is hashed into the entropy of the sequence and `s` is its spawn key; the three children give three 64-bit seeds. `α`, `M` and the order type are not inputs to the derivation, so all of them are paired within a replicate (same data, same order stream, same random numbers). The dataset fingerprint is not an input either, so preparing a dataset again does not change the seeds. A test pins the seeds of one condition, so an accidental change to the derivation cannot go unnoticed.
- Given the same inputs, every program produces byte-identical arrays on the same machine. A test enforces it (Section 11).
- Floating-point reductions inside compiled distance kernels may be reordered for speed; results are deterministic on a given machine but may differ in the last digits across machines. Analyses therefore never compare distances for exact equality (recall uses a tolerance).

---

## 10. Code conventions

**Typing.** Every function, method and attribute is annotated. The type checker runs in strict mode with no ignored errors except at the boundary of untyped third-party libraries, and in tests that exercise a private kernel directly; each ignore names the single rule it silences. Arrays are annotated with their dtype (`NDArray[float32]`, `NDArray[int32]`, …) through aliases in `core.types`.

**Docstrings.** Every public module, class, function and method has a NumPy-style docstring: one-line summary, extended description when useful, `Parameters`, `Returns`, `Raises` when it raises, and `Notes` for formulas. Shapes and dtypes of arrays are stated.

**Compiled kernels.** Functions compiled to machine code live in the module that uses them: a kernel with a single caller sits next to that caller, even in a public module, under a private name (`_draw_layers` in `core/policy.py`, `_reachable_from` in `core/structure.py`); kernels shared within a package sit in its private modules (`core/_*.py`). The analysis has none: its metrics are vectorised array operations. They are decorated only with `core.kernel` and `core.parallel_kernel`. They take and return only numbers and NumPy arrays, never allocate inside per-node or per-query loops when a preallocated buffer can be passed, and are called only through a typed Python function that validates inputs. Public functions never expose a compiled function directly.

**Immutability.** Specifications and results are frozen dataclasses. Arrays returned to callers are read-only views or copies.

**Errors.** Inputs are validated at public boundaries with explicit messages. Internal invariants use assertions only where violating them is a programming error.

**Naming.** Full words, no abbreviations except standard symbols defined in PLANNING.md (`ef`, `k`, `M`, `α` written as `alpha`). Private names start with an underscore.

**Logging.** Standard `logging`, one line per job start and end with its identity and duration. No `print` outside the entry points.

**Third-party boundaries.** Where a library is only partly typed, the rule it breaks is relaxed for the modules that are its only boundary, with a comment: the image model in `datasets/sources/_embedding.py`, the Axes methods of the plotting library in `analysis/figures/`, Student's t distribution in `analysis/statistics.py` (one ignore per call).

**Checks.** The type checker (Pylance in strict mode) and the tests (`python -m pytest` from the root) must pass before any definitive run. No formatter or linter is configured.

---

## 11. Tests

Tests live in `tests/`, mirroring the package layout, and run in seconds on small data.

| Area | What is tested |
|---|---|
| Policy | With `α = 0`, layers equal the HNSW formula with the same random numbers. Assigning in one batch or many gives identical layers. The compiled policy equals a plain-Python reference implementation of PLANNING.md §3.2 for several `α`. On 200,000 labels in random order, per-class promotion lies within binomial intervals of the formula |
| Index | Recall close to 1 at large `ef` against brute force. The recorded entry node equals the node returned by the descent. `search_from` with the global entry point equals a search without descent. `search_from` the exact nearest neighbour gives recall@1 = 1. Descent and layer-0 counters add up to the total |
| Structure | In-degree and reachability on hand-built graphs |
| Exact neighbours | Equal to sorting all float64 distances with ties broken by id; a duplicated vector comes right after its twin |
| Datasets | Matched long tail reproduces the class sizes of PLANNING.md §5.2 (`m` = 500, 278, 109; totals 10,899, 10,907, 10,900) and ranks classes at random; stratified subsets keep one class per stratum and all its queries; the tail is the 25th percentile; orders are reproducible permutations with the required structure; a dataset without manifest is never read; the fingerprint follows the content; iNaturalist assembly sorts by path, drops repeated images and holds out `min(3, n − 1)` queries per species; synthetic draws depend only on the stream |
| Execution | End to end on small synthetic data, with worker processes: every job completes once and a second run does nothing; measurements of shared builds are united; the best-entry control at `ef = 1` returns the exact nearest neighbour; answers at large `ef` reach high recall; prefix answers stay inside the inserted part; ids are in dataset numbering; all `α` of a replicate share data, order and seeds; a simulation draws exactly the layers of the build with the same streams; a stale fingerprint stops the run; condition identity follows content only |
| Metrics | Each metric of PLANNING.md §7 on small hand-made cases with known answers: tie-aware recall, same-class and other-class recall and their eligibility, purity, entry rank exact and estimated, micro and macro weights (the example of §7.4), queries of absent classes left out, matched-cost interpolation (the example of §7.5, no extrapolation), cost at a target, intended promotion (the example of P2), running multipliers against a plain replay, capped mass, elasticity recovering `-α`, effective number of classes |
| Statistics | The worked examples of §9: the t interval, Holm, the threshold and power table; one-sided, non-inferiority and equivalence tests; relevance; weighted slope; class bootstrap |
| Analysis | End to end on small synthetic data stored by the execution: every figure and report is written; derived tables are reused when nothing changed and drop runs no longer planned; the best-entry control at `ef = 1` has recall 1; prefix measurements have their own rows; the confirmatory tests pair replicates; built layers equal the same-stream simulation; an analysis missing an experiment is skipped and counted when named |
| Protocol | The declarations of PLANNING.md §5.6 expand into the planned numbers of runs (35, 150, 100, 45, 12, 12 builds; 450 simulations) and the base-size study adds no build; streams are equal across `α`, `M` and order and differ across replicates and conditions; seeds are pinned; equal parameters give equal keys; invalid declarations are rejected and all problems reported together; importing the protocol loads neither the index nor the compiler |
| Experiment declarations | The eight files load in priority order and expand into the planned runs (354 distinct builds, 450 simulations); every dataset, transformation and order name is registered; every transformation accepts its declared parameters; the calibrated spreads reach purity 0.90 and 0.35 within 0.03 |
| Reproducibility | Two runs of a small job with the same seeds produce identical arrays |

---

## 12. Extending the repository

All extension points are registries: adding something means adding a file (experiments, datasets, figures) or a decorated function (orders, transformations), never changing existing code.

**A new experiment.** Create `experiments/<name>.py` defining `EXPERIMENT = Experiment(...)` with its question, hypotheses, priority, conditions, `α` values and replicate counts, orders, `M` values and measurement points, using only existing datasets, transformations and orders. `run.py --list` shows it; `run.py <name>` runs it. Jobs identical to those of other experiments are reused, not recomputed.

**A new dataset.** Add `src/datasets/sources/<name>.py` defining `SOURCE`, an instance of a `PreparedSource` subclass (implement `assemble`) or of `Source` for generated data. It is discovered automatically; `prepare.py --list` shows it.

**A new insertion order or data transformation.** Add a function to `src/datasets/orders.py` or `src/datasets/transforms.py` decorated with `@register("<name>")`; no existing function changes. Experiments refer to it by that name.

**A new figure or report.** Add a function decorated with `@register(name, title, hypotheses, requires, uses)` to the figure module whose tables it draws from (or a new module imported by `figures/__init__.py`), or to `reports.py`. `plot.py --list` shows it.

**A new metric.** Add the function to the metric module of its unit (per query, per class, per structure), and its columns to the derived table that scores it; increase `ANALYSIS_VERSION` so stored tables are recomputed.

Changing the index or the protocol in a way that alters outputs is not an extension: it requires increasing `CORE_VERSION` or `PROTOCOL_VERSION`, which marks every affected job as stale.

---

## 13. Glossary

| Term | Meaning |
|---|---|
| ANN | Approximate nearest-neighbour search |
| HNSW | Hierarchical Navigable Small World: a layered graph index for ANN |
| Embedding | Vector produced by a neural network to represent an object |
| Base | The set of vectors stored in an index |
| Query | A vector whose nearest neighbours are searched |
| Layer, top layer | See PLANNING.md §1.2 |
| `α` | Strength of the class adjustment of the layer policy |
| `M` | Links per node in upper layers |
| `ef` | Candidate list size in the layer-0 search |
| Condition | A prepared base and query set (dataset, preparation parameters, data stream) |
| Replicate | One independent index build, identified by a seed index |
| Job | One unit of work with stored output: a condition, a build or a policy simulation |
| Fingerprint | Hash that identifies a job's specification and versions |
| Kernel | Function compiled to machine code for speed |
| Measurement point | A moment during insertion (a fraction of the base) at which searches are run |
