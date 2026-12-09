# How the project works

This document follows the data through the code: from public image collections to vectors, from experiment declarations to stored indexes and searches, and from stored results to figures and reports. It explains what each stage does, why it is done that way, and which optimisations keep a study of more than a thousand jobs within the reach of one laptop. Section 8 lists every optimisation in one place.

---

## Contents

1. [Overview](#1-overview)
2. [Preparing the datasets](#2-preparing-the-datasets)
3. [From declarations to jobs](#3-from-declarations-to-jobs)
4. [Running the jobs](#4-running-the-jobs)
5. [Inside the index](#5-inside-the-index)
6. [The analysis](#6-the-analysis)
7. [Randomness and determinism](#7-randomness-and-determinism)
8. [Optimisations](#8-optimisations)
9. [How correctness is checked](#9-how-correctness-is-checked)

---

## 1. Overview

The work happens in three stages, one per program. Each stage reads only what the previous one stored on disk, so each can be repeated without the others.

```
image archives / random generator
      │  prepare.py: download, embed, assemble
      ▼
data/<dataset>/            vectors, labels, base/query split
      │  run.py: plan, then conditions, simulations, builds
      ▼
results/conditions/        base and queries of each condition, exact answers
results/jobs/              each build's structure and searches; each simulation's promotions
results/plan.json          which runs each experiment needs
      │  plot.py: score each run once, then draw
      ▼
results/derived/           metrics per run, as tables
results/figures/, results/reports/
```

Every stage is **resumable**: what is complete is never redone, and what an interruption left half-written is detected and redone.

---

## 2. Preparing the datasets

### 2.1 What a prepared dataset is

A prepared dataset is three arrays and a manifest:

- `vectors.npy`: one row of 384 `float32` numbers per image, scaled to length 1;
- `labels.npy`: the class of each row;
- `split.npy`: whether each row belongs to the base (0) or to the queries (1);
- `manifest.json`: where the data came from, the model, the counts and the SHA-256 checksum of each array.

Arrays are written first and the manifest last, each to a temporary name renamed into place. A folder without a manifest is never read, so an interrupted preparation can never be mistaken for a finished one. The **fingerprint** of a dataset is a hash of its three checksums. It enters the identity of every job that uses the dataset (Section 3.3): if a dataset is prepared again with different content, every result computed from the old content is recognised as outdated.

Row numbering is fixed by the source and never depends on how the data were obtained. iNaturalist rows are sorted by image path, Places-LT rows by their position in the published lists. Two extractions of the same data therefore give the same rows in the same order.

### 2.2 Embedding

Every image dataset uses the same model, DINOv2-small, so differences between datasets never come from the representation. Each image is resized, its central 224 × 224 square is cropped, and the model turns it into 384 numbers. The model runs on the fastest device available (Apple GPU, then CUDA, then CPU), on batches of images. It is the only part of the project that needs the deep learning libraries; they are imported only while embedding, so running experiments and drawing figures never loads them.

### 2.3 iNaturalist 2018

The official archive, with training and validation photos together, is about 130 GB. It is never saved: it is read as a download stream, each photo is decoded, embedded and discarded, and only the vectors are kept, in shards under `data/raw/inaturalist/shards/`. The stream reconnects and resumes from the last byte read when the connection drops. A new run skips every image that already has a vector, so an interruption loses at most one shard.

**Assembly** joins the shards, sorts the rows by image path, removes repeated images, reads the species from the path, and holds out 3 photos of every species as queries (fewer for species with 3 photos or less, always keeping one in the base), with a fixed seed.

### 2.4 Places-LT

Places-LT is defined by two published lists of file names: 62,500 training photos (the base) and 36,500 test photos (the queries). The lists are downloaded at a fixed commit and checked against their SHA-256 checksums. The photos live inside two uncompressed archives of Places365, of 26 GB and 0.5 GB. Requesting the 99,000 photos one by one would take days, so both archives are read whole, in parallel:

1. Each archive is split into **parts** of 64 MiB, downloaded by 8 connections at once with HTTP range requests.
2. Each part is read as a **tar archive starting in the middle**. A tar archive is a sequence of 512-byte blocks; a file starts with a header block, recognised by its checksum and its format mark. Reading starts 32 KiB before the part's first byte, to catch a header whose file begins just before it, and a file belongs to the part where its header starts, so every file is read exactly once. Long names stored in extra header records before a file are read with it.
3. The listed photos found in a part are decoded on the download threads and handed over a bounded queue to the main thread, which embeds them on the GPU. The queue's limit keeps memory flat however fast the downloads go.
4. When a part is complete, its vectors are saved to a file of their own. A new run skips the parts already saved. A `layout.json` records how the archives were split; if the split ever changes, old parts are not mixed with new ones.

**Assembly** puts the base rows first and the query rows after, each in list order. If more than 0.1% of either split is missing or cannot be decoded, preparation stops.

The whole extraction takes about an hour at the speed of a home connection; the photos themselves are never written to disk.

### 2.5 CIFAR-100 and the synthetic data

CIFAR-100 is downloaded (about 160 MB) and both of its official splits are embedded once and kept in `data/raw/cifar100/`. Its long tail is not made at preparation time: for each replicate, the `matched_long_tail` transformation ranks the classes in a random order and keeps `round(m · r^(−k/99))` images of class number `k`, where `r` is the imbalance ratio and `m` is chosen so that every ratio gives a base of about 10,899 vectors.

The synthetic dataset is never stored. For each replicate, it is drawn from the replicate's data stream: 100 random class centres in 32 dimensions, each vector a centre plus noise. The same `matched_long_tail` transformation then gives it the class sizes of CIFAR-100-LT at ratio 100, so the two controlled experiments share one code path and differ only in where the vectors come from.

---

## 3. From declarations to jobs

### 3.1 Experiments are data

Each file in `experiments/` declares one experiment as a value: its question, the hypotheses it addresses, its priority, its conditions (dataset, transformation and parameters), the `α` values with the replicates of each, the `M` values, the insertion orders, the measurement points and the `ef` grid. The files contain no logic. Python, rather than a configuration format, lets the constructors and the type checker validate every value, and lets the files name the fixed constants instead of repeating numbers.

An experiment **expands** into runs: one per combination of condition, `α`, replicate, `M` and order. A run is either a **build** (an index is built and searched) or a **simulation** (the layer policy alone draws the layers of the same nodes, with no graph, in a fraction of a second).

### 3.2 Random streams

Every random choice of a run comes from three independent streams, derived from the condition and the replicate number:

- **data**: which classes and vectors enter, where that is random (CIFAR-100-LT, synthetic, class subsets);
- **order**: the insertion permutation;
- **policy**: the uniform number `U` each node draws for its layer.

The condition's canonical description, prefixed by a fixed root seed, is hashed into the entropy of a NumPy seed sequence; the replicate number is its spawn key; its three children give three 64-bit seeds. `α`, `M` and the order type are not inputs, so all runs of a replicate share their data, their order stream and their random numbers, and differ only in what is being compared. That makes every comparison **paired**: the difference between `α = 1` and `α = 0` of replicate 3 is not blurred by a different shuffle or different random draws.

### 3.3 Identity and fingerprint

A run's **identity** is the SHA-256 hash of the canonical JSON of its specification: everything that changes its output (condition, replicate, `α`, `M`, order, measurement points, grids, controls). It names the run's folder. Its **fingerprint** adds the identity of its condition, which contains the dataset fingerprint, and two version numbers, `PROTOCOL_VERSION` and `CORE_VERSION`. A stored folder counts as complete only when its manifest names the expected fingerprint.

So a result is reused exactly when nothing that could change it has changed. Adding an experiment, or adding replicates to an existing one, creates new identities and leaves every finished run valid: round 2 added 291 jobs to the 804 of round 1 without recomputing any of them. A change in the index or in the protocol that alters outputs must raise the corresponding version, which marks every affected job as outdated.

### 3.4 Conditions

A **condition** is a materialised base and query set: the dataset opened with the data stream and its transformation applied. Its identity is its **content** (dataset fingerprint and the selected ids), not the replicate that asked for it. Replicates whose data stream does not change the selection share one condition: the 20 replicates of iNaturalist with all classes, across both rounds, need one exact search, not 20.

### 3.5 Shared builds

A build specification has two keys: one for everything, and one for the index alone. Builds with the same index key in different experiments are one index, run once with the union of their measurements. This is how the base-size experiment (X4b) costs nothing: it declares the same builds as the main experiment with two extra measurement points, after 10% and 30% of the base, and the planner merges them into the main builds.

### 3.6 The plan

`make_plan` always plans **every** declared experiment, even when a command names only some of them. Naming experiments only filters the plan, so the measurements of a shared build, and thus its identity, never depend on what a command asked for. The plan orders runs by experiment priority and, within a priority, by decreasing estimated duration, so that the longest job never starts last.

Each time it plans, the execution writes the plan to `results/plan.json`: the experiments, the conditions and every run with its fingerprint. The analysis reads this file instead of planning again, because planning needs the index code and the analysis must never import it.

---

## 4. Running the jobs

### 4.1 Order of work

1. **Conditions** run first, one at a time, in the main process, where matrix products may use every core.
2. **Simulations** run next, also in the main process: each takes a fraction of a second.
3. **Builds** run last, in parallel worker processes.

Before starting, `run.py` refuses to run if any file that affects results (the library, the declarations, the pinned requirements) differs from the last commit, so every stored result can be traced to a commit. The commit, with a `+modified` mark when the check was overridden, is recorded in every manifest. The log is also written to `results/logs/`, and on macOS the computer is kept from sleeping while jobs remain (on Linux it is not; README.md says how to prevent sleep there). The scheduler reads its peak memory with Python's `resource` module, which exists only on Unix, so the execution and analysis do not run natively on Windows (README.md, *Supported systems*).

### 4.2 A condition: the exact answers

Every metric compares the index with the true answers, so each condition computes, once:

- the exact 100 nearest base vectors of every query, with their distances;
- the exact 10 nearest within the query's own class;
- a fixed random **sample** of 1,000 base vectors and the sorted distances from every query to them, used later to estimate entry ranks beyond the 100 nearest.

Exact search is a matrix product. Queries are taken in blocks of 256 and multiplied by the whole base in `float32`, which the linear algebra library does very fast; for each query, the 116 most similar rows are picked without sorting the rest (a partial sort), and their distances are recomputed in `float64` and sorted, ties broken by id. The `float32` pass finds the candidates quickly; the `float64` pass makes the final order exact.

Every distance stored anywhere (exact answers, entry nodes, the sample) comes from the same `float64` function. Equal pairs always get equal stored values, so comparisons between them are never upset by rounding.

### 4.3 A build

1. Open the condition, draw the insertion permutation from the order stream, and gather the base vectors in insertion order, so that node `i` of the index is the `i`-th vector inserted.
2. Insert the vectors in batches of up to 50,000, each in one compiled call, stopping at each measurement point (10% and 30% of the base for the main builds, and always the whole base).
3. At each point, record:
   - the **structure**: each node's top layer, the entry point, the links of every upper layer, the in-degree of each node in layer 0, and the nodes of layer 0 no search can reach;
   - one **descent** per query, with `ef = 1`: the layer 0 entry node, its distance and the work of the descent;
   - the **bottom search** from that entry node for every `ef` of the grid (15 values, from 1 to 256), with the ids returned and the work done;
   - the same bottom searches from the two **control** starting points: the global entry point (no hierarchy) and the query's exact nearest neighbour (best entry).
4. Convert every id to the dataset's numbering and store.

The descent does not depend on `ef`, so it runs once per query, and the 15 bottom searches all start from its result. This gives exactly the same answers as 15 full searches, for a fifteenth of the descent work.

Only the ids returned are stored, not their distances. A returned vector is either among the stored exact 100 nearest, whose distances are known, or at least as far as the 100th, which is enough to score recall@k for any `k` up to 10. This halves the size of every build.

### 4.4 A simulation

A simulation prepares the run exactly as a build does (same condition, same permutation, same policy stream) and runs the layer policy alone. It stores how many nodes of each class reach each upper layer. A simulation and a build with the same streams draw the same layers, which the analysis checks node for node (the manipulation check of M1). The insertion-order experiment (X5a) needs 450 runs; as simulations they take minutes instead of days.

### 4.5 Workers and memory

- Each build runs in a **fresh process**, started by spawning (not forking) and used for one build only. Its peak memory is measured and recorded in the manifest, and all of it returns to the system when the build ends.
- Before workers start, the main process sets the compiler and the linear algebra libraries to **one thread each** through the environment, so that four builds use four cores instead of fighting over them.
- Each build has an **estimated peak memory**, from the sizes of its vectors, links and queries. A build starts only if the estimates of the running builds plus its own stay within the budget (`--memory-gb`, 10 GB by default). A build larger than the whole budget runs alone.
- The main process **compiles every kernel once** before starting workers; the compiled code is cached on disk, so each worker loads it instead of compiling again.
- If a worker process dies (for example, killed by the operating system), the pool of workers can no longer be used. The scheduler puts every build that was running in that pool back at the front of the queue and starts a new pool. Each build gets up to 3 attempts; one that kills its worker every time is reported as failed and the others go on.

### 4.6 Storage, resuming and outdated results

Each job writes its folder in the same way as a dataset: `arrays.npz` first, then `manifest.json`, each to a temporary name renamed into place. A crash leaves either no manifest (the job runs again) or a complete job; temporary files left by a crash are deleted at the next start. A job is complete if and only if its manifest exists, can be read, and names the expected fingerprint.

A folder with a different fingerprint holds the result of an older version. `run.py` stops before running anything and lists every such folder; old and new results are never mixed, and deleting them is left to the person running the study.

A failing job is logged with its error and does not stop the others; the exit code says that something failed, and running again retries only what is missing.

---

## 5. Inside the index

The index is written in Python and compiled to machine code by Numba. Everything that runs once per node or once per query is inside compiled functions (**kernels**) that take only numbers and NumPy arrays; Python code only validates inputs, allocates arrays and calls them. One call inserts a whole batch of nodes, and one call answers a whole batch of queries.

### 5.1 Storing the graph

The graph is a handful of plain arrays:

- **layer 0**: a matrix with one row per node and `2M` columns, plus the number of links used in each row;
- **upper layers**: one shared matrix with `M` columns, in which a node with top layer `t` owns `t` consecutive rows (one per upper layer), and an array with the first row of each node. Only about 1 node in 16 has upper rows, so this matrix is small; it grows by doubling when needed;
- each node's top layer, and four numbers: the entry point, the highest layer, the node count and the upper rows in use.

Fixed-width rows mean a neighbour list is a slice of a matrix: no pointers, no objects, and neighbouring rows sit next to each other in memory.

### 5.2 Searching

The best-first search of one layer keeps two binary heaps: the nodes still to expand, closest on top, and the `ef` best nodes found, farthest on top, so the node to drop is always at hand. When a better node arrives and the list is full, it replaces the top and sinks to its place in a single pass, instead of a removal followed by an insertion.

To remember which nodes a search has already seen, each node has a **mark**, and each search has a **generation** number. A node counts as seen when its mark equals the current generation. Starting a new search only increments the generation; the marks of millions of nodes never need clearing.

These arrays, the heaps and the marks, form a **workspace** allocated once per index and reused by every insertion and every search.

The **descent** is the same search with a list of one, run in each upper layer from the top down.

### 5.3 Inserting

Each node in turn: register it in layers 0 to its top layer; descend greedily to its top layer; then, in each layer from there down to 0, search with the construction list (200 nodes in the upper layers, 400 in layer 0), choose up to `M` diverse neighbours (`2M` in layer 0) with the HNSW selection heuristic, and link both ways. A neighbour whose row is full measures its current neighbours plus the new one and keeps the best set by the same heuristic.

### 5.4 Counting work

Every distance in the index is computed by one function, which is also the only place where distances are counted. The counters are plain integer arrays the kernels increment: distances, nodes reached and nodes expanded per layer, kept separately for the descent and for the bottom search of each query, and summed over the build for construction. They are what the study calls **cost**, and they do not depend on the machine.

For the cosine distance, every vector is scaled to length 1 once, before it enters the index, so each distance is one dot product. Kernels are compiled with fast floating-point arithmetic, which lets the compiler use vector instructions; results are deterministic on a given machine.

### 5.5 Drawing layers

The policy keeps one counter per class and two running numbers: the nodes inserted so far, `t`, and the sum `S = Σ_j n_j^(1−α)`. When a node of class `c` arrives, only the term of `c` changes, so `S` is updated with one subtraction and one addition. The top layer then takes a logarithm and a division. With `α = 0` the labels are ignored and the draws equal those of HNSW, number for number.

### 5.6 Reading the structure

A **snapshot** copies the structure out of the index: top layers, the entry point, and each layer's links in compressed rows (one array of neighbours, one array of offsets). Layer 0 in-degrees come from counting the occurrences of each node in the link matrix. Reachability is a compiled breadth-first traversal of layer 0 from the entry point; nodes it never reaches can never be returned by any search.

---

## 6. The analysis

### 6.1 Finding the runs

The analysis reads `results/plan.json` as its **catalogue**: which runs each experiment needs and with which fingerprints. A run is used only when its folder is complete for that fingerprint, so results of an older version are never mixed in. Labels are read from the prepared dataset, after checking that its fingerprint matches the one the condition recorded.

### 6.2 Derived tables

Reading a build and scoring its queries is the expensive step, so it is done **once per run** and stored as long-format tables in `results/derived/`, one CSV per kind of result. Every row starts with the columns that describe its run (condition, order, `M`, `α`, replicate). `derived/sources.json` records which runs the tables hold, with their fingerprints, and the version of the scoring code. An update scores only the runs that are new or changed, drops the rows of runs no longer complete, and recomputes everything when the scoring code's version changes. Drawing every figure again after a new run takes seconds plus the scoring of the new runs.

### 6.3 Metrics from ids

Every metric is computed from ids, the stored exact answers and the labels, with vectorised array comparisons:

- **Recall@k** counts ties: a returned vector counts as correct when its distance is within a relative `10⁻⁶` of the `k`-th true neighbour's. Its distance is known from the stored exact answers or, if it is not among them, it is at least the 100th's, which is too far.
- **Same-class and other-class recall** split the true neighbours by whether they share the query's class.
- **Entry rank** is exact when the entry node is among the 100 nearest; otherwise it is estimated from how many of the 1,000 sampled vectors are closer than it, scaled to the base size.

An iNaturalist build, with 24,426 queries, 15 values of `ef`, three searches and two values of `k`, scores in about a second, so the analysis needs no compiled code.

### 6.4 Who counts and how much

Before averaging, queries are grouped (all queries, the tail, each size range) and weighted by a query mix (`β` from −1 to 1; `β = 0` per class, `β = 1` per vector). All groups and mixes form one weight matrix, so every aggregate of a table is one matrix product over the per-query values. Size ranges and the tail are always computed on the base actually inserted, so measurements at 10% of the base use the classes present at that point.

### 6.5 Paired contrasts and equal cost

Every effect is a **paired difference**: the value of a run minus the value of the `α = 0` run of the same replicate, condition, order and `M`. Recall at equal cost reads, for each run, the recall it would have at the cost of HNSW at a reference `ef`: it interpolates linearly in the logarithm of cost between the two measured points around it, after making recall non-decreasing in cost (a running maximum). It never extrapolates: when the reference cost lies outside the measured range, the value is missing, and reports say so.

### 6.6 Statistics

All statistics are computed over builds, never over queries, because queries of one index share one graph. Paired differences give a mean and a t interval; tests are one-sided superiority (against zero or a margin), non-inferiority and equivalence (two one-sided tests); families of tests are corrected with Holm's procedure; effects are judged relevant, negligible or inconclusive against fixed margins; the power to detect an effect is computed from the observed spread.

### 6.7 Analyses

Each figure and report is a function registered with the experiments it **requires** and those it **uses** when they are complete (a panel per extra dataset, for example). `plot.py` produces every analysis whose required experiments are complete and skips the others, naming what is missing. An analysis never draws partial data.

Figures share one style: a title that states the finding, a line on how to read it, plain-number axes, legends outside the data, and colours that follow the job they do (one blue ramp for `α`, with HNSW in grey; one orange ramp for class sizes; three fixed hues for unordered categories). Values computed from fewer than 30 queries in a build are drawn faded.

---

## 7. Randomness and determinism

- All randomness comes from generators created from seeds. Nothing uses global random state or the clock to decide anything.
- The seeds of a run depend only on its condition and replicate (Section 3.2). A test pins the seeds of one condition, so an accidental change to the derivation cannot go unnoticed.
- Given the same inputs, a build produces identical arrays on the same machine. Floating-point sums inside compiled kernels may be reordered for speed, so the last digits of a distance may differ between machines; the analysis never compares distances for exact equality.

---

## 8. Optimisations

| Where | What | Why it matters |
|---|---|---|
| Index | Kernels compiled to machine code, with fast arithmetic, without the interpreter lock, cached on disk | Insertion and search run at native speed; compiling happens once per code version, not once per process |
| Index | One compiled call per batch of nodes or queries | No Python overhead per node or per query |
| Index | Vectors scaled to length 1 on entry | Each cosine distance is one dot product |
| Index | Graph in fixed-width arrays; upper layers packed into one small matrix | Neighbour lists are slices; memory follows the nodes that actually have upper layers |
| Index | Workspace allocated once; visited marks reset by a generation counter | No allocation and no clearing per search |
| Index | Heap replacement in a single pass | Fewer comparisons in the hot loop of every search |
| Policy | Running sum `S` updated in constant time | Drawing a layer costs the same at the first node and the millionth |
| Measurement | One descent per query reused by all 15 `ef` values and both controls | The descent runs once instead of 15 times, with identical answers |
| Measurement | Partial-base measurements taken while building the full base | The base-size study adds no build |
| Measurement | The order study runs the policy alone (simulation) | 450 runs in minutes instead of 450 builds |
| Planning | Conditions identified by content | One exact search shared by every replicate with the same base and queries |
| Planning | Shared builds merged across experiments | Each distinct index is built once |
| Planning | Job identity from the specification, fingerprint from the inputs | Adding experiments or replicates never recomputes finished jobs |
| Exact search | `float32` matrix products in blocks, partial sort, `float64` re-ranking of a short list | Fast and exact, without a compiled kernel |
| Execution | Builds in parallel processes, one thread each, within a memory budget, longest first | All cores busy, memory never exceeded, no long job left for the end |
| Execution | One process per build | Memory is returned to the system after each build, and its peak is measured |
| Storage | Returned ids only, no distances; uncompressed arrays | Builds take half the space and load without decompression |
| Data | Vectors memory-mapped; transformations and orders read labels only | Opening iNaturalist costs nothing until vectors are actually used |
| Preparation | Archives read as streams; images decoded, embedded and discarded | 130 GB of photos never touch the disk |
| Preparation | Places-LT read in parallel ranges, decoded on download threads, embedded on the GPU on the main thread | About an hour instead of days of single-file requests; the GPU never waits for the network |
| Preparation | Shards and parts saved as they complete | An interruption loses at most the work in progress |
| Analysis | Each run scored once into derived tables, updated incrementally | Figures are redrawn in seconds |
| Analysis | Aggregates as one weight matrix | Every group and query mix of a table in one product |

---

## 9. How correctness is checked

**Tests** (`tests/`, mirroring the packages) run in about half a minute on small data. Among other things they check that:

- with `α = 0` the policy draws exactly the HNSW layers; the compiled policy equals a plain-Python version of the formula; promotion per class falls within binomial intervals of the formula;
- the index reaches recall close to 1 at large `ef`; the recorded entry node is the one the descent returned; starting the bottom search from the exact nearest neighbour gives recall@1 of 1; the work of descent and bottom search adds up;
- exact neighbours equal a full `float64` sort with ties by id;
- transformations reproduce the planned class sizes; orders are reproducible and have the required structure; incomplete datasets are never read; the tar reader finds each file once from any starting byte;
- the declarations expand into the planned numbers of runs; round 2 uses replicates round 1 never used, and its simulations share the random streams of its builds;
- end to end with worker processes: every job completes once and a second run does nothing; a dead worker's builds are retried; all `α` of a replicate share data, order and random numbers; a simulation draws exactly the layers of the build with the same streams; outdated results stop the run;
- every metric and statistic matches worked examples with known answers, including those of the protocol;
- every figure and report is produced end to end from stored results.

**Types.** Every function and attribute is annotated, and the type checker runs in strict mode. Exceptions are limited to the boundaries of partly typed libraries (the image model, the plotting library, the t distribution), each naming the single rule it relaxes.

**At run time.** The manipulation check compares every built index with its simulation, class by class, and reports the share that agree; it must be 100%.
