# Label-Aware HNSW — Experimental Plan

This document defines what the experiments must show, how they are run, what is stored, how it is analysed and how the conclusions are drawn. It is written for a reader who knows nothing about the project. Every symbol is defined where it first appears and collected in the [Notation](#2-notation) table.

The algorithm under study is fixed. Nothing in this plan changes it; the plan only measures it.

---

## Table of contents

1. [The problem and why it matters](#1-the-problem-and-why-it-matters)
2. [Notation](#2-notation)
3. [Mathematical basis of the layer policy](#3-mathematical-basis-of-the-layer-policy)
4. [Hypotheses](#4-hypotheses)
5. [Experimental protocol](#5-experimental-protocol)
6. [Data to store](#6-data-to-store)
7. [Metrics](#7-metrics)
8. [Analyses and figures](#8-analyses-and-figures)
9. [Statistical plan](#9-statistical-plan)
10. [Limitations](#10-limitations)
11. [Open points](#11-open-points)

---

## 1. The problem and why it matters

### 1.1 Nearest-neighbour search

Images, texts and other objects are often represented by **embeddings**: lists of numbers (vectors) produced by a neural network, such that similar objects get nearby vectors. Finding the objects most similar to a given one then means finding the stored vectors closest to a **query** vector. This is **k-nearest-neighbour search** (finding the `k` closest vectors).

Comparing the query with every stored vector is exact but too slow for large collections. **Approximate nearest-neighbour (ANN)** indexes trade a small loss of accuracy for a large saving in work.

Closeness is measured here with the **cosine distance**: `d(x, y) = 1 − cos(angle between x and y)`. Two vectors pointing the same way have distance 0; perpendicular vectors have distance 1.

### 1.2 HNSW

**HNSW** (Hierarchical Navigable Small World) is one of the most used ANN indexes. It stores the vectors as nodes of a graph organised in **layers**:

- **Layer 0** contains every node. Each node is linked to up to `2M` nearby nodes.
- **Layer 1** contains a random subset of about `1/M` of the nodes, **layer 2** about `1/M²`, and so on. In layers above 0 each node is linked to up to `M` nearby nodes of the same layer.
- A node present in layer `l` is also present in every layer below it. The highest layer a node reaches is its **top layer**, drawn at random when the node is inserted.

A search starts at a fixed **entry point** (a node of the highest layer). In each upper layer it moves greedily to the neighbour closest to the query until no neighbour is closer, then drops one layer. When it reaches layer 0 it runs a wider search that keeps a list of the `ef` best candidates found so far. The node where the search arrives in layer 0 is called here the **layer-0 entry node**.

Two numbers control the trade-off between accuracy and work:

- **`ef`** (size of the candidate list in layer 0): larger `ef` finds more true neighbours but computes more distances.
- **`M`** (links per node in the upper layers): set when the index is built.

Example: with `M = 16` and 437,513 vectors, layer 1 holds about 437,513 / 16 ≈ 27,345 nodes, layer 2 about 1,709, layer 3 about 107 and layer 4 about 7.

### 1.3 The question

Many real collections are **imbalanced**: some classes (categories, species, products) have thousands of examples, most have very few. In HNSW the top layer of a node does not depend on its class, so the upper layers are a uniform sample of the data. A rare class may have no node at all above layer 0, and the greedy descent may then reach layer 0 far from the region where that class lives.

The **label-aware HNSW** changes only how the top layer of each node is drawn: nodes of rare classes are more likely to reach upper layers and nodes of frequent classes less likely, while the expected number of nodes per layer stays the same as in HNSW. A parameter `α` (between 0 and 1) sets the strength of the adjustment. With `α = 0` the index is exactly HNSW.

The research question is whether this change:

1. alters the upper layers in the intended way (the **mechanism**),
2. improves search for queries of rare classes, and at what loss for frequent classes and at what cost (the **efficacy**),
3. and under which conditions (imbalance, geometric separation of classes, number of classes, size of the base, insertion order, `M`).

### 1.4 Why it matters

Long-tailed collections are the norm in practice (biological species, product catalogues, rare medical findings). If the policy helps rare classes at no cost, it is a drop-in improvement to a widely used index. If it does not, the reasons (for example, that the upper layers barely influence the final result) are themselves informative about how HNSW works.

---

## 2. Notation

| Symbol | Meaning |
|---|---|
| `N` | Number of vectors in the index (the **base**) |
| `C` | Number of classes in the base |
| `n_c` | Number of base vectors of class `c` |
| `t` | Number of nodes inserted so far, including the current one |
| `M` | Maximum links per node in layers ≥ 1 (`2M` in layer 0) |
| `l` | Layer number (0 = bottom) |
| `L_l` | Set of nodes present in layer `l`; `\|L_l\|` is its size |
| `U` | Uniform random number in `[0, 1)` drawn for each node |
| `α` | Strength of the class adjustment, `0 ≤ α ≤ 1` |
| `q_i` | Multiplier applied to the promotion probability of node `i` |
| `S` | Normalising sum `Σ_j n_j^(1−α)` over the classes `j` |
| `ef` | Candidate list size of the layer-0 search |
| `efC` | Candidate list size used while inserting (construction) |
| `k` | Number of neighbours requested |
| `B` | Number of independent index builds (replicates) per condition |
| `β` | Exponent of the query weighting `n_c^β` (Section 7.4) |

---

## 3. Mathematical basis of the layer policy

### 3.1 The HNSW layer law

In HNSW every node draws `U` and gets

```
top = floor( −ln(1 − U) / ln M )
```

In words: `−ln(1 − U)` is an exponential random number with mean 1; dividing by `ln M` and rounding down gives layer `l` or higher with probability `M^(−l)`.

Example (`M = 16`, `ln 16 = 2.773`): `U = 0.97` gives `−ln 0.03 = 3.507`, `3.507 / 2.773 = 1.26`, so the node reaches layer 1. The probability of reaching layer 1 or higher is `1/16 = 0.0625`.

### 3.2 The label-aware law

The label-aware policy adds a class-dependent shift:

```
top_i = max( 0, floor( (−ln(1 − U_i) + ln q_i) / ln M ) )

q_i   = (t / S) · n_c^(−α)          with  S = Σ_j n_j^(1−α)
```

where `c` is the class of node `i`, and `t`, `n_c` and every `n_j` are counted over the nodes inserted so far, including node `i` (Section 3.4 explains why this matters).

In words: each node's chance of being promoted is multiplied by `q_i`. Rare classes (small `n_c`) get `q > 1`, frequent classes `q < 1`. The factor `t / S` rescales the multipliers so that, averaged over all nodes, `q` equals 1.

Consequence: the probability of reaching layer `l` or higher is

```
P(top ≥ l) = min( 1, q_i / M^l )
```

that is, the HNSW probability multiplied by `q_i`, capped at 1.

**Example (one draw).** iNaturalist-like base, `M = 16`, `α = 1`, so `S = C` and `q = (N/C) / n_c`. With `N/C = 53.7`, a class of 16 vectors has `q = 53.7/16 = 3.36` and a class of 1,000 vectors has `q = 0.054`. For a node of the class of 16 with `U = 0.995`: `(5.298 + ln 3.36) / 2.773 = (5.298 + 1.212) / 2.773 = 2.35`, so it reaches layer 2; with `α = 0` the same `U` gives `5.298 / 2.773 = 1.91`, layer 1.

**Example (probabilities).** Same base, layer 1: the class of 16 is promoted with probability `3.36/16 = 0.21` instead of `0.0625`; the class of 1,000 with `0.054/16 = 0.0034`.

### 3.3 Properties

**P1 — `α = 0` is HNSW.** With `α = 0`, `S = Σ_j n_j = t`, so `q = 1` for every node and the formula reduces to Section 3.1. With the same random numbers the two indexes are identical.

**P2 — Layer sizes are preserved in expectation (before capping).** The average of `q` over the inserted nodes is

```
(1/t) Σ_c n_c · (t/S) · n_c^(−α) = (1/S) Σ_c n_c^(1−α) = 1
```

so the expected size of layer `l` is `Σ_i q_i / M^l = N / M^l`, as in HNSW, as long as no `q_i` exceeds `M^l` (see P5).

Example: three classes with 100, 10 and 1 vectors (`N = 111`), `α = 0.5`: `S = 10 + 3.162 + 1 = 14.16`, `t/S = 7.84`, so `q = 0.784, 2.48, 7.84`. Expected nodes in layer ≥ 1 (`M = 16`): `100·0.784/16 = 4.90`, `10·2.48/16 = 1.55`, `1·7.84/16 = 0.49`; total 6.94 = 111/16. With `α = 0`: 6.25, 0.625, 0.0625.

**P3 — At `α = 1` every class gets the same expected mass per layer.** The expected number of nodes of class `c` in layer ≥ `l` is `n_c · q_c / M^l = (N/C) / M^l`, the same for all classes (until capping).

**P4 — Elasticity.** Taking logarithms of `P(top ≥ l) = q_c / M^l`:

```
ln P(top ≥ l) = ln(t/S) − l·ln M − α · ln n_c
```

The promotion probability falls with class size with slope `−α` on a log–log scale. Example: at `α = 0.5`, a class 100 times larger is promoted `100^0.5 = 10` times less often.

This holds exactly only (a) when no probability is capped at 1, (b) when the counts used at insertion time equal the final counts. In random insertion order (b) is approximately true for large classes and only approximately for rare ones, whose early counts are noisy; in non-random orders it fails (Section 3.4).

**P5 — Capping (clipping).** When `q_i > M^l`, the probability is capped at 1 and the node receives less promotion than the formula asks for; layer `l` is then smaller than `N/M^l`. Example: `α = 1`, `N/C = 53.7`, a class of 2 vectors has `q = 26.9 > 16`: its nodes are always in layer 1, but the formula would have asked for `26.9/16 = 1.68` times that. Capping matters only for very small classes at high `α`.

**P6 — Coverage ceiling.** Layer `l` holds about `N / M^l` nodes. If that is smaller than `C`, not every class can have a node there, whatever the policy. The fraction of classes that can be represented is at most `min(1, (N/M^l) / C)`.

Example (iNaturalist, `N = 437,513`, `C = 8,142`, `M = 16`): layer 1 has ~27,345 nodes, 3.4 per class, so full coverage is possible; layer 2 has ~1,709 nodes, so at most 21% of the classes can be present. Above the layer `l* = log_M(N/C)` (here `log_16 53.7 = 1.44`) the policy can only **reweight** which classes are present; it cannot represent them all.

**P7 — Scale invariance.** Multiplying every class size by the same factor leaves `q` unchanged: only relative frequencies matter.

**P8 — Nodes never move.** A node keeps the top layer drawn at its insertion.

### 3.4 Online counts and insertion order

The counts in `q` are those of the nodes inserted so far. The policy is therefore **online**: it works when vectors arrive one by one and the final class sizes are unknown. The price is a dependence on insertion order.

- **Random order.** At time `t` the running count of class `c` is about `n_c · t/N`, so running frequencies approximate the final ones and the realised promotion should be close to the formula with final counts. The approximation is worst for the rarest classes, whose first occurrences give very noisy counts.
- **Rare classes arriving last.** Suppose a class of `n` vectors is inserted entirely at the end, `α = 1`. Its `k`-th node sees `n_c = k`, so `q_k ≈ (N/C)/k`. Summed over its nodes, the class receives `(N/C) · H(n)` units of promotion, where `H(n) = 1 + 1/2 + … + 1/n ≈ ln n + 0.58`, instead of the `N/C` it would receive with final counts. Example: `n = 20` gives `H(20) = 3.6`, so this class is promoted about 3.6 times more than intended, and the upper layers grow.
- **Classes in blocks** (all vectors of one class, then all of the next): every class goes through the same early phase, so most classes are over-promoted and layer sizes can grow well beyond `N/M^l`, violating P2.

The size of these effects for a given dataset is not derived analytically; it is measured by simulating the policy (Section 5.6, experiment X5a).

### 3.5 How the layers can affect search

The policy changes only which nodes are in which upper layer. Queries carry no label, and the search, the linking rule and layer 0 are the same as in HNSW. The only routes by which the policy can change a search result are:

1. **The layer-0 entry node.** Upper layers with more nodes near rare classes may bring rare-class queries closer to their neighbours before the layer-0 search starts, and frequent-class queries farther.
2. **The layer-0 graph.** Each inserted node also descends through the upper layers to find where to link, so the layer-0 graph may change slightly. Because the layer-0 links are chosen by a wide search (`efC`), this effect is expected to be small.

Since the layer-0 search with list size `ef` can recover from a poor starting point, any effect is expected to be **small and concentrated at low `ef` and small `k`**, and to shrink as `ef` grows. The experiments include two controls that bound the effect of route 1 for any layer policy:

- **No hierarchy**: the layer-0 search starts from the global entry point, skipping the descent.
- **Best entry**: the layer-0 search starts from the query's exact nearest neighbour.

---

## 4. Hypotheses

Mechanism hypotheses (M) concern what the policy does to the index. Efficacy hypotheses (E) concern search results and costs. Each lists the expectation and what a contrary or null result would mean.

### 4.1 Mechanism

| ID | Hypothesis | Expectation | Contrary or null result |
|---|---|---|---|
| **M1** Elasticity | In random order, the expected promotion probability to layer ≥ 1 falls with class size with log–log slope ≈ `−α` for large classes; the rarest classes deviate (noisy early counts, capping). The promotion observed in built indexes matches the promotion produced by simulating the policy alone with the same order. | Slope within ±0.05 of `−α` over classes with `n_c ≥ 32`; observed per-class promotion inside the simulated distribution. | Observed ≠ simulated: implementation error. Simulated slope far from `−α` for large classes: the approximation of Section 3.3 does not hold on this data. |
| **M2** Layer sizes | In random order, `\|L_l\|` and the number of layers equal those of `α = 0` within sampling noise, except for the mass lost to capping. | Ratio `\|L_l\|_α / \|L_l\|_0` within 1 ± 3% for `l ≤ 2`. | Systematic growth or shrinkage: P2 fails in practice. |
| **M3** Coverage | Class coverage of each layer grows with `α` up to the ceiling `min(1, \|L_l\|/C)` (P6). Above `l*`, only reweighting is possible. | Coverage increases monotonically with `α`; no layer exceeds the ceiling. | No increase: the policy does not change composition. |
| **M4** Order | Non-random orders over-promote: rare-last inflates the promotion of the late classes; class blocks inflate most classes and the upper layers. `α = 0` is unaffected (its layers do not depend on labels). | Inflation grows with `α`; rare-last ratio for late classes of the order of `H(n_c)`. | No inflation: the online estimate is robust to order. |
| **M5** Entry node | With `α > 0`, the layer-0 entry node of queries from rare classes is closer to the query (lower rank) and more often of the query's class; for frequent classes it is slightly farther. | Rank improvement in the rare tail, small degradation for the largest classes. | No change: the composition change does not reach the search. |
| **M6** Layer-0 invariance | The layer-0 graph is nearly unchanged by `α`: in-degree distribution and reachable fraction by class size are the same. | Differences below 1% of nodes. | Large changes: route 2 of Section 3.5 is relevant and must be analysed. |

### 4.2 Efficacy

| ID | Hypothesis | Expectation | Contrary or null result |
|---|---|---|---|
| **E0** Headroom | The gap between the best-entry control and normal search (what a better entry node could gain) is large only at low `ef` and small `k`. | Gap of several percentage points at `ef ≤ 4`, `k = 1`; under 0.5 points at `ef ≥ 32`. | Gap small everywhere: no layer policy can matter on this data; any null result of E1 is explained by this, not by the policy. |
| **E1** Rare classes gain | At equal cost, recall for queries of rare classes increases with `α`, mostly at low `ef`. | Positive, possibly small (≤ 1 point), vanishing as `ef` grows. | Null: the mechanism (M5) did not translate into results. Negative: the policy harms the classes it targets. |
| **E2** Trade-off | Frequent classes lose; the net effect depends on how queries are distributed over classes. With query weight `∝ n_c^β`, the best `α` decreases as `β` increases (alignment hypothesis: best `α ≈ 1 − β`). | Gain under class-uniform weighting (`β = 0`), loss or neutrality under proportional weighting (`β = 1`). | `α = 0` best for every `β`: the policy has no regime of benefit. |
| **E3** Conditions | The effect is absent without imbalance (placebo), grows with imbalance and with geometric separation of classes (how well class predicts location). | Placebo ≈ 0; monotone increase with imbalance ratio and separation. | Effect in the placebo: an artefact of the online counts. No dependence on separation: the mechanism is not class-geometric. |
| **E4** Scale and `M` | The effect is stable or grows with the number of classes; it decreases with `M` (fewer layers, more links). | Descriptive. | Degradation with `C`: the policy does not scale to many classes. |
| **E5** Costs | Build distance computations, memory of the upper layers and number of layers are equivalent to `α = 0` in random order; in adverse orders they grow. | Within ±3% in random order. | Larger cost in random order: hidden structural price. |

### 4.3 Confirmatory and exploratory

Only four tests are **confirmatory** (decided before any data, corrected for multiplicity, Section 9.4). They use the main experiment (iNaturalist, random order) and the contrast `α = 1` vs `α = 0`:

| ID | Quantity | Test |
|---|---|---|
| **C1** (M5) | Change in the median log-rank of the layer-0 entry node, tail queries, macro | Superiority (rank decreases) |
| **C2** (E1) | Change in recall@10, tail classes, macro, at the cost of `α = 0` with `ef = 16` | Superiority |
| **C3** (E2) | Change in recall@10, all queries, micro, same cost point | Non-inferiority, margin −0.5 points |
| **C4** (E5) | Ratio of build distance computations | Equivalence, margin ±3% |

The **tail** is the set of classes whose base size is at or below the 25th percentile of class sizes (for iNaturalist, `n_c ≤ 16`). Micro and macro are defined in Section 7.4.

M1 is a **manipulation check**: it verifies that the intervention happened as specified. It is reported but not part of the confirmatory family. Everything else is exploratory: reported with effect sizes and confidence intervals, without claims of significance.

---

## 5. Experimental protocol

### 5.1 Principles

1. **Paired comparison.** Within one replicate, every value of `α` uses the same base vectors, the same insertion order and the same random numbers `U`. The only difference between the indexes is `α`. Differences between `α` values are therefore not blurred by different random draws.
2. **One query sample, several query distributions.** Each dataset has one query set with a fixed number of queries per class. Results for any distribution of queries over classes are obtained by weighting (Section 7.4), without running again.
3. **Store returned neighbour ids, not scores.** Every quality metric is computed afterwards from the ids, the exact answers and the labels, so metrics can be added or corrected without rebuilding.
4. **Hierarchy controls in every build.** The no-hierarchy and best-entry searches (Section 3.5) run on every index.
5. **Fixed before running.** Grids, seeds, confirmatory tests and margins are fixed by this document.

### 5.2 Datasets

| Dataset | Role | Base | Queries | Classes and sizes | Embedding |
|---|---|---|---|---|---|
| **iNaturalist 2018** (images of species) | Realistic long tail with many classes and low separation. Main experiment, order, class-count, base-size and `M` studies. | 437,513 | 24,426 (3 held-out images per species) | 8,142; sizes 2–1,000, median 22, mean 53.7, ratio largest/smallest 500 | DINOv2-small, 384 dimensions |
| **CIFAR-100-LT** (100 object classes, long tail made by subsampling) | Imbalance as the only varying factor; placebo at ratio 1. | ≈ 10,900 at every ratio | 10,000 (official test split, 100 per class) | 100; exponential profile with ratio 1, 10 or 100 | DINOv2-small, 384 dimensions |
| **Synthetic Gaussian clusters** | Geometric separation as the only varying factor. | ≈ 10,900 | 10,000 (100 per class, drawn fresh) | 100; same profile as CIFAR-100-LT ratio 100 | 32 dimensions |

**Why these three.** iNaturalist answers whether the policy works on difficult real data, but there imbalance, number of classes and separation vary together. CIFAR-100-LT varies imbalance alone, with the same classes, embedding and base size. The synthetic data varies separation alone. Separation inside iNaturalist (purity of exact neighbours per class, Section 7.4) is used as a continuous covariate at no extra cost.

**Embedding.** DINOv2-small (a self-supervised image model, 384-dimensional output) is used for both image datasets so that differences between them do not come from the representation.

**iNaturalist preparation.** The official training and validation images are pooled; 3 images per species are held out as queries with a fixed seed; the rest form the base. Every query class is present in the base.

**CIFAR-100-LT preparation (matched size).** Classes are ranked at random (seeded) and class `k` (`k = 0 … 99`) keeps `round(m · r^(−k/99))` of its 500 training vectors, where `r` is the imbalance ratio and `m` the size of the largest class. `m` is chosen so that the total is the same for all ratios: `m = 500` for `r = 100` (total ≈ 10,899), `m = 278` for `r = 10` (total 10,907), `m = 109` for `r = 1` (total 10,900); in general `m` is the integer whose total is closest to 10,899. Example: at `r = 100`, the largest class keeps 500 vectors and the smallest 5. Matching the total removes the confusion between imbalance and base size.

**Synthetic preparation.** For each of 100 classes a centre is drawn from a 32-dimensional normal distribution with spread `σ`; each vector is the centre plus standard normal noise. 600 vectors are drawn per class; 100 become queries and the base keeps the CIFAR-100-LT ratio-100 profile. Two values of `σ` are calibrated once (on a separate seed) so that the macro purity@10 of exact search is ≈ 0.90 ("separated") and ≈ 0.35 ("mixed"), which brackets the real datasets.

**Resources.** The largest base (iNaturalist) takes 437,513 × 384 × 4 bytes = 672 MB as float32. One index adds about 60 MB of links. Each build process therefore needs under 1 GB, so up to 6 parallel builds fit in 16 GB with margin.

### 5.3 Fixed settings and grids

| Setting | Value | Reason |
|---|---|---|
| Metric | Cosine | Standard for these embeddings |
| `M` | 16 (8 and 32 only in experiment X6) | Common default; X6 checks generality |
| Layer-0 links | `2M` | Standard HNSW |
| `efC` | 200 in upper layers, 400 in layer 0 | Fixed construction quality |
| `α` | {0, 0.25, 0.5, 0.75, 1} in the main experiment; {0, 0.5, 1} or {0, 1} in secondary ones | 0 is HNSW; 1 gives equal class mass per layer (P3); 0.5 is the square-root compromise common in long-tail resampling; five evenly spaced values show the shape of the dose–response. Secondary experiments need only the direction. |
| `ef` | {1, 2, 3, 4, 6, 8, 10, 12, 16, 24, 32, 48, 64, 128, 256} | Dense where recall is far from 1 (where E0 predicts any effect), sparse where it saturates. 256 suffices for recall@10 near 1 on these sizes. |
| `k` | 1 (every `ef`) and 10 (`ef ≥ 10`) | `k = 1` reveals the low-budget regime; `k = 10` is the standard report. |
| Returned ids | `min(ef, 10)` per query | A search with list size `ef` cannot return more than `ef` results; its first result does not depend on `k`, so one search per `ef` serves both `k`. |

`ef < k` is not possible: a search cannot return more neighbours than its list holds. The low-budget regime is therefore studied with `k = 1` and `ef` from 1.

### 5.4 Replicates and seeds

A **replicate** is one index build, identified by a seed index `s`. From `s` three independent random streams are derived (with a seed-sequence generator), one for each source of randomness:

| Stream | Controls | Shared by |
|---|---|---|
| data | which classes and vectors enter (subsets, long tail, synthetic draws) | all `α`, all orders |
| order | the insertion permutation | all `α` of the same order type |
| policy | the numbers `U` | all `α` and all orders |

The derivation never uses `α`, so all `α` values of replicate `s` are paired. In iNaturalist with all classes, the data stream has no effect (the base is fixed), so replicates differ only in order and `U`.

Numbers of replicates:

| Experiment | `α = 0` and `α = 1` | Other `α` |
|---|---|---|
| X1 main (iNaturalist) | **10** | 5 |
| X2 imbalance, X3 separation | 10 | 10 (builds are cheap) |
| X4 classes | 5 | 5 |
| X5b order (index), X6 `M` | 3 | — |

Ten replicates in the confirmatory contrast keep the detectable effect below the 0.5-point margin even if replicates vary twice as much as expected (Section 9.6). Three replicates suffice where the expected effects are large structural changes reported descriptively.

### 5.5 Insertion orders

| Order | Definition |
|---|---|
| **Random** | Uniform random permutation of the base. Default everywhere. |
| **Rare last** | The classes in the smallest quarter by size (the tail) are inserted after all others; both parts in random order. |
| **Class blocks** | Classes in random order; all vectors of a class consecutively, in random order within the class. |

### 5.6 Experiments

| ID | Question | Hypotheses | Configuration | Builds | Priority |
|---|---|---|---|---|---|
| **X1** Main | Does the policy work as specified, and does it help rare classes at equal cost on realistic data? | M1–M3, M5, M6, E0–E2, E5; C1–C4 | iNaturalist, all classes, random order, `α` ∈ {0, 0.25, 0.5, 0.75, 1}, replicates per 5.4 | 35 | 1 |
| **X2** Imbalance | Does the effect require imbalance and grow with it? | E3, replication of E1/E2 | CIFAR-100-LT, matched size, ratios {1, 10, 100}, 5 `α`, 10 replicates | 150 | 2 |
| **X3** Separation | Does the effect depend on geometric separation of classes? | E3 | Synthetic, 2 separations, 5 `α`, 10 replicates | 100 | 3 |
| **X4a** Classes | How does the effect change with the number of classes at constant mean class size? | E4, M3 | iNaturalist subsets with 100, 1,000 and 3,000 classes (plus all classes from X1), `α` ∈ {0, 0.5, 1}, 5 replicates | 45 | 4 |
| **X4b** Base size | At a fixed number of classes, how does the effect change with the number of vectors? | E4, M3 | Measurements of the X1 builds (`α` ∈ {0, 1}, replicates 0–4) after inserting 10% and 30% of the base, `ef` ∈ {1, 2, 4, 10, 16, 32}, normal search only | 0 (reuses X1) | 4 |
| **X5a** Order, policy alone | How much does each order distort promotion and layer sizes? | M1, M4 | iNaturalist labels, 3 orders × 5 `α` × `M` ∈ {8, 16, 32} × 10 replicates; layers drawn without building a graph | 0 (simulation) | 1 (it also produces the reference for M1) |
| **X5b** Order, full index | Does the distortion change build cost, search cost and quality? | M4, E5 | iNaturalist, rare-last and class blocks, `α` ∈ {0, 1}, 3 replicates each | 12 | 5 |
| **X6** `M` | Is the effect specific to `M = 16`? | E4 | iNaturalist, `M` ∈ {8, 32}, `α` ∈ {0, 1}, 3 replicates | 12 | 6 (may be dropped) |

**Class subsets (X4a).** Classes are sorted by size and cut into as many equal strata as classes wanted; one class is drawn from each stratum. The subset keeps the shape of the size distribution and the mean class size (≈ 54), so the base grows with the number of classes: ≈ 5,400, 54,000 and 198,000 vectors. All base vectors and queries of the chosen classes are kept.

**What X4 allows and does not allow to conclude.**

- X4a varies `C` with mean class size constant, but `N` grows with `C`, and the classes chosen are, on average, less separated as `C` grows (more species, more look-alikes). X4a alone cannot attribute a trend to `C`.
- X4b varies `N` at fixed `C` (the inserted part of the same build, which by construction is identical to an index built from that prefix). Comparing X4a and X4b separates `C` from `N`: if an effect follows `N` in X4b with the same slope as in X4a, it is a size effect, not a class-count effect.
- Separation remains confounded with `C` in X4a. It is handled only statistically (per-class purity as covariate) and by X3 on synthetic data. Therefore the conclusion supported is **"how the effect varies with the number of classes on natural data"**, not "the number of classes causes the change".
- X4b has its own confound: early in the insertion the inserted part contains fewer vectors per class, and some classes may be missing (their queries are excluded at that checkpoint). Class-size groups are recomputed on the inserted part.

**What is dropped if X6 is cut.** All efficacy conclusions are then stated for `M = 16` only. The mechanism (M1, M4) remains established for `M` ∈ {8, 16, 32} through X5a.

**Complementary (only if time remains).** A synthetic class-count axis (`C` ∈ {30, 300}, fixed separation, `α` ∈ {0, 1}, 10 replicates) to separate `C` from separation causally; `α = 0.5` in X5b; full layer-0 graphs for one replicate per `α` in X1 (to compare links directly).

### 5.7 Measurement procedure per build

For each build and each measurement point (the full base, and the X4b fractions):

1. Insert the base in the replicate's order.
2. Record the structure (Section 6.3).
3. For every query: run the descent once (it does not depend on `ef`) and record the layer-0 entry node and the descent cost.
4. For every `ef` in the grid: run the layer-0 search from that entry node and record returned ids and costs.
5. Repeat step 4 for the two controls: from the global entry point (no hierarchy), and from the exact nearest neighbour (best entry).

### 5.8 Pilot, budget and execution order

**Pilot (before any definitive run).** One iNaturalist build with `α = 0` and one with `α = 1` running alongside 4 other processes, one CIFAR-100-LT build and one synthetic build. The pilot measures build time, query time, peak memory, the effect of sustained load on a fanless laptop (thermal throttling), and checks that two runs with the same seeds produce identical files.

**Planning estimates (to be replaced by pilot measurements).**

| Item | Estimate per build | Builds | CPU time |
|---|---|---|---|
| iNaturalist, all classes, `M = 16` (build + all searches) | ~8–11 min | 35 (X1) + 12 (X5b) | ~6–8.5 h |
| iNaturalist, `M = 8` / `M = 32` | ~0.6× / ~1.7× | 6 + 6 | ~2.4 h |
| iNaturalist subsets (100 / 1,000 / 3,000 classes) | seconds / ~0.5 min / ~3.5 min | 45 | ~1 h |
| CIFAR-100-LT, synthetic | ~15 s, ~5 s | 150, 100 | ~0.8 h |
| Exact neighbours, policy simulation, X4b | minutes | — | ~0.3 h |
| **Total** | | | **~10–13 h CPU** |

With 6 single-thread processes on a 10-core laptop (4 performance and 6 efficiency cores) and allowing for throttling, the effective throughput is assumed to be about 4 performance cores, giving **~3–5 hours of wall time**.

**Execution order** = priority order of Section 5.6, with the largest builds of each experiment started first so the slowest job does not run last.

**Decision rules (fixed in advance).**

- If an iNaturalist build takes more than 15 minutes under load: run X6 with 2 replicates; if still insufficient, run X5b before X6 and drop X6 (conclusions limited to `M = 16`).
- The 10 replicates of `α` ∈ {0, 1} in X1 are never reduced.
- If time is still insufficient, X5b and X6 use a stratified subset of 2,000 iNaturalist classes instead of all classes. X1 is never reduced.

---

## 6. Data to store

### 6.1 Rules

- Store raw only what cannot be recomputed cheaply and deterministically, or what guards against silent changes in code (for example, the drawn top layers).
- Store ids in the **dataset's own numbering**, not in insertion order. Exact answers and query sets then do not depend on the order and are stored once per dataset condition.
- Write each record once, at the stage that produces it. Everything else is derived during analysis.

### 6.2 Per dataset condition (dataset, preparation parameters, data stream)

Written once, before any build.

| Item | Format | Used by |
|---|---|---|
| Base ids, query ids (positions in the prepared dataset) | int32 arrays | Labels, class sizes, query weights, every analysis |
| Exact top-100 neighbours: ids and distances | int32 and float32, queries × 100 | Recall, tie handling, entry node in top-100 (M5), best-entry control |
| Exact top-10 within the query's class: ids | int32, queries × 10 | Same-class metrics (Section 7.4) |
| For X4b checkpoints: the same three items computed on each prefix | idem | X4b |

### 6.3 Per build

Written at the end of the build, before any search.

| Item | Format | Used by |
|---|---|---|
| Insertion permutation | int32 per node, stored once per (condition, order type, order stream) and shared by every `α` | Replaying running counts (M4), mapping node numbers to dataset ids |
| Top layer of every node | int8 per node | M1–M4, F1–F3 |
| Global entry point | one id | No-hierarchy control, descent analysis |
| Links of layers ≥ 1 | compact adjacency (≤ ~30,000 nodes × 16) | Upper-layer degree and class composition of neighbourhoods |
| In-degree of every node in layer 0 | int32 per node | M6 (orphan and hub nodes by class) |
| Layer-0 nodes not reachable from the entry point | list of ids | M6 |
| Build counters: distance computations, nodes visited, expansions per layer, seconds | integers and one float | E5, C4 |

Not stored, because derived: running counts and `q` at insertion (replayed from the permutation, labels and `α`), capped mass, layer sizes, coverage, memory of the upper layers (`Σ top_i × M × 4` bytes plus the fixed layer-0 size). The numbers `U` are regenerated from the policy stream if needed.

### 6.4 Per query, per build and measurement point

| Item | Format | Used by |
|---|---|---|
| Layer-0 entry node | int32 per query (independent of `ef`) | M5, C1 |
| Descent cost: distance computations and expansions per upper layer | int32 per query | Cost decomposition |
| Returned ids per `ef` | int32, `min(ef, 10)` per query and `ef` | Every quality metric |
| Layer-0 cost per `ef`: distance computations, nodes visited, expansions | int32 per query and `ef` | Cost per group, matched-cost comparison |
| Same two items for the no-hierarchy and best-entry controls | idem | E0 |
| Query batch wall time per `ef` | float | Sanity only |

Rank of the entry node is not stored: it is computed during analysis (Section 7.2) from the stored entry id.

### 6.5 Policy simulation (X5a)

| Item | Format | Used by |
|---|---|---|
| Promoted nodes per class and layer | int32, classes × layers, per (order, `α`, `M`, replicate) | M1 reference distribution, M4, F1, F3 |

### 6.6 Metadata (every record)

Dataset name and file checksums, preparation parameters, experiment, condition, replicate index and the three derived seeds, order type, `α`, `M`, `efC`, `ef` grid, `k` values, control type, protocol version, code revision, library versions, machine, start and end time.

### 6.7 Size

Per iNaturalist build: about 11 MB of returned ids, 4 MB of counters per search type, about 45 MB in total with controls. With about 70 iNaturalist builds and the smaller datasets the total is about 3–4 GB.

---

## 7. Metrics

### 7.1 Mechanism (layers)

**Promotion rate.** `π_c(l) = (nodes of class c with top ≥ l) / n_c`. Example: a class of 16 vectors with 3 nodes in layer ≥ 1 has `π = 0.19`. Limitation: very noisy for small classes; analysed by size range or by regression.

**Elasticity.** Slope of `ln π_c(1)` against `ln n_c`, fitted by weighted least squares (weights `n_c`) on classes with `n_c ≥ 32` (to avoid capping and noisy counts). Classes are first pooled in bins of width 0.25 in `ln n_c` (rate = promoted nodes / nodes of the bin, at the size-weighted mean `ln n_c`), because at high `α` large classes often have no promoted node and `ln 0` is undefined. Expected `−α` (P4). Reported for the policy simulation and for built indexes.

**Simulation agreement.** For each class, the observed promotion in a build is compared with the distribution of the same quantity over the X5a replicates with the same order type, `α` and `M`. Summary: fraction of classes whose observed value lies inside the central 95% of the simulated values (expected ≈ 95%).

**Coverage.** `cov(l)` = fraction of classes with at least one node in layer ≥ `l`, shown with its ceiling `min(1, |L_l|/C)`. Example: 1,549 of 8,142 classes in layer 2 gives 0.19 against a ceiling of 0.21. Limitation: one node counts as coverage.

**Effective number of classes.** `exp(H_l) / C`, where `H_l = −Σ_c s_c ln s_c` and `s_c` is the share of layer `l` held by class `c`. Equals 1 when all classes have equal shares. Example: two classes with shares 0.9 and 0.1 give `exp(0.325)/2 = 0.69`. Limitation: ignores geometry.

**Layer-size ratio and capped mass.** `|L_l|_α / |L_l|_0`; and `Σ_i (q_i/M^l − min(1, q_i/M^l)) / (N/M^l)`, the fraction of the intended layer lost to capping.

### 7.2 Entry node

**Entry rank.** Position of the layer-0 entry node among all base vectors sorted by distance to the query. If the entry is among the exact top-100, the rank is exact. Otherwise it is estimated from a fixed random sample of `R = 1,000` base vectors (the same sample for every query and every build of a condition): if `m` sampled vectors are closer than the entry, rank ≈ `N · (m + 0.5) / R`. Example: `m = 3`, `N = 437,513` gives rank ≈ 1,531. Analysed on a log scale. Limitation: resolution of about `N/R` outside the top-100.

**Entry in top-100.** 1 if the entry node is among the exact 100 nearest neighbours.

**Same-class entry.** 1 if the entry node has the query's class. Compared with the same indicator for the exact nearest neighbour (what geometry allows).

### 7.3 Graph

**In-degree and orphans by size range.** Mean in-degree in layer 0 and fraction of nodes with in-degree 0, per class-size range. **Unreachable fraction:** fraction of layer-0 nodes not reachable from the entry point following links, per size range.

### 7.4 Retrieval quality

Let `R_k` be the first `k` returned ids, `G_k` the exact `k` nearest neighbours, `d_k` the distance of the `k`-th exact neighbour, and `S_c` the base vectors of the query's class.

**Recall@k (tie-aware).** `|{r ∈ R_k : d(q, r) ≤ d_k · (1 + 10⁻⁶)}| / k`. A returned vector at exactly the same distance as the `k`-th true neighbour counts as correct, so duplicates and rounding do not penalise the index. Example: 9 of 10 returned within `d_10` gives 0.9.

**Embedding ceiling (normalised purity).** `|G_k ∩ S_c| / min(k, n_c)`: the fraction of the exact neighbours that share the query's class, relative to the most possible. It depends only on the data, not the index. Example: 4 same-class items among the exact top-10, class of 5 vectors: `4/5 = 0.8`.

**Same-class recall SCR@k.** `|R_k ∩ G_k ∩ S_c| / |G_k ∩ S_c|`, defined when the exact top-`k` contains at least one item of the query's class. Of the same-class neighbours that exact search finds, the fraction the index also finds. This isolates the index's loss on the neighbours the policy is meant to help, separating it from the limits of the embedding. Example: exact top-10 contains 4 items of the class, the index returns 3 of them: SCR = 0.75. Limitation: defined only on eligible queries; eligibility depends only on exact search, so the same queries enter for every `α`.

**Other-class recall.** The same with `G_k \ S_c`: the other side of the trade-off.

**Purity difference.** `|R_k ∩ S_c|/k − |G_k ∩ S_c|/k`. Can be positive: the index may return same-class items beyond the exact top-`k`.

**Aggregation over queries.** Each query `q` in class `c` gets a weight; with `m_c` queries in class `c`:

| Aggregate | Weight | Scenario |
|---|---|---|
| **Micro** | `∝ n_c / m_c` | Queries follow the data distribution (usual ANN benchmark) |
| **Macro** | `∝ 1 / m_c` | Every class matters equally (long-tail evaluation) |
| **β-family** | `∝ n_c^β / m_c`, `β ∈ [−1, 1]` | Generalises both; `β < 0` favours rare classes |

Example: two classes of 1,000 and 10 vectors, 3 queries each, mean recall 0.90 and 0.60. Macro = 0.75; micro = `(1000·0.90 + 10·0.60)/1010 = 0.897`.

**By size range.** Fixed ranges of class size: 2–3, 4–7, 8–15, 16–31, 32–63, 64–127, 128–255, 256+. A range with fewer than 30 queries in a build is shown faded. **Tail**: classes with `n_c` ≤ 25th percentile of class sizes.

### 7.5 Cost

**Distance computations per query**, split into descent and layer 0, always averaged over the same queries as the quality it accompanies (per group, not global). This count does not depend on the machine.

**Quality at matched cost.** For a group of queries, take the mean cost of `α = 0` at a reference `ef` (`ef_ref`); read the `α` curve (quality against log cost, interpolated linearly between measured `ef` points, recall made non-decreasing by a running maximum) at that cost. No extrapolation: if the cost lies outside the `α` curve, the value is missing and reported as such. Reference points: `ef_ref` ∈ {1, 2, 4} for `k = 1` and {10, 16, 32} for `k = 10`; the confirmatory point is `ef_ref = 16`, `k = 10` (moved from 10 after the pilot; Section 11, item 8). Example: `α = 0` costs 280 distances at `ef = 10`; the `α = 1` curve has (260, 0.850) and (300, 0.880); in log cost 280 is 52% of the way, so the value is 0.8655.

**Cost at target recall.** Cost needed to reach recall 0.90, 0.95, 0.99, as a ratio to `α = 0`.

**Build and memory.** Build distance computations relative to `α = 0`; number of layers; memory of upper layers (derived).

### 7.6 Variability

Standard deviation over replicates of every paired difference; fraction of replicates in which `α > 0` is better.

---

## 8. Analyses and figures

Each figure lists its axes, data, hypothesis, and how to read it. "Favourable" means favourable to the policy working as intended.

| ID | Axes and content | Data | Hypothesis | Favourable | Unfavourable or null |
|---|---|---|---|---|---|
| **F1** Elasticity | x: `log n_c`; y: `log π_c(1)` (panels: `l = 1, 2`); lines per `α`; band = simulated 95% range; dashed = slope `−α` | top layers, X5a | M1 | Points inside the band; slope ≈ `−α` for large classes | Points outside the band (implementation error); slope far from `−α` |
| **F2** Layer composition | x: layer; y: coverage and effective number of classes; lines per `α`; shaded ceiling | top layers | M2, M3 | Coverage rises with `α` up to the ceiling; layer sizes unchanged | No change, or layer sizes drift |
| **F3** Order | x: `log n_c`; y: realised / intended promotion; panels: orders; lines per `α`; inset: `\|L_l\|` ratio | X5a | M4 | ≈ 1 in random order | Large inflation in random order |
| **F4** Entry quality | x: size range; y: median log entry rank (with CI); lines per `α`; reference line: best-entry (rank 1) | entry ids, exact answers, sample | M5, C1 | Rank falls in small ranges, small rise in large ranges | No change in any range |
| **F5** Layer-0 graph | Bars: in-degree, orphan and unreachable fractions by size range, per `α` | structure | M6 | No difference | Systematic differences |
| **F6** Quality vs cost | x: log distance computations; y: recall@1 and recall@10; panels: micro, macro, smallest/median/largest range; lines per `α` + no-hierarchy + best-entry | ids, costs | E0, E1, E2 | `α > 0` above `α = 0` in small ranges at low cost, within the band between the controls | Curves overlap; or the band between controls is narrow (no headroom for any policy) |
| **F7** Regime map | x: `ef_ref`; y: size range; colour: matched-cost change in recall (`α = 1` vs `0`), marked where the CI excludes 0 and where it exceeds the margin; panels: datasets | ids, costs | E1, E2 | Effect concentrated at low `ef` in small ranges | Null or scattered without pattern |
| **F8** Query distribution | x: `β`; y: net matched-cost change; lines per `α`; marks at `β = 0` (macro) and `β = 1` (micro) | ids, weights | E2 | A crossing point, best `α` decreasing with `β` | `α = 0` best for every `β` |
| **F9** Embedding vs index | x: size range; y: embedding ceiling, SCR per `α`, other-class recall per `α` | exact answers | E1, E3 | SCR rises with `α` in small ranges without loss of other-class recall | Gains only in purity, not SCR (embedding effect, not index) |
| **F10** Conditions | x: factor (imbalance ratio; separation; number of classes; base fraction; `M`); y: matched-cost change for tail-macro and micro, with CI | X2, X3, X4, X6 | E3, E4 | Placebo ≈ 0, increase with imbalance and separation | Effect in the placebo (artefact) |
| **F11** Costs | Ratios to `α = 0`: build distances, upper-layer memory, number of layers, cost at target recall; by experiment and order | build counters, structure | E5, M4 | Within ±3% in random order | Larger costs in random order |
| **F12** Variability | Per-replicate paired differences for C1–C4 (dot plot) with mean and CI | X1 | Statistical plan | Consistent sign across replicates | Sign flips dominated by noise |

**Confirmatory report.** A single table with C1–C4: estimate, CI, adjusted p-value, decision, and the margin.

---

## 9. Statistical plan

### 9.1 Unit and scope of inference

The **experimental unit is the build**. Queries inside a build share the same graph and are not independent replicates. For each build and each quantity, all per-query values are first combined into one number (with the weights of Section 7.4). Inference is over these per-build numbers.

Inference is **conditional on the dataset**: it concerns the given classes and query set, and the variability that comes from building the index (order and random numbers, plus data sampling where it exists). It does not claim generalisation to other classes or datasets; that is addressed by comparing datasets, not by a statistical test.

### 9.2 Paired differences and intervals

For replicate `s`, `D_s = estimate(α, s) − estimate(0, s)`. With `B` replicates, mean `D̄`, standard deviation `s_D`:

```
CI 95% = D̄ ± t(0.975, B−1) · s_D / √B
```

Example: `B = 10`, `D̄ = 0.6` points, `s_D = 0.4`: standard error `0.4/√10 = 0.126`, `t(0.975, 9) = 2.262`, CI = [0.31, 0.89].

For ratios (costs), the analysis uses `ln(ratio)` and transforms the interval back.

### 9.3 Tests

- **Superiority (C1, C2):** one-sided paired t-test of `D̄` against 0.
- **Non-inferiority (C3):** the lower bound of the one-sided interval at the adjusted level must exceed −0.5 points.
- **Equivalence (C4):** two one-sided tests: the interval at the adjusted level (90% when unadjusted) for `ln(ratio)` must lie within `ln(0.97)` and `ln(1.03)`.

### 9.4 Multiple comparisons

The confirmatory family C1–C4 (Section 4.3) is corrected with **Holm's procedure** at family level 0.05: sort the four p-values; compare the smallest with 0.05/4, the next with 0.05/3, and so on, stopping at the first that fails. Example: p = 0.004, 0.011, 0.030, 0.20 → 0.004 < 0.0125 ✓, 0.011 < 0.0167 ✓, 0.030 > 0.025 ✗: C-tests ranked 1 and 2 are significant.

Exploratory results get estimates and 95% CIs only, without p-values or claims.

### 9.5 Effect size and practical relevance

Effects are reported in natural units (percentage points of recall, percent of cost) and as standardised paired effect `d_z = D̄ / s_D`. Practical relevance is judged against fixed margins: **0.5 points** of recall at matched cost and **3%** of cost. A result is "relevant" when the CI lies above the margin, "negligible" when it lies within ± the margin, and "inconclusive" otherwise. Statistical significance alone is not a claim of relevance.

### 9.6 Significance threshold and power

These are different quantities:

- **Significance threshold:** the smallest mean difference that would be declared significant, `t(1 − a, B−1) · s_D / √B`, where `a` is the per-test level.
- **Power:** the probability of declaring significance when a true effect `δ` exists. An effect is detected with 80% power when `δ ≈ (t(1 − a, B−1) + t(0.80, B−1)) · s_D / √B`.

For the strictest Holm step (`a = 0.0125`, one-sided):

| `s_D` | `B = 5` threshold / 80%-power effect | `B = 10` threshold / 80%-power effect |
|---|---|---|
| 0.2 points | 0.31 / 0.40 | 0.17 / 0.23 |
| 0.4 points | 0.63 / 0.79 | 0.34 / 0.45 |

(`t(0.9875, 4) ≈ 3.50`, `t(0.80, 4) = 0.94`, `t(0.9875, 9) ≈ 2.69`, `t(0.80, 9) = 0.88`.)

`s_D` at the confirmatory point is unknown before running. With 10 replicates, an effect equal to the 0.5-point margin is detected with at least 80% power for `s_D` up to about 0.4 points; with 5 it is not. This is why `α` ∈ {0, 1} in X1 has 10 replicates. If the observed `s_D` exceeds 0.45, the result must be described as underpowered for the margin rather than as evidence of no effect.

### 9.7 Per-class and per-query analyses

No test is run per class (thousands of classes would produce false positives). The dependence on class size is summarised by the slope of per-class mean differences against `log n_c` within each build, then by the paired interval of that slope over builds. Per-range values (Section 7.4) are reported with intervals over builds.

**Bootstrap over classes (descriptive only).** Resampling classes with their queries shows how much an aggregate depends on which classes happen to be in the dataset (heterogeneity of the effect across classes). It is shown as a secondary interval and never used for decisions, because inference is conditional on the dataset.

### 9.8 Variance sources

In X2 the data, order and policy streams are distinct, and replicates vary all three. The spread of `D_s` across replicates is reported per experiment. A complementary crossed design (5 data streams × 5 policy streams, `α` ∈ {0, 1}, CIFAR-100-LT ratio 100) estimates the share of each source if time remains.

---

## 10. Limitations

1. **One embedding model and one metric.** All real data use DINOv2-small and cosine distance. Other models may place classes differently.
2. **Inference is conditional on each dataset.** Generality is argued from agreement across three datasets of different nature, not from a statistical test.
3. **Fixed query images in iNaturalist.** Only 3 queries per species; the micro aggregate relies on few queries for the largest classes and is the noisier of the two.
4. **Online policy and order.** Results in random order describe static indexes built from shuffled data. Streams with structured arrival are covered only by the order experiments with few replicates.
5. **`M` couples two effects.** It sets both the number of links and how fast layers shrink; X6 cannot separate them.
6. **Class count is confounded with separation** on natural data (Section 5.6).
7. **Synthetic data are simple**: isotropic Gaussian clusters, 32 dimensions. They isolate separation but do not reproduce the structure of real embeddings.
8. **Fixed construction quality** (`efC`). A weaker graph might make the entry node matter more.
9. **Wall-clock times** come from one laptop under shared load and are reported only as a sanity check; distance computations are the cost measure.
10. **Entry rank outside the top-100 is estimated** with a resolution of about `N/1000`.

---

## 11. Open points

1. **Pilot measurements** may change the replicate counts of X5b and X6 through the decision rules of Section 5.8; the confirmatory design does not change.
2. **Calibration of the synthetic separations** (the two values of `σ`) was done once before X3, on seeds no replicate uses (mean over three seeds, bisection on macro normalised purity@10 of exact cosine search): `σ = 1.24` gives 0.900 ("separated") and `σ = 0.688` gives 0.349 ("mixed"); per-seed values vary by about ±0.013.
3. **Margins (0.5 points, 3%)** are judgements of practical relevance, fixed before data. Readers with other needs can reinterpret the intervals against their own margins.
4. **Alignment hypothesis (E2).** If F8 supports it, an `α` chosen from the expected query distribution, or values of `α` above 1, would be natural next steps; both are outside this plan.
5. **Order robustness.** If X5 shows large distortions, variants of the policy (smoothed counts, counts fixed in advance for static builds) are future work; they are not evaluated here.
6. **Variance decomposition** (Section 9.8) runs only if time remains; without it, the sources of replicate variability are not separated.
7. **No-hierarchy reference of F4 (decided: dropped).** Without the hierarchy every query enters layer 0 at one fixed node, the global entry point, so its rank is that of a node unrelated to the query: about uniform over the base, median ≈ `N/2` (log₁₀ ≈ 5.3 for iNaturalist), whatever `α`. Measuring it would confirm a known value, tests no hypothesis, and on the same axis would compress the differences between `α` (about 0.2 in log rank) out of view. What the hierarchy is worth is measured where it matters, in quality and cost: the no-hierarchy search is stored and drawn in F6 (E0). F4 draws the best-entry reference only; the global entry point id stays stored.
8. **Confirmatory point at matched cost (pilot finding, decided: `ef_ref = 16`).** In the pilot pair (iNaturalist, replicate 0), `α = 1` costs about 2% more distance computations than `α = 0` at every `ef` (descent equal, layer 0 more expensive). For `k = 10` the curve of `α = 1` starts at `ef = 10`, so the cost of `α = 0` at `ef_ref = 10` (317 for all queries, micro) lies below it (324) and, with no extrapolation (Section 7.5), C3 has no value; C2 (tail, macro) was defined in the pilot only by a small margin. The choice of `ef_ref` affects the analysis only, never the stored runs. **Decision:** the confirmatory point moves to `ef_ref = 16`, `k = 10`, the next reference point, where the cost of `α = 0` lies well inside the `α = 1` curve. The reason is the cost structure alone, decided before any definitive run; the pilot is one pair and gives no inference on effects. `ef_ref = 10` stays in F7 as an exploratory point. The per-class analyses (Section 9.7) and F8–F10 use the same point.
