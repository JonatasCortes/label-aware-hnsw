# Study protocol

This document describes the study: the question, what we expected to see before running anything, how each experiment is set up, how every number is measured, and how we decide whether a result counts. It is written so that someone who has never seen the project can follow it.

It also works as a **pre-registration**. Every test that we call *confirmatory* was written here, and committed to the repository, before the data that answer it existed. The commit date is the proof. The study runs in two rounds:

- **Round 1** (registered and run on 8 December 2026): the main experiment and its four confirmatory tests, C1 to C4, plus the secondary experiments.
- **Round 2** (registered in this version of the document, before any of its runs): four new confirmatory tests, C5 to C8, on data nobody has seen yet. One of them uses a new dataset, Places-LT. Round 2 also completes some secondary experiments with more replicates.

Changes made after a round was registered are listed, with their reasons, in [Deviations](#11-deviations-from-the-registered-plan).

---

## Contents

1. [The question](#1-the-question)
2. [Terms used throughout](#2-terms-used-throughout)
3. [What we expect](#3-what-we-expect)
4. [Datasets](#4-datasets)
5. [Experiments](#5-experiments)
6. [How each build is measured](#6-how-each-build-is-measured)
7. [Metrics](#7-metrics)
8. [How results are judged](#8-how-results-are-judged)
9. [Confirmatory tests](#9-confirmatory-tests)
10. [Rules fixed in advance](#10-rules-fixed-in-advance)
11. [Deviations from the registered plan](#11-deviations-from-the-registered-plan)
12. [Limitations](#12-limitations)
13. [Future work](#13-future-work)

---

## 1. The question

**Nearest-neighbour search** finds, among millions of stored vectors, the ones closest to a query vector. Images and texts are turned into such vectors by neural networks, so that similar objects end up close together. Comparing the query with every stored vector is exact but slow, so in practice an **approximate index** is used: it checks only a small part of the collection and accepts occasionally missing a true neighbour.

**HNSW** is one of the most widely used approximate indexes. It organises the vectors in layers, like a map with several zoom levels. Every vector sits in the bottom layer. A small random sample, about 1 in 16, also sits in layer 1; about 1 in 256 sits in layer 2, and so on. A search starts at the top, where there are few vectors, moves towards the query, and drops one layer at a time until it reaches the bottom. There it runs a broader search, keeping a list of the best candidates found so far. The size of that list, called **`ef`**, is the knob that trades accuracy for work.

Which vectors reach the upper layers is decided by chance, the same for every vector. In collections where some classes (species, products, scene types) have thousands of examples and most have only a handful, the upper layers are therefore filled mostly with vectors from the large classes. A query about a rare class may start its bottom-layer search far from where that class lives.

**The label-aware HNSW (LAHNSW)** changes one thing: the chance that a vector is promoted to the upper layers now depends on how common its class is. Vectors of rare classes are promoted more often, vectors of common classes less often, and the expected size of every layer stays exactly as in HNSW. A single parameter, **`α`** (alpha) between 0 and 1, sets how strong the adjustment is. With `α = 0` the index is the original HNSW; with `α = 1` every class gets, on average, the same number of nodes in each upper layer. Nothing else changes: the links between vectors, the search procedure and the bottom layer work as in HNSW, and queries need no label.

The study asks three things:

1. **Mechanism.** Does the policy change the upper layers the way it is meant to?
2. **Efficacy.** Does it make searches better for queries of rare classes, how much does it cost the common classes, and does it cost extra work?
3. **Conditions.** When does it help: with how much imbalance, how well separated the classes are, how many classes, how many vectors, in which insertion order, with how many links per node?

---

## 2. Terms used throughout

| Term | Meaning |
|---|---|
| **Base** | The vectors stored in the index. Its size is `N`. |
| **Query** | A vector we search for. Queries are never part of the base. |
| **Class** | The label of a vector (a species, a scene type). The index uses labels only to decide promotions; queries carry no label. |
| **Class size** `n_c` | How many base vectors the class has. |
| **Tail** | The rare classes: those whose size is at or below the 25th percentile of class sizes in the base. In iNaturalist this means 16 vectors or fewer; in Places-LT, 25 or fewer. |
| **Size range** | Classes grouped by size: 2–3, 4–7, 8–15, 16–31, 32–63, 64–127, 128–255 and 256 or more vectors. |
| **`M`** | The number of links each node keeps in the upper layers (twice that in the bottom layer). It also sets how fast layers shrink: each layer is about `M` times smaller than the one below. The default is 16. |
| **Layer 0 entry node** | The node where the descent through the upper layers ends and the bottom-layer search begins. |
| **`ef`** | The number of candidates the bottom-layer search keeps. Larger `ef` means more accurate and more work. |
| **`k`** | How many neighbours a search returns. We study `k = 1` (the single nearest neighbour) and `k = 10`. |
| **Recall@k** | The fraction of the true `k` nearest neighbours that the search returned. Recall@1 is simply whether the nearest neighbour was found. |
| **Cost** | The number of distances computed during a search, descent included. It does not depend on the machine, unlike time. |
| **Equal cost** (matched cost) | Comparing two indexes at the same amount of work: we take the cost of HNSW at a given `ef` and read the other index's recall at that same cost (Section 7.4). |
| **Build** | One index, built once from one shuffled base. |
| **Replicate** | One repetition of a build with new random choices (insertion order and promotion draws). Replicate number `s` of every `α` uses the same random choices, so two builds with the same replicate number differ only in `α`. |
| **Paired difference** | For one replicate, the value with `α > 0` minus the value with `α = 0`. All conclusions are based on these. |
| **Query mix** | How much each class counts when averaging over queries. **Per class** (also called *macro*): every class counts equally, as when every class is equally likely to be searched for. **Per vector** (also called *micro*): each class counts in proportion to its size, as when searches follow the data. |
| **Confirmatory** | A test written down before its data existed, with a fixed decision rule and correction for multiple testing. Its result is a conclusion. |
| **Exploratory** | Everything else. Reported with estimates and 95% intervals, without claims of significance. Its result is evidence to be confirmed later. |

---

## 3. What we expect

Each expectation below has a short name used in reports and figures, and says what would count against it. The M expectations are about the mechanism, the E expectations about search results and costs.

### 3.1 Mechanism

**M1 — Promotion follows the formula.** With `α > 0`, the chance that a vector is promoted falls with the size of its class, by the amount the formula predicts: at `α = 0.5`, a class 100 times larger is promoted 10 times less often; at `α = 1`, 100 times less often. On a log-log scale this is a straight line with slope `−α`, and we expect the measured slope within 0.05 of `−α` for classes of at least 32 vectors. Smaller classes deviate on purpose: a class of 2 vectors may already be promoted every time, and the policy cannot promote it more. We also run the policy alone, without building any index, with exactly the same random choices; the built index must reproduce those promotions class by class. *Against it:* a different slope, or a built index that does not match its simulation, would mean an implementation error. M1 is a **manipulation check**: it confirms that the intervention happened as designed.

**M2 — Layers keep their size.** In random insertion order, each upper layer has the same number of nodes as in HNSW, within 3%. *Against it:* layers that grow or shrink would mean the policy changes the index's memory and search cost, not only its composition.

**M3 — Rare classes appear in the upper layers.** The fraction of classes that have at least one node in each upper layer grows with `α`. It cannot exceed a ceiling: a layer with fewer nodes than there are classes cannot contain every class. In iNaturalist, layer 1 has about 27,000 nodes for 8,142 classes, so every class could appear; layer 2 has about 1,700 nodes, so at most 21% of the classes can. *Against it:* no increase would mean the policy does not change who is in the upper layers.

**M4 — Insertion order matters.** The policy counts classes as vectors arrive, because in a real system the final class sizes are not known in advance. If rare classes arrive last, or each class arrives as one block, the early counts mislead the policy and it promotes too much. We expect larger upper layers in those orders, growing with `α`, and no effect at all for `α = 0`. *Against it:* no distortion would mean the online counts are robust to order.

**M5 — Rare-class queries start closer.** With `α > 0`, the descent through the upper layers ends nearer to queries of rare classes, and more often inside their class. For the largest classes it ends slightly farther. *Against it:* no change would mean the new composition of the upper layers does not reach the search.

**M6 — The bottom layer is unchanged.** The links in the bottom layer are built by a wide search that does not depend on the upper layers much, so they should be practically the same for every `α`: differences below 1% of nodes.

### 3.2 Efficacy

**E0 — There is room to improve.** Two control searches bound what any change to the upper layers could achieve. The *no hierarchy* search skips the upper layers and starts the bottom search from a fixed node. The *best entry* search starts it from the query's true nearest neighbour. The gap between a normal search and the best-entry search is the most a better upper layer could gain. We expect that gap to be large only with small `ef` and `k = 1`, and under 0.5 points of recall from `ef = 32` on. *Against it:* a small gap everywhere would mean no layer policy can matter on this data.

**E1 — Rare classes gain at equal cost.** At the same cost as HNSW, recall for queries of rare classes rises with `α`, mostly at small `ef`, and the gain shrinks as `ef` grows. *Against it:* no gain would mean the better starting point (M5) is not turned into better results; a loss would mean the policy hurts the classes it targets.

**E2 — Common classes pay, and the net result depends on the query mix.** Queries of common classes lose some recall. Whether the policy helps overall depends on how often each class is searched for: we expect a net gain when every class is equally likely to be searched (per-class mix) and a net loss or no change when searches follow the data (per-vector mix). More generally, if class `c` is searched in proportion to `n_c^β`, the best `α` should fall as `β` grows; a simple guess is best `α ≈ 1 − β`.

**E3 — Imbalance and separation drive the effect.** With balanced classes there should be no effect at all; this is our placebo. The effect should grow with imbalance and with how clearly classes occupy separate regions of the space.

**E4 — Scale and `M`.** We describe how the effect changes with the number of classes, the number of vectors and `M`, without a prior direction.

**E5 — No hidden costs.** In random order, the work to build the index, the memory of the upper layers and the number of layers stay within 3% of HNSW. In adverse orders they may grow.

---

## 4. Datasets

| Dataset | Why it is in the study | Base | Queries | Classes and sizes |
|---|---|---|---|---|
| **iNaturalist 2018** (photos of species) | Realistic long tail with many classes that are hard to tell apart. Main experiment. | 437,513 | 24,426: 3 held-out photos of every species | 8,142 classes; from 2 to 1,000 vectors, median 22 |
| **Places-LT** (photos of scenes) | A second realistic long tail in a different domain, never looked at before round 2. Replicates the main experiment. | 62,500 | 36,500: the official Places365 validation photos, 100 per class | 365 classes; from 5 to 4,980 vectors, median 72 |
| **CIFAR-100-LT** (small photos of objects) | Changes imbalance alone. The same classes, embedding and base size at every imbalance ratio. | 10,899 | 10,000: the official test photos, 100 per class | 100 classes; largest to smallest class ratio 1 (balanced), 10 or 100 |
| **Synthetic** (Gaussian clusters, 32 dimensions) | Changes class separation alone. | 10,899 | 10,000, 100 per class | 100 classes, the same sizes as CIFAR-100-LT ratio 100 |

All photos are turned into vectors with the same model, **DINOv2-small** (384 numbers per photo), so differences between datasets do not come from the representation. Distance is the **cosine distance**: 0 for vectors pointing the same way, 1 for perpendicular ones.

**How each set is built:**

- **iNaturalist 2018.** The official training and validation photos are pooled. Three photos of every species are set aside as queries with a fixed random seed; the rest form the base.
- **Places-LT.** We use the published Places-LT lists without changes: the 62,500 training photos of the long-tailed split form the base, and the 36,500 photos of its test split (which is the official Places365 validation set) form the queries. The photos are the 256 × 256 versions of Places365-Standard. Like iNaturalist, they are resized and the central 224 × 224 square is embedded.
- **CIFAR-100-LT.** For each replicate, the classes are ranked in a random order and class number `k` (from 0 to 99) keeps `round(m · r^(−k/99))` of its 500 training photos, where `r` is the imbalance ratio. The size of the largest class, `m`, is chosen so that every ratio has about the same base size, 10,899 vectors. This separates imbalance from base size.
- **Synthetic.** Each of the 100 classes has a random centre; each vector is that centre plus random noise. The spread of the centres decides how separated the classes are. Two spreads were calibrated once, on random seeds that no replicate uses, so that among the 10 exact nearest neighbours of a query 90% ("separated", spread 1.24) or 35% ("mixed", spread 0.688) belong to the query's class.

---

## 5. Experiments

All experiments use random insertion order and `M = 16` unless they say otherwise. "Builds" counts indexes. The round column shows when each part was registered.

| ID | Question | Setup | Replicates | Round |
|---|---|---|---|---|
| **X1** Main | Does the policy work as designed and help rare classes at equal cost? | iNaturalist; `α` = 0, 0.25, 0.5, 0.75 and 1 | 10 for `α` = 0 and 1; 5 for the others | 1 |
| **X2** Imbalance | Does the effect need imbalance, and does it grow with it? | CIFAR-100-LT at ratios 1, 10 and 100; five `α` | 10 | 1 |
| **X3** Separation | Does the effect depend on how separated the classes are? | Synthetic, separated and mixed; five `α` | 10 | 1 |
| **X4a** Number of classes | How does the effect change with the number of classes? | iNaturalist subsets of 30, 100, 300, 1,000 and 3,000 classes, plus all classes from X1; `α` = 0, 0.5 and 1 | 10 | 1 (100, 1,000 and 3,000 classes with 5 replicates); extended in round 2 |
| **X4b** Number of vectors | At a fixed number of classes, how does it change with the base size? | The X1 builds measured after inserting 10% and 30% of the base; `α` = 0 and 1 | 5 | 1 |
| **X5a** Order, policy alone | How much do insertion orders distort promotions? | iNaturalist labels; random, rare classes last, and classes in blocks; five `α`; `M` = 8, 16 and 32; no index is built | 10 | 1 |
| **X5b** Order, full index | Does that distortion change costs and quality? | iNaturalist; rare classes last and classes in blocks; `α` = 0 and 1 | 10 | 1 (3 replicates); extended in round 2 |
| **X6** Links per node | Is the effect specific to `M = 16`? | iNaturalist; `M` = 8 and 32; `α` = 0 and 1 | 10 | 1 (3 replicates); extended in round 2 |
| **X7** Places-LT | Does the main result hold on another dataset? | Places-LT; five `α`; also the policy alone with the same random choices, for M1 | 10 | 2 |
| **X8** iNaturalist, new replicates | Does the low-budget effect hold on builds nobody has seen? | iNaturalist; replicates 10 to 19; `α` = 0, 0.5 and 1 | 10 | 2 |

**Subsets of classes (X4a).** Classes are sorted by size and cut into as many equal groups as classes wanted; one class is drawn from each group. A subset therefore keeps the shape of the size distribution and an average of about 54 vectors per class, so the base grows with the number of classes: about 1,600 vectors for 30 classes and 198,000 for 3,000. Each replicate draws its own subset.

**What X4 can and cannot show.** In X4a the number of classes and the number of vectors grow together, and on natural data larger subsets also contain more look-alike classes. X4b varies only the number of vectors, with all classes present. Comparing the two separates "more classes" from "more vectors". The link with separation can only be described, not isolated; X3 isolates it on synthetic data.

**Insertion orders.** *Random*: a uniform shuffle, the default. *Rare classes last*: the tail classes are inserted after all others, each part shuffled. *Classes in blocks*: classes in random order, all vectors of a class together.

**How replicates are paired.** From a replicate number three independent random streams are derived: one for the data (which classes and vectors enter, when that is random), one for the insertion order, and one for the promotion draws. None of them depends on `α`, so the builds of one replicate differ only in `α`. Replicates 10 to 19 of iNaturalist (X8) were never used in round 1.

---

## 6. How each build is measured

For every build, and for the partial bases of X4b:

1. Insert the base in the replicate's order.
2. Record the structure: each node's top layer, the links of the upper layers, the in-degree of every bottom-layer node and which nodes cannot be reached.
3. For every query, run the descent once and record where it ends (the layer 0 entry node) and what it cost. The descent does not depend on `ef`.
4. For each `ef` in 1, 2, 3, 4, 6, 8, 10, 12, 16, 24, 32, 48, 64, 128 and 256, run the bottom-layer search from that entry node and record the returned ids and the cost.
5. Repeat step 4 from the two control starting points: no hierarchy and best entry.

Only returned ids are stored, never scores, so every metric is computed afterwards from the ids, the exact answers and the labels. Metrics can be added or corrected without rebuilding anything. The exact nearest neighbours of every query are computed once per dataset with exact search.

---

## 7. Metrics

### 7.1 Upper layers

- **Promotion rate** of a class: the share of its vectors that reached layer 1 or above. A class of 16 vectors with 3 promoted has a rate of 19%.
- **Slope against class size (M1).** The slope of the log of the promotion rate against the log of the class size, fitted on classes of at least 32 vectors. Classes are pooled into narrow size bins first, because at high `α` many large classes have no promoted vector at all and the log of zero is undefined.
- **Agreement with the simulation (M1).** The share of classes whose promotions in a built index equal those of the policy simulated alone with the same random choices. It must be 100%.
- **Coverage.** The share of classes with at least one node in a layer, shown with its ceiling (the layer size divided by the number of classes, at most 100%).
- **Share of the tail.** The share of a layer's nodes that belong to tail classes, against their share of the whole base.
- **Layer size** relative to HNSW, and the number of layers.

### 7.2 Entry node

- **Entry rank.** The position of the layer 0 entry node in the list of all base vectors sorted by distance to the query: 1 means the search started at the nearest neighbour. Inside the 100 nearest neighbours the position is exact. Beyond that it is estimated from a fixed random sample of 1,000 base vectors: if 3 of them are closer than the entry node and the base has 437,513 vectors, the rank is about 437,513 × 3.5 / 1,000 ≈ 1,531. Ranks are compared on a log scale, through the median over queries.
- **Same-class entry.** Whether the entry node belongs to the query's class.

### 7.3 Search results

- **Recall@k**, counting ties: a returned vector exactly as far as the `k`-th true neighbour counts as correct, so duplicates and rounding never penalise the index.
- **Same-class recall** and **other-class recall**: recall restricted to the true neighbours that do or do not share the query's class. They tell whether a gain on one side was paid on the other.
- **Embedding purity**: the share of the true 10 nearest neighbours that share the query's class. It depends only on the data, not on the index, and tells how much class and position agree in that dataset.

### 7.4 Cost and equal cost

**Cost** is the number of distance computations per query, descent included, averaged over the same queries as the recall it accompanies.

**Recall at equal cost.** Two indexes compared at the same `ef` may not do the same amount of work, so they are compared at the same cost instead. For a group of queries, take the cost of HNSW at a reference `ef`. Then read the recall of the other index at exactly that cost, interpolating between its two nearest measured `ef` values on a log scale of cost. Example: HNSW costs 280 distances at `ef = 10`; the other index reaches 0.850 at a cost of 260 and 0.880 at 300; 280 lies 52% of the way between 260 and 300 on a log scale, so its recall at equal cost is 0.8655. We never extrapolate: if the reference cost lies outside the other index's measured range, the value is missing and reported as such. The reference `ef` values are 1, 2 and 4 for `k = 1`, and 10, 16 and 32 for `k = 10`.

**Other costs.** The work to build the index, the memory of the upper layers and the cost to reach a recall of 0.90, 0.95 and 0.99, each relative to HNSW.

### 7.5 Averaging over queries

A metric is first computed for each query, then averaged. Each query of class `c` gets a weight; with `m_c` queries in the class:

| Query mix | Weight per query | Meaning |
|---|---|---|
| **Per class** (macro) | `1 / m_c` | Every class counts equally |
| **Per vector** (micro) | `n_c / m_c` | Each class counts in proportion to its size |
| **General** | `n_c^β / m_c` | `β = 0` is per class, `β = 1` per vector, `β < 0` favours rare classes |

Example: two classes of 1,000 and 10 vectors, 3 queries each, with mean recall 0.90 and 0.60. Per class: (0.90 + 0.60) / 2 = 0.75. Per vector: (1,000 × 0.90 + 10 × 0.60) / 1,010 = 0.897.

In iNaturalist (3 queries per species) and Places-LT (100 per class) every class has the same number of queries, so the per-class average is also the plain average over all queries of the dataset.

Size ranges and the tail are always computed on the base actually inserted. At 10% of the base, some classes are not present yet; their queries are left out.

---

## 8. How results are judged

### 8.1 The unit is the build

Queries searched in the same index share one graph, so they are not independent evidence. For each build, every metric is first reduced to one number with the weights above. All statistics are computed over builds.

Conclusions hold **for the dataset studied**: they are about the variation that comes from building the index (insertion order and promotion draws, plus data sampling where there is any). Whether the result generalises to other data is answered by repeating it on other datasets, which is why round 2 adds Places-LT.

### 8.2 Paired differences and intervals

For replicate `s`, the paired difference is `D_s` = value with `α` − value with `α = 0`. With `B` replicates, mean `D̄` and standard deviation `s_D`, the 95% interval is

```
D̄ ± t(0.975, B − 1) × s_D / √B
```

Example: 10 replicates, mean 0.6 points, standard deviation 0.4: the interval is 0.6 ± 2.262 × 0.4 / 3.16 = [0.31, 0.89].

Costs are compared as ratios, through their logarithm.

### 8.3 Tests

- **Superiority**: is the mean difference above zero (or, for C5 to C8, above a minimum relevant gain)? One-sided paired t-test.
- **Non-inferiority**: is the loss smaller than a tolerated margin? The lower end of the one-sided interval must be above the margin.
- **Equivalence**: are the two the same within a margin on both sides? Two one-sided tests.

### 8.4 Several tests at once

Running several tests raises the chance that one passes by luck. Each family of confirmatory tests is corrected with **Holm's procedure** at a 5% family level: sort the p-values; the smallest must be below 0.05 / 4, the next below 0.05 / 3, and so on; stop at the first that fails. Example: p-values 0.004, 0.011, 0.030 and 0.20 give two passes, because 0.030 is above 0.05 / 2. C1 to C4 form one family and C5 to C8 another.

### 8.5 Size of an effect

Effects are reported in natural units: points of recall (one point is 0.01) and percent of cost. Two margins of practical relevance were fixed before any data: **0.5 points** of recall at equal cost, and **3%** of cost. An effect is

- **relevant** when its whole interval lies beyond the margin,
- **negligible** when its whole interval lies within ± the margin,
- **inconclusive** otherwise.

A statistically significant effect is not automatically relevant: a gain of 0.1 points can be real and still not matter.

### 8.6 Power

With 10 replicates and the strictest Holm step (0.05 / 4 = 0.0125), a true difference is detected 80% of the time when it exceeds `3.57 × s_D / √10`, that is, `1.13 × s_D`. Measured in round 1 at the point of C5 and C6, `s_D` was about 1.0 to 1.2 points, so a true gain of about 1.8 points or more over the 0.5-point margin is detected with at least 80% probability. Round 1 estimates were 3.3 and 5.6 points. For Places-LT there is no prior estimate; CIFAR-100-LT at ratio 100 had `s_D` of about 1.9 points at the same point, which would still detect a gain of about 2.7 points.

### 8.7 Per-class results

No test is run class by class: with thousands of classes, many would pass by luck. How the effect depends on class size is summarised by the slope of the per-class change against the log of the class size, computed in each build and then averaged over builds with an interval. A bootstrap over classes describes how much an average depends on which classes happen to be in the dataset; it is shown as a secondary interval and never used to decide anything.

---

## 9. Confirmatory tests

### 9.1 Round 1: C1 to C4

Main experiment X1 (iNaturalist, random order, `M = 16`), `α = 1` against `α = 0`, 10 replicates. Holm correction over the four.

| Test | What it measures | Expectation | Test and margin |
|---|---|---|---|
| **C1** | Median entry rank of tail queries (log scale), per-class mix | The descent ends closer to rare-class queries (M5) | Superiority: the rank decreases |
| **C2** | Recall@10 of tail queries, per-class mix, at the cost of HNSW with `ef = 16` | Rare classes gain at equal cost (E1) | Superiority |
| **C3** | Recall@10 of all queries, per-vector mix, at the same cost | Common classes do not lose much (E2) | Non-inferiority: the loss is smaller than 0.5 points |
| **C4** | Distance computations to build the index | No extra build cost (E5) | Equivalence within ± 3% |

### 9.2 Round 2: C5 to C8

Round 1 showed (as an exploratory result) that the clearest effect appears with `k = 1` and a small `ef`. Round 2 tests it on data that played no part in finding it. All four tests compare `α = 1` against `α = 0`, use **recall@1 at equal cost, with the cost of HNSW at `ef = 2`**, and the **per-class query mix**. `ef = 2` is the smallest budget at which every group of queries has a defined value in round 1; at `ef = 1` the index with `α = 1` cannot be made as cheap as HNSW.

| Test | Data | Queries | Test and margin |
|---|---|---|---|
| **C5** | X8: iNaturalist, replicates 10 to 19 | All | Superiority over a gain of **0.5 points** |
| **C6** | X8: iNaturalist, replicates 10 to 19 | Tail | Superiority over a gain of **0.5 points** |
| **C7** | X7: Places-LT, replicates 0 to 9 | All | Superiority over a gain of **0.5 points** |
| **C8** | X7: Places-LT, replicates 0 to 9 | Tail | Superiority over a gain of **0.5 points** |

"Superiority over a gain of 0.5 points" means the null hypothesis is that the true gain is 0.5 points or less; passing the test means the gain is larger than the relevance margin, not merely larger than zero. Holm correction over the four tests at a 5% family level.

**Estimated alongside, not tested.** The same quantity for the per-vector mix and for the 256+ size range, which show what the common classes pay, with 95% intervals; C1 to C4 repeated on Places-LT; and all quantities for `α = 0.5` in X8.

---

## 10. Rules fixed in advance

1. **The tests do not change.** No quantity, margin, reference point or replicate set of C1 to C8 is changed after its data exist. If a test turns out to be badly chosen, that is reported as a finding, and a new test needs a new round.
2. **Missing values.** If, for a replicate, the reference cost lies outside the measured range of `α = 1`, that replicate has no value for the test. The test runs on the replicates that have one. With fewer than 8 of 10, the test is declared *not evaluable*, which counts as not passed.
3. **No replicate is dropped for its result.** A build that fails is run again until it completes.
4. **Places-LT is used as published.** If some photos cannot be downloaded or decoded, they are left out and listed. If more than 0.1% of either split is missing, the round stops until this document is amended and committed again.
5. **Round 1 results stand.** Round 2 does not re-analyse round 1 for confirmatory purposes. The new replicates of X4a, X5b and X6 are added to the existing ones and reported as exploratory.
6. **Fixed settings.** Cosine distance; `M = 16` unless stated; 32 bottom-layer links; 200 candidates while inserting in the upper layers and 400 in the bottom layer; the `ef` grid of Section 6; `k` = 1 and 10.

---

## 11. Deviations from the registered plan

| Date | What changed | Why |
|---|---|---|
| Round 1, before the full run | The confirmatory reference point of C2 and C3 moved from `ef = 10` to `ef = 16`. | In the pilot pair, the index with `α = 1` costs about 2% more than HNSW at every `ef`, so at `ef = 10` the HNSW cost lay below the cheapest measured point of `α = 1`, and C3 had no value. The choice used the cost structure only. With `ef = 10`, C2 would have been estimated at +0.72 points instead of +0.27. |
| Round 1, before the full run | The figure on entry ranks shows the best-entry reference only, not the no-hierarchy one. | Without the hierarchy every query starts from the same fixed node, whose rank is about half the base for any `α`; it tests nothing and would squeeze the differences of interest out of view. The no-hierarchy search is still measured and compared in quality and cost. |
| Round 1, analysis | The slope of M1 is fitted on classes pooled into narrow size bins. | At high `α` many large classes have no promoted vector, and the log of zero is undefined. |
| Round 1, pilot | The pilot ran one synthetic build fewer than planned and did not compare two runs of the same seed across processes. | Determinism is covered by the tests and by the 100% agreement between built indexes and their simulations (M1). |
| Round 2 | X4a adds 30 and 300 classes and goes from 5 to 10 replicates; X5b and X6 go from 3 to 10 replicates. | Round 1 left the class-count curve with few points and the X6 interval at `M = 8` too wide to conclude anything (from −6 to +4 points). |
| Round 2 | New dataset Places-LT (X7) and new replicates of iNaturalist (X8), with tests C5 to C8. | To confirm the low-budget effect found in round 1 on data that played no part in finding it. |

---

## 12. Limitations

1. **One embedding model and one distance.** All real photos use DINOv2-small and cosine distance. Another model could place classes differently.
2. **Conclusions are about the datasets studied.** Generality is argued from agreement across datasets, not from a statistical test.
3. **Few queries per species in iNaturalist.** With 3 queries per species, the per-vector average rests on few queries for the largest classes.
4. **Static indexes.** Random order describes an index built from shuffled data. Data that arrive in a structured order are covered only by X5.
5. **`M` does two things.** It sets both the number of links and how fast layers shrink; X6 cannot separate them.
6. **Number of classes and separation go together** on natural data (X4a).
7. **Synthetic data are simple**: round clusters in 32 dimensions. They isolate separation but do not reproduce real embeddings.
8. **Fixed construction quality.** A cheaper construction could make the entry node matter more.
9. **Times are not a cost measure.** All builds ran on one laptop under shared load; cost is counted in distance computations.
10. **Entry ranks beyond the 100 nearest neighbours are estimated**, with a resolution of about `N / 1,000`.

---

## 13. Future work

These questions came up during the study and are outside its scope:

1. **`α` above 1**, and choosing `α` from the expected query mix (the guess "best `α ≈ 1 − β`" of E2).
2. **Variants robust to insertion order**, such as smoothed class counts or counts fixed in advance when the whole base is known before building.
3. **Separating the sources of variation** between replicates (data, order and promotion draws) with a crossed design.
4. **Other embedding models and distances**, to test whether the effect depends on how a model places classes in space.
