# Results

What the study found, expectation by expectation. The expectations, tests and margins are those of PROTOCOL.md; how to read each figure is in GRAPHICS.md; the full tables are in `results/reports/`.

**Provenance.** 1,105 jobs, every experiment complete. Each job records the commit it ran from. Round 1 ran from `d17825a`; round 2 from later commits that added Places-LT, the round-2 declarations and safeguards in the execution, without changing the index or any stored output (the identities of round-1 jobs did not change). Three pilot builds (balanced CIFAR-100, and the `α = 0` / `α = 1` pair of iNaturalist replicate 0) ran from uncommitted code the night before `d17825a` and were kept. Rebuilt with the current code, all three reproduce every stored array exactly (29 for CIFAR, 67 for each iNaturalist build; timings excluded), so every result traces to a commit.

Every effect is a **paired difference**: the index with `α > 0` minus HNSW (`α = 0`) built from the same shuffled base with the same random draws, then averaged over replicates. Brackets are 95% intervals over replicates. "Points" are points of recall (0.01). Unless stated otherwise, effects are read **at equal cost**: at the number of distance computations HNSW spends with the stated `ef`.

## Contents

1. [Summary](#1-summary)
2. [Confirmatory tests](#2-confirmatory-tests)
3. [Mechanism (M1–M6)](#3-mechanism-m1m6)
4. [Efficacy (E0–E5)](#4-efficacy-e0e5)
5. [Findings no expectation anticipated](#5-findings-no-expectation-anticipated)
6. [Conclusions](#6-conclusions)

---

## 1. Summary

- **The policy does exactly what it specifies.** The promotion rate falls with class size with the prescribed slope `−α` on both realistic datasets (within 0.03), and every built index reproduces its simulated promotions class by class. In random order, layer sizes are those of HNSW.
- **Rare classes gain clearly when the search budget is small.** With `α = 1`, recall@1 at the budget of HNSW with `ef = 2` rises by **+5.6 points** for tail queries on new iNaturalist builds and **+7.7 points** on Places-LT, a dataset never used before; every class counted once, all queries gain **+3.2** and **+2.8 points**. All four round-2 tests pass.
- **The gain fades as the budget grows.** At recall@10 with `ef = 16`, the gain of rare classes is +0.27 points: real (C2 passes) but below the 0.5-point margin of relevance.
- **Common classes pay.** When queries follow the data (every vector counts once), recall falls: −2.6 to −3.3 points of recall@1 at `ef = 2`, and −0.56 points of recall@10 at `ef = 16`, which fails the non-inferiority test C3.
- **No hidden cost in random order.** Build work changes by +0.08% (equivalent within ±3%, C4), memory and number of layers do not change. Search cost to reach recall@10 = 0.95, with queries following the data, rises by about 3%.
- **Order matters.** Online class counts are misled when rare classes arrive last or classes arrive in blocks: upper layers grow by up to +80% and +280%, build work by +2% and +7.6%.
- **Imbalance and separation drive the effect.** Balanced data shows nothing (placebo); the effect grows with imbalance and is four times larger with well-separated classes.

---

## 2. Confirmatory tests

### Round 1 — iNaturalist, replicates 0–9

`α = 1` against HNSW, random order, `M = 16`, 10 paired replicates, Holm's correction over the four tests at a 5% family level.

| Test | Quantity | Estimate [95% CI] | Holm p | Decision |
|---|---|---|---|---|
| C1 | Median entry rank of tail queries (log10), per class | −0.323 [−0.339, −0.307] | < 0.0001 | **Passed**: the rank decreases |
| C2 | Recall@10 of tail queries at the cost of HNSW with `ef = 16`, per class | +0.27 pt [+0.01, +0.53] | 0.043 | **Passed**: recall increases |
| C3 | Recall@10 of all queries at the same cost, per vector; loses less than 0.5? | −0.56 pt [−0.82, −0.30] | 0.69 | **Not passed**: non-inferiority not shown |
| C4 | Distance computations to build; within ±3%? | +0.08% [+0.04%, +0.11%] | < 0.0001 | **Passed**: equivalent |

- **C1.** A change of −0.323 in log10 rank means the median rank is multiplied by 0.48: for tail queries the descent ends, typically, at the 15th nearest vector instead of the 32nd.
- **C2** passes, but its interval reaches down to +0.01 points and its estimate is under the 0.5-point margin. The gain exists and is small at this budget; by the relevance rule of PROTOCOL.md §8.5 it is *inconclusive*, neither relevant nor negligible.
- **C3** fails because the loss is about the size of the margin: the estimate is −0.56 points and the interval spans −0.82 to −0.30. The data cannot exclude a loss larger than 0.5 points; they cannot exclude a smaller one either.
- **Power.** The spread of paired differences was 0.37 points for C2 and C3; with 10 replicates, a true effect of 0.41 points is detected 80% of the time.
- **Per class (descriptive).** The per-class change in recall@10 falls by 0.17 points per unit of `ln n_c` [0.07, 0.27]: the rarer the class, the larger its gain.

### Round 2 — new iNaturalist builds and Places-LT

Registered after round 1, on data that played no part in choosing the quantity: recall@1 at the cost of HNSW with `ef = 2`, per class, `α = 1` against HNSW. Each test asks whether the gain is **larger than 0.5 points**, not just larger than zero. Holm's correction over the four.

| Test | Data | Queries | Estimate [95% CI] | Holm p | Decision |
|---|---|---|---|---|---|
| C5 | iNaturalist, replicates 10–19 | All | +3.21 pt [+2.51, +3.91] | < 0.0001 | **Passed** |
| C6 | iNaturalist, replicates 10–19 | Tail | +5.58 pt [+4.92, +6.24] | < 0.0001 | **Passed** |
| C7 | Places-LT, replicates 0–9 | All | +2.84 pt [+1.76, +3.92] | 0.0004 | **Passed** |
| C8 | Places-LT, replicates 0–9 | Tail | +7.70 pt [+6.62, +8.79] | < 0.0001 | **Passed** |

Every replicate of every test gains. The smallest single gains are +1.9 points in C5, +4.1 in C6, +0.2 in C7 (one Places-LT replicate; the next smallest is +1.8) and +5.4 in C8.

**Estimated alongside (no tests).** Same quantity, what the common classes pay:

| Data | `α` | All queries, per vector | Classes of 256+ vectors | All, per class | Tail, per class |
|---|---|---|---|---|---|
| iNaturalist, new builds | 1 | −2.64 [−3.55, −1.73] | −7.47 [−8.53, −6.41] | +3.21 | +5.58 |
| iNaturalist, new builds | 0.5 | −1.53 [−2.52, −0.54] | −5.30 [−7.10, −3.51] | +2.25 | +3.39 |
| Places-LT | 1 | −3.27 [−4.92, −1.61] | −3.64 [−5.42, −1.87] | +2.84 | +7.70 |
| Places-LT | 0.5 | −1.04 [−2.30, +0.22] | −0.72 [−2.09, +0.65] | +2.28 | +4.59 |

`α = 0.5` keeps about 70–80% of the per-class gain of `α = 1` for roughly half the per-vector loss; on Places-LT its loss is not distinguishable from zero.

**Round 1 quantities on Places-LT** (estimates): C1 −0.557 [−0.594, −0.521], a stronger approach than on iNaturalist; C2 +0.57 points [+0.47, +0.67]; C3 −0.23 points [−0.39, −0.08], negligible; C4 −0.03% [−0.09%, +0.02%], negligible. On Places-LT the round-1 picture is more favourable on every count.

---

## 3. Mechanism (M1–M6)

### M1 — Promotion follows the formula: **holds**

Slope of the promotion rate against class size, classes of at least 32 vectors (`promotion`):

| `α` | Target | iNaturalist | Places-LT |
|---|---|---|---|
| 0 | 0 | +0.004 [−0.002, +0.009] | +0.005 [−0.009, +0.018] |
| 0.25 | −0.25 | −0.243 [−0.255, −0.232] | −0.245 [−0.253, −0.237] |
| 0.5 | −0.5 | −0.491 [−0.501, −0.481] | −0.489 [−0.499, −0.480] |
| 0.75 | −0.75 | −0.734 [−0.741, −0.728] | −0.741 [−0.758, −0.724] |
| 1 | −1 | −0.972 [−0.983, −0.960] | −0.996 [−1.026, −0.966] |

Every slope is within 0.03 of its target (the protocol allows 0.05). In every build of both datasets, 100% of classes have exactly the promotions of the policy simulated alone with the same draws. Below 32 vectors the lines bend as expected: classes of 2–15 vectors at `α = 1` are promoted at 25–80%, near the cap.

### M2 — Layers keep their size: **holds on iNaturalist; Places-LT layer 1 shrinks 3.3% at `α = 1`**

On iNaturalist, layer 1 has 27,291 nodes with HNSW and 27,260 to 27,319 for every `α`; layer 2 has 1,695 to 1,728. In the policy simulations in random order (10 replicates, `M` = 8, 16 and 32), the mean size of every layer stays within 1.6% of HNSW.

On Places-LT, layer 1 shrinks by 3.30% [2.31%, 4.27%] at `α = 1`, just beyond the 3% margin; at lower `α` it stays within 0.6%. The cause is the cap (section 5).

### M3 — Rare classes appear in the upper layers: **holds, up to the ceiling**

Share of classes with at least one node in the layer (`layers`):

| | `α = 0` | 0.25 | 0.5 | 0.75 | 1 | Ceiling |
|---|---|---|---|---|---|---|
| iNaturalist, layer 1 | 75.7% | 86.6% | 93.1% | 96.1% | 96.9% | 100% |
| iNaturalist, layer 2 | 14.4% | 16.6% | 17.9% | 18.7% | 19.1% | 21% |
| Places-LT, layer 1 | 87.5% | 95.9% | 99.3% | 100% | 100% | 100% |
| Places-LT, layer 2 | 32.5% | 38.4% | 44.2% | 47.3% | 48.8% | 68% |

On iNaturalist the share of layer 1 that comes from classes of up to 15 vectors grows from 5% (as in the base) to 23% at `α = 1`. Layer 3 is at its ceiling for every `α` (about 105 nodes for 8,142 classes): there the policy can only choose which classes, not add any.

### M4 — Insertion order matters: **holds, strongly**

Policy alone on iNaturalist labels, size of the upper layers against `α = 0` with the same order (`order`):

| Order | `α` | Layer 1, `M = 16` | Layer 2, `M = 16` | Layer 1, `M = 8` / `M = 32` |
|---|---|---|---|---|
| Random | 1 | +0.1% [−0.4, +0.6] | −0.9% [−2.2, +0.4] | −0.8% / +0.2% |
| Rare classes last | 0.5 | +21% | +20% | +20% / +21% |
| Rare classes last | 1 | +53% | +80% | +36% / +68% |
| One class at a time | 0.5 | +76% | +76% | +74% / +76% |
| One class at a time | 1 | +195% | +282% | +133% / +247% |

`α = 0` is unaffected by order, as it must be. The distortion grows with `α`, is larger in layer 2 than in layer 1, and grows with `M`. The promotion slope also flattens in block order (−0.80 instead of −1 at `α = 1`): the early, wrong counts are never corrected.

### M5 — Rare-class queries start closer: **holds**

Tail queries, per class (`entry`):

| | Median entry rank, `α = 0` → `α = 1` | Entry node in the query's class, `α = 0` → `α = 1` |
|---|---|---|
| iNaturalist | 32 → 15 | 9.5% → 25.9% |
| Places-LT | 37 → 10 | 5.3% → 23.4% |

Both change monotonically with `α`. For the largest classes the opposite happens, as expected: on iNaturalist the median rank of queries of 256+ classes rises from about 27 to about 90 at `α = 1`, and their same-class entries fall from 44% to 15%.

### M6 — The bottom layer is unchanged: **holds exactly**

Per replicate, the mean in-degree of bottom-layer nodes is the same for every `α` to the third decimal, in every size range (`graph`). At most 1 of 437,513 nodes is unreachable in any build, for every `α`.

---

## 4. Efficacy (E0–E5)

### E0 — There is room to improve: **holds**

The gap between HNSW and a search started at the query's true nearest neighbour (`quality_cost`, left), all queries:

| `ef` | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| iNaturalist, recall@1 of HNSW | 48.1% | 66.0% | 80.9% | 91.0% | 96.7% | 98.9% | 99.7% |
| Places-LT, recall@1 of HNSW | 50.7% | 68.4% | 82.8% | 92.1% | 97.1% | 99.2% | 99.8% |

Best entry reaches 100% recall@1 by construction, so the room is 52 points at `ef = 1`, about 1 point at `ef = 32` and under 0.5 from `ef = 64`. For recall@10 the room is already under 0.3 points from `ef = 10`. The no-hierarchy search is close to HNSW on Places-LT (about 3 points below at `ef = 4`) and farther on iNaturalist (11 points), so the upper layers matter more on the larger dataset.

### E1 — Rare classes gain at equal cost: **holds, at small budgets**

Tail queries, per class, `α = 1` (`quality_cost` middle, `regimes`):

| | Recall@1, budget `ef = 1` | Recall@1, budget `ef = 2` | Recall@10, budget `ef = 16` |
|---|---|---|---|
| iNaturalist | +7.7 [+6.7, +8.7] | +5.6 [+4.7, +6.4] | +0.27 [+0.01, +0.53] |
| iNaturalist, new builds | +7.8 [+7.0, +8.6] | +5.6 [+4.9, +6.2] | +0.24 [−0.03, +0.51] |
| Places-LT | +10.4 [+8.9, +12.0] | +7.7 [+6.6, +8.8] | +0.57 [+0.47, +0.67] |

The gain falls with the budget and is close to zero beyond a cost of about 500 distance computations (`ef` ≈ 24 for recall@1). It rises with `α`: on iNaturalist, recall@1 of the tail at budget `ef = 1` gains +2.4, +4.2, +6.0 and +7.7 points for `α` = 0.25 to 1.

`embedding` shows where it comes from: in rare classes, at `ef = 16`, the true neighbours of the query's class and those of other classes are both found more often, the former more. Entering the right region of the graph helps find every nearby neighbour.

### E2 — Common classes pay; the net depends on the query mix: **holds**

At `α = 1`, recall@1 at budget `ef = 2` (`query_mix`):

- Every class counted once (`β = 0`): +3.3 on iNaturalist, +2.8 on Places-LT.
- Queries following the data (`β = 1`): −2.4 on iNaturalist, −3.3 on Places-LT.
- Classes of 256+ vectors: −7.7 on iNaturalist, −3.6 on Places-LT.

The break-even mix lies between `β = 0.5` and `0.7` for recall@1 at `ef = 2`, and near `β = 0.5` for recall@10 at `ef = 16`. The best `α` falls as `β` grows, as expected: at `β ≤ 0`, `α = 1` gains most; at `β = 1` every `α` loses, and the loss grows with `α` (recall@1 at `ef = 2`: from −1.0 at `α = 0.25` to −3.3 at `α = 1` on Places-LT; on iNaturalist `α = 0.25` gives +0.1 [−1.1, +1.3], no measurable loss). The guess "best `α` ≈ 1 − `β`" fits qualitatively; with five values of `α` and five of `β` it cannot be checked more finely.

### E3 — Imbalance and separation drive the effect: **holds**

`α = 1`, recall@1 at budget `ef = 2`, all queries per class (`regimes`, `conditions`):

| Condition | Effect |
|---|---|
| CIFAR-100-LT, balanced (ratio 1) | +0.25 [−0.11, +0.61] |
| CIFAR-100-LT, ratio 10 | +1.09 [+0.39, +1.80] |
| CIFAR-100-LT, ratio 100 | +4.09 [+3.09, +5.10] |
| Synthetic, mixed classes | +1.56 [+0.97, +2.16] |
| Synthetic, separated classes | +6.31 [+5.42, +7.19] |

Balanced data, the placebo, shows no effect: recall@10 changes by +0.01 points and the entry rank does not move. The effect grows with imbalance and is four times larger when classes occupy separate regions. On separated data the tail gains +24.9 points of recall@1 at budget `ef = 1`, the largest effect of the study.

### E4 — Scale and `M`: described

`α = 1`, recall@1 at budget `ef = 2`, all queries per class (`conditions`):

- **Number of classes** (iNaturalist subsets, ~54 vectors per class): 30 classes +1.8 [−0.3, +3.9]; 100, +4.2; 300, +3.8; 1,000, +3.8; 3,000, +3.2; all 8,142, +3.3. The effect is present from 100 classes on and roughly constant; with 30 classes the base (~1,600 vectors) is too small for the upper layers to matter much.
- **Base size** (all classes, part of the base inserted): 10%, +1.7; 30%, +2.5; 100%, +3.3. It grows with the base.
- **`M`**: 8, +3.9; 16, +3.3; 32, +2.4. Fewer links, larger effect. With `M = 8` the tail also gains a *relevant* +1.6 points of recall@10 at `ef = 16` [+0.6, +2.6], the only relevant recall@10 gain of the study, while per-vector recall@10 loses −1.2 [−2.4, −0.1].

### E5 — No hidden costs: **holds in random order, except a small search-cost rise; fails in skewed orders**

`α = 1` against HNSW (`costs`):

| Condition | Build work | Upper-layer memory | Search cost to recall@10 = 0.95 |
|---|---|---|---|
| iNaturalist | +0.08% [+0.04, +0.11] | +0.04% [−0.40, +0.48] | +2.9% [+1.3, +4.4] |
| iNaturalist, new builds | +0.10% | +0.08% | +3.3% [+1.6, +5.1] |
| Places-LT | −0.03% | −3.1% [−4.1, −2.1] | +1.0% [+0.1, +2.0] |
| iNaturalist, `M = 8` | +0.43% | −0.7% | +3.8% [−3.2, +11.3] |
| iNaturalist, `M = 32` | +0.04% | +0.1% | +2.2% [+1.2, +3.3] |
| iNaturalist, rare classes last | +2.0% | +55% | +4.2% [+3.0, +5.4] |
| iNaturalist, one class at a time | +7.6% | +200% | +5.5% [+3.0, +8.0] |
| CIFAR-100-LT, ratio 1 / 10 / 100 | +0.01% / −0.01% / −0.01% | +0.1% / −1.4% / −2.5% | −0.2% / +0.5% / +1.3% |
| Synthetic, mixed / separated | +0.03% / +0.01% | −0.6% / −3.8% | +0.3% / +1.2% |
| iNaturalist subsets, 30 to 3,000 classes | +0.03% to +0.12% | −1.9% to +0.6% | +2.2% to +3.8% |

The number of layers does not change measurably in any condition: every interval contains zero. In random order build work is unchanged everywhere (within ±0.13%, ±0.43% for `M = 8`). The memory of the upper layers is unchanged on iNaturalist, and falls by up to 3.8% on the small datasets (section 5). In the two skewed orders, the inflated upper layers (M4) cost real memory and build work. The `costs` figure draws the first seven rows, with the two rounds of iNaturalist pooled (+0.09% build, +0.06% memory, +3.1% [+2.1, +4.2] search cost over 20 pairs).

---

## 5. Findings no expectation anticipated

**The cap shrinks layer 1 on Places-LT.** With `α = 1` the policy wants each class to have the same expected number of nodes in layer 1: about 10.7 on Places-LT (3,906 nodes for 365 classes). The 32 classes with fewer vectors than that cannot supply them; each is fully promoted and the rest of its share is lost. The expected loss is 2.7% of layer 1; the measured loss is 3.3%. On iNaturalist the same target is 3.4 nodes per class, and the classes below it are few and small, so the loss is negligible. This is the *capping* property of LAHNSW.md §4.4 showing up at the level of a whole layer: when classes are few and the smallest are small, `α = 1` cannot keep layer sizes exactly.

The small 100-class datasets show the same direction. At `α = 1`, the memory of the upper layers falls 2.5% on CIFAR-100-LT ratio 100 and 0.6% and 3.8% on the two synthetic sets, which share its class sizes; there, 6 classes are below the target of 6.8 nodes, which accounts for an expected 1.2%. CIFAR-100-LT ratio 10 falls 1.4% [0.2%, 2.6%] with no class below the target. Part of the shrinkage on small bases is therefore not explained by the cap; the online counts, which start from very few vectors, are the likely remainder, but it was not isolated.

**At equal recall, queries that follow the data cost about 3% more.** The per-vector loss at equal cost (E2) also appears as cost: reaching recall@10 = 0.95 takes 2.9% more distance computations on iNaturalist [1.3%, 4.4%] and 1.0% on Places-LT. The interval on iNaturalist crosses the 3% margin, so this cost is not shown to be negligible.

**Order distortion does not destroy the gain, but halves it with blocks.** With rare classes last the low-budget gain survives (+2.7 points, all queries per class), at +2% build work and +55% memory. With one class at a time it falls to +1.0 [−0.2, +2.1], and per-vector recall@10 loses −1.1 points.

**Rare classes of Places-LT reach their own class more often than their nearest neighbour does.** At `α = 1` the descent ends in the query's class for 21–25% of tail queries, while only 14–24% of their nearest neighbours are of their class (`entry`). The upper layers now hold a node of nearly every rare class, so the descent often ends on one.

---

## 6. Conclusions

1. **Changing who is in the upper layers, without changing their size, is enough to change where searches start.** The policy is a one-parameter generalisation of HNSW (`α = 0` is HNSW, node for node), it behaves exactly as specified, and it moves the entry point of rare-class queries about two to four times closer.
2. **That closer start is worth several points of recall when the search budget is small, and almost nothing when it is large.** The gain is confirmed on builds and a dataset that played no part in finding it (C5–C8). It is the regime of latency-bound search with small `ef`, or `k = 1`.
3. **It is a redistribution, not a free gain.** Common classes lose about as much as rare ones gain when queries follow the data. The policy is worth it when every class matters equally (a per-class quality objective, or queries skewed toward rare classes), and when queries follow the data a light `α` (0.25–0.5) loses least.
4. **It costs nothing to build in random order, but needs the class counts to be representative.** Online counts make the index sensitive to insertion order; in a stream where classes arrive in blocks, counts known in advance (or a warm-up) would be needed.
5. **It works where the data allow it:** imbalance is required, and well-separated classes amplify the effect.

Limitations and future work are in PROTOCOL.md §12 and §13.
