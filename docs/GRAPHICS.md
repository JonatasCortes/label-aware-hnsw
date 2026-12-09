# Reading the figures

`python plot.py` draws twelve figures into `results/figures/`. This document says, for each one, what question it answers, what every mark means and how to read it. Terms such as *tail*, *per class*, *per vector* and *equal cost* are defined in PROTOCOL.md §2; the conclusions the figures support are in RESULTS.md.

## Contents

- [Conventions shared by every figure](#conventions-shared-by-every-figure)
- [F1 — Promotion against class size](#f1--promotion-against-class-size)
- [F2 — Who is in the upper layers](#f2--who-is-in-the-upper-layers)
- [F3 — Insertion order and layer size](#f3--insertion-order-and-layer-size)
- [F4 — Where the descent enters the bottom layer](#f4--where-the-descent-enters-the-bottom-layer)
- [F5 — The bottom layer](#f5--the-bottom-layer)
- [F6 — Quality against cost](#f6--quality-against-cost)
- [F7 — Where the change happens: budget × class size](#f7--where-the-change-happens-budget--class-size)
- [F8 — Who pays: the query mix](#f8--who-pays-the-query-mix)
- [F9 — Same-class and other-class neighbours](#f9--same-class-and-other-class-neighbours)
- [F10 — The effect across conditions](#f10--the-effect-across-conditions)
- [F11 — Costs](#f11--costs)
- [F12 — The confirmatory tests](#f12--the-confirmatory-tests)
- [Which figure answers which expectation](#which-figure-answers-which-expectation)

---

## Conventions shared by every figure

**Title and caption.** Each figure starts with its number and a one-line finding, followed by a caption that says what is drawn. The finding is the expected reading; the marks are what decides whether it holds.

**Colours of `α`.** One sequential blue ramp: grey is `α = 0` (the standard HNSW), and the blues darken from `α = 0.25` to `α = 1`. A darker line is always a stronger policy.

**Colours of groups of queries.** In F9 and F10, blue is the rare classes (or the query's own class) and orange is everyone else (all queries, or other classes).

**Intervals.** A vertical or horizontal bar through a point is the **95% interval of the mean over replicates** (Student's t). Replicates are paired: the effect of a replicate is its value with `α > 0` minus its value with `α = 0`, both built from the same shuffled base and the same random draws. An interval that does not cross zero means the effect is distinguishable from no effect *at that point*; most figures are exploratory, so that is evidence, not a test.

**Grey bands.** Wherever a band is drawn around zero it is the **margin of practical relevance** fixed before the data: ±0.5 points of recall, or ±3% of cost. A whole interval inside the band is a negligible effect; a whole interval outside it is a relevant one.

**Faded points.** A point computed from fewer than 30 queries is drawn faded. With iNaturalist's 3 queries per species, the 2–3 size range is often faded.

**Size ranges.** Classes are grouped by base size into 2–3, 4–7, 8–15, 16–31, 32–63, 64–127, 128–255 and 256+ vectors. A range with no class in a dataset is simply absent (Places-LT has no class under 5 vectors; balanced CIFAR-100 has only 64–127).

**"Equal cost".** An effect read at the cost of HNSW with a given `ef`: the other index's recall is interpolated at exactly that number of distance computations. A cell or point with no value means that cost lies outside the range the other index measured; it is never extrapolated.

---

## F1 — Promotion against class size

`F1_promotion.png` · expectation M1 · iNaturalist and Places-LT

**Question.** Does the policy promote each class at the rate the formula prescribes?

**What is drawn.** One panel per dataset. The x axis is the class size (vectors, log scale); classes are pooled into narrow size bins, and each point sits at the bin's geometric mean size. The y axis is the share of the class's vectors that reached layer 1 or above (log scale). One line per `α`, mean over builds. The legend gives the measured slope of each line, fitted on classes of at least 32 vectors.

**How to read it.** On log-log axes the formula's promise is a straight line of slope `−α`. HNSW (grey) is flat at about 1/M ≈ 6%: every class is promoted at the same rate. As `α` grows the lines rotate clockwise around a pivot near the size of a typical class: small classes go up, large ones go down. At the far left the lines bend: a class of 2 vectors cannot have more than 100% of itself promoted, so the policy saturates there (in LAHNSW.md this is the *capping* property).

**What to look for.** The slopes in the legend against `−α` (the protocol accepts ±0.05). The confirmatory report adds the check that every built index reproduces, class by class, the promotions of the policy simulated alone with the same random draws.

---

## F2 — Who is in the upper layers

`F2_layers.png` · expectations M2, M3 · iNaturalist

**Question.** What does the policy change in the composition of the upper layers, and does it change their size?

**Left panel: make-up.** Two groups of stacked bars, layer 1 and layer 2. In each group, the first bar (*base*) is the whole base split by class size; then one bar per `α`. Each bar is split into four size groups (lightest: classes of up to 15 vectors; darkest: 256 or more) and the segments add to 100% of the layer's nodes. The number printed in the lightest segment is the percentage of the layer that comes from classes of up to 15 vectors.

**How to read it.** With `α = 0` the layer looks exactly like the base: promotion ignores classes, so the layer is a random sample. As `α` grows, the light segments grow and the dark ones shrink. This is the policy working.

**Right panel: coverage.** For layers 1 to 3, one bar per `α`: the share of all classes that have at least one node in the layer. The black line over each group is the **ceiling**: a layer of `L` nodes cannot contain more than `L` classes, so coverage cannot exceed `L / C`. Layer 1 of iNaturalist (~27,000 nodes, 8,142 classes) could hold every class; layer 2 (~1,700 nodes) at most 21%; layer 3 (~105) about 1.3%.

**How to read it.** The bars rise with `α` toward the ceiling. Once a layer's ceiling is far below 100%, the policy can at most fill the layer with distinct classes; it cannot make every class present.

**Caption.** Gives the layer sizes and the largest change in size across `α`. The size should not change: the policy redistributes positions, it does not add them.

---

## F3 — Insertion order and layer size

`F3_order.png` · expectation M4 · policy simulated alone on iNaturalist labels, M = 16

**Question.** The policy counts classes as their vectors arrive. How wrong do the upper layers get when the arrival order misleads it?

**What is drawn.** Two panels, layer 1 and layer 2. The x axis is `α`; the y axis is the layer's size relative to `α = 0` with the same order and draws. One line per insertion order (blue: random; orange: rare classes last; green: one class at a time), with a shaded 95% band over replicates.

**How to read it.** All lines start at 0% because `α = 0` ignores classes. Random order stays at 0%: the running counts are proportional to the final ones, so the policy keeps layer sizes. When rare classes arrive last, the common classes have already filled the counters, so every rare vector looks very rare and is promoted too much. When classes arrive one at a time, every class starts as "one vector, therefore rare", and the first vectors of every class are over-promoted. The growth is larger in layer 2 than in layer 1, because the over-promotion multiplies at each level.

**What it does not show.** Whether the larger layers hurt search; that is F11 (build cost, memory) and the order rows of F10's companion report.

---

## F4 — Where the descent enters the bottom layer

`F4_entry.png` · expectation M5, test C1 · iNaturalist (top row) and Places-LT (bottom row)

**Question.** Does the descent through the upper layers end closer to queries of rare classes?

**Left panels: rank of the entry node.** For each query, the *entry rank* is the position of the node where the descent ends among all base vectors sorted by distance to the query: 1 means the search starts at the nearest neighbour. The y axis (log) is the median rank over the queries of each size range, then averaged over builds; x is the size range of the query's class. One line per `α`.

**How to read it.** Lower is better. For rare classes the lines go down as `α` grows; for the largest classes they go up, because those classes lost nodes in the upper layers. The crossing point is where the policy stops helping.

**Right panels: entry in the query's class.** The share of queries whose entry node belongs to the query's own class. The dashed black line is how often the query's true nearest neighbour is of its class. It is a reference, not a ceiling: the entry node is usually not the nearest neighbour, so it can belong to the query's class more often than the nearest neighbour does.

**How to read it.** Rising lines on the left, falling on the right, mirror the left panel. On iNaturalist the dashed line sits well above every curve: the embedding often puts a query near its own class, and the upper layers still miss it. On Places-LT the curves of rare classes reach and pass the dashed line: at `α = 1` the descent ends in the query's class more often than the nearest neighbour itself is of that class.

---

## F5 — The bottom layer

`F5_graph.png` · expectation M6 · iNaturalist, replicates built with every `α`

**Question.** Does the policy leave the bottom layer (the full graph where the real search happens) intact?

**What is drawn.** Mean number of incoming links per bottom-layer node, by the size range of the node's class, one dot per `α`. The caption gives the largest number of nodes that no search can reach in any build.

**How to read it.** The dots of one range should coincide. They do: per replicate, the in-degree is the same for every `α` to the third decimal. The 2–3 range is higher because it contains only a couple of nodes; it is not an effect. Only replicates that exist for every `α` are drawn; averaging each `α` over its own replicates would show replicate noise as an effect.

---

## F6 — Quality against cost

`F6_quality_cost.png` · expectations E0, E1, E2 · iNaturalist (top) and Places-LT (bottom)

**Question.** Is there room for a better upper layer to help, and does the policy use it at equal search cost?

**Left panel: the room.** Recall@1 of all queries against cost (distance computations per query, log scale). The solid grey line is HNSW, one point per `ef` from 1 to 256. Two controls bound what any choice of upper layers could achieve:

- *No hierarchy* (dotted): skip the upper layers and start the bottom search from one fixed node. This is the floor.
- *Best entry* (dashed): start the bottom search at the query's true nearest neighbour. This is the ceiling. With `k = 1` its recall is 100% by construction, since it starts at the answer.

The vertical distance between HNSW and best entry is all a better upper layer could gain. It is large at small `ef` (about 50 points of recall@1 at `ef = 1`), about one point at `ef = 32` and under half a point from `ef = 64` on. With `k = 10` the same gap is already under 0.3 points from `ef = 10`.

**Middle panel: rare classes, per class.** The change in recall@1 of tail queries, `α = 0.5` and `α = 1` minus HNSW, at equal cost. The x axis is the cost of HNSW at each `ef` (so x = 200 means "at the budget HNSW spends with the `ef` that costs 200"). Points and bars: mean and 95% interval over builds.

**Right panel: all queries, per vector.** The same change for all queries weighted by class size, that is, as if searches followed the data.

**How to read it.** In the middle panel the gain is largest at the smallest budget and decays to zero as the budget grows, matching the room in the left panel. In the right panel the change is negative at small budgets: when queries follow the data, the common classes (which lost upper-layer nodes) dominate the average. Both curves converge to zero at large budgets: with enough `ef` the bottom search finds the answer from any entry point.

---

## F7 — Where the change happens: budget × class size

`F7_regimes.png` · expectations E1, E2 · every realistic and controlled dataset

**Question.** For each class size and each search budget, does `α = 1` gain or lose at equal cost?

**What is drawn.** One heat map per dataset or condition. Rows: size ranges (smallest at the bottom). Columns: the reference budget, the cost of HNSW at that `ef`; left of the black line recall@1 at `ef` = 1, 2, 4; right of it recall@10 at `ef` = 10, 16, 32. Colour: change in recall, `α = 1` minus HNSW, per class, mean over builds; blue is a gain, red a loss, and the colour scale stops at ±15 points. A dot (•) marks a cell whose 95% interval excludes zero; a diamond (◆) one whose interval lies entirely beyond ±0.5 points. A white cell has no value: at that budget `α = 1` could not be made as cheap as HNSW (most often the largest classes at the smallest `ef` of each `k`).

**How to read it.** Look for the blue corner: small classes, small budgets. Its size and darkness say how strong the effect is; the red band at the top of the left half says what the largest classes pay; the near-white right half says the effect almost disappears with `k = 10` and larger `ef`. Compare panels: balanced CIFAR-100 (ratio 1) should be white (placebo); ratio 10 and 100 should be progressively bluer; the separated synthetic set should be bluer than the mixed one.

---

## F8 — Who pays: the query mix

`F8_query_distribution.png` · expectation E2 · iNaturalist (top) and Places-LT (bottom)

**Question.** The policy moves recall from common to rare classes. Whether that is a net gain depends on how often each class is searched for. For which query mixes is it worth it?

**What is drawn.** The x axis is `β`: a class of size `n` is weighted proportionally to `n^β` when averaging over queries. `β = −1` favours rare classes, `β = 0` counts every class once (per class), `β = 1` counts every vector once (per vector, queries follow the data). The y axis is the change in recall of all queries at equal cost against HNSW, one line per `α`. Left: recall@1 at the budget of HNSW with `ef = 2`; right: recall@10 at `ef = 16`.

**How to read it.** Every line falls from left to right: the more queries come from common classes, the less the policy is worth. The `β` where a line crosses zero is the break-even mix. Stronger `α` gains more on the left and loses more on the right, so the lines fan out and cross each other: the best `α` depends on `β`. In these results `α = 1` gains most for `β ≤ 0`, and near `β = 1` every `α` loses except `α = 0.25` on iNaturalist.

---

## F9 — Same-class and other-class neighbours

`F9_embedding.png` · expectations E1, E3 · iNaturalist (top) and Places-LT (bottom)

**Question.** The policy uses labels, but recall counts every true neighbour, whatever its class. Where does the gain come from?

**Left panel: embedding purity.** For each size range, the share of a query's 10 true nearest neighbours that belong to its class. It needs no index: it says how much the embedding groups a class together. Rare classes have low purity because they have few vectors to be neighbours with.

**Right panel: the change, split.** At the cost of HNSW with `ef = 16`, the change in recall@10 with `α = 1` counted separately over the true neighbours of the query's class (blue) and over those of other classes (orange). Size ranges with fewer than 30 queries are left out.

**How to read it.** If the policy only helped find the query's own class at the expense of the rest, blue would be positive and orange negative. Instead both move together in rare classes, with blue larger: entering the right region of the graph helps find every nearby neighbour, and the query's class most. In the largest classes both fall together.

---

## F10 — The effect across conditions

`F10_conditions.png` · expectations E3, E4 · every experiment

**Question.** Does the low-budget gain of rare classes hold beyond iNaturalist, and how does it depend on imbalance, separation, number of classes, base size and `M`?

**What is drawn.** A grid of panels. Columns are factors: dataset; imbalance ratio (CIFAR-100-LT); class separation (synthetic); number of classes (iNaturalist subsets); share of the base inserted; links per node `M`. Rows are two quantities: top, recall@1 at the budget of HNSW with `ef = 2` (the quantity of the round-2 tests); bottom, recall@10 at `ef = 16` (that of round 1). In every panel, blue is the rare classes per class and orange all queries per vector, `α = 1` against HNSW at equal cost. The grey band is ±0.5 points.

**How to read it.** Read each column as a small experiment with one factor. The y scales differ between panels; compare positions within a panel, not across. The top row shows large effects (several points); the bottom row shows effects that mostly stay inside the grey band.

---

## F11 — Costs

`F11_costs.png` · expectations E5, M4 · every experiment with `α = 1`

**Question.** What does the policy cost, beyond what it does to recall?

**What is drawn.** One row per experiment, condition, insertion order and `M`; four panels, each the change of `α = 1` against HNSW on the same replicate, in percent, mean and 95% interval:

1. **Distance computations to build** the index.
2. **Memory of the upper layers**: links stored above layer 0, which grows with the size of the upper layers.
3. **Number of layers**. It is an integer of about 5 or 6, so one layer more or less is a ±17–20% change; the wide intervals are that granularity, not instability.
4. **Search cost to reach recall@10 = 0.95**, all queries per vector: how many more distance computations a query needs, on average, to reach the same quality.

The grey band is ±3%.

**How to read it.** In random order every row of the first two panels sits at zero. The two skewed orders stand out: the inflated upper layers (F3) cost memory and build work. The fourth panel is where the per-vector loss of F6 shows up as cost.

---

## F12 — The confirmatory tests

`F12_confirmatory.png` · tests C1 to C8

**Question.** What did each pre-registered test measure, and what do the replicates say?

**What is drawn.** One row per test. Light dots: the paired difference of each replicate. Black diamond and bar: mean and 95% interval. Solid vertical line: no change. Dashed line: the margin the test uses, if any (C3: −0.5 points; C4: ±3%; C5–C8: +0.5 points). The decision, after Holm's correction within each round, is written at the right.

**How to read it.** For a superiority test the interval must clear zero in the expected direction (C1, C2); for a non-inferiority test it must lie entirely above the lower margin (C3); for equivalence entirely inside both margins (C4); for "superiority over a gain of 0.5" entirely beyond +0.5 (C5–C8). Exact estimates, p-values and power are in `results/reports/confirmatory.md` and `confirmatory_round_2.md`.

---

## Which figure answers which expectation

| Expectation (PROTOCOL.md §3) | Figures |
|---|---|
| M1 Promotion follows the formula | F1 |
| M2 Layers keep their size | F2 (caption), F3 (random order), F11 |
| M3 Rare classes appear in the upper layers | F2 |
| M4 Insertion order matters | F3, F11 |
| M5 Rare-class queries start closer | F4, F12 (C1) |
| M6 The bottom layer is unchanged | F5 |
| E0 There is room to improve | F6 (left) |
| E1 Rare classes gain at equal cost | F6, F7, F9, F12 (C2, C6, C8) |
| E2 Common classes pay; the net depends on the mix | F6, F7, F8, F12 (C3, C5, C7) |
| E3 Imbalance and separation drive the effect | F7, F10 |
| E4 Scale and `M` | F10 |
| E5 No hidden costs | F11, F12 (C4) |
