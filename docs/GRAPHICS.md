# Reading the figures

`python plot.py` draws eleven figures into `results/figures/`, each named after what it shows (`promotion.png`, `conditions.png`, ...). This document says, for each one, what question it answers, what every mark means and how to read it. Terms such as *tail*, *per class*, *per vector* and *equal cost* are defined in PROTOCOL.md §2; the conclusions the figures support are in RESULTS.md.

The figures carry no title, number or caption: whatever text cites them introduces them, so they can be placed in any order.

## Contents

- [Conventions shared by every figure](#conventions-shared-by-every-figure)
- [promotion — Promotion against class size](#promotion--promotion-against-class-size)
- [layers — Who is in the upper layers](#layers--who-is-in-the-upper-layers)
- [order — Insertion order and layer size](#order--insertion-order-and-layer-size)
- [entry — Where the descent enters the bottom layer](#entry--where-the-descent-enters-the-bottom-layer)
- [graph — The bottom layer](#graph--the-bottom-layer)
- [quality_cost — Quality against cost](#quality_cost--quality-against-cost)
- [regimes — Where the change happens: budget × class size](#regimes--where-the-change-happens-budget--class-size)
- [query_mix — Who pays: the query mix](#query_mix--who-pays-the-query-mix)
- [embedding — Same-class and other-class neighbours](#embedding--same-class-and-other-class-neighbours)
- [conditions — The effect across conditions](#conditions--the-effect-across-conditions)
- [costs — Costs](#costs--costs)
- [The confirmatory tests](#the-confirmatory-tests)
- [Which figure answers which expectation](#which-figure-answers-which-expectation)

---

## Conventions shared by every figure

**One meaning per colour.** A colour means the same thing in every figure:

| Colour | Meaning |
|---|---|
| Grey, then blues from light to dark | `α`: grey is `α = 0` (the standard HNSW), darker blue is a stronger policy. In `costs`, dark blue is the effect of `α = 1`. |
| Oranges from light to dark | Class size, in `layers` |
| Aqua / violet | Rare classes counted per class / all queries counted per vector, in `conditions` |
| Green / grey | True neighbours of the query's class / of other classes, in `embedding` |
| Grey / yellow / magenta | Insertion order: random (the reference) / rare classes last / one class at a time, in `order` |
| Blue to red through grey | Gain to loss, in the heat maps of `regimes` |

**Intervals.** A bar through a point is the **95% interval of the mean over replicates** (Student's t). Replicates are paired: the effect of a replicate is its value with `α > 0` minus its value with `α = 0`, both built from the same shuffled base and the same random draws. An interval that does not cross zero means the effect is distinguishable from no effect *at that point*; most figures are exploratory, so that is evidence, not a test.

**Grey bands.** Wherever a band is drawn around zero it is the **margin of practical relevance** fixed before the data: ±0.5 points of recall, or ±3% of cost. A whole interval inside the band is a negligible effect; a whole interval outside it is a relevant one.

**Faded points.** A point computed from fewer than 30 queries is drawn faded. With iNaturalist's 3 queries per species, the 2–3 size range is often faded.

**Size ranges.** Classes are grouped by base size into 2–3, 4–7, 8–15, 16–31, 32–63, 64–127, 128–255 and 256+ vectors. A range with no class in a dataset is simply absent (Places-LT has no class under 5 vectors; balanced CIFAR-100 has only 64–127).

**"Equal cost".** An effect read at the cost of HNSW with a given `ef`: the other index's recall is interpolated at exactly that number of distance computations. A cell or point with no value means that cost lies outside the range the other index measured; it is never extrapolated.

**The two rounds of iNaturalist.** Round 1 built replicates 0–9 and round 2 built replicates 10–19 of the same condition, measured the same way. The descriptive figures `regimes`, `conditions` and `costs` pool them (20 pairs for `α = 1` against HNSW). Only the confirmatory tests keep them apart, because round 2 exists to check round 1 on builds that played no part in choosing what to test. The other figures show the round-1 builds, which are the only ones with every `α`.

---

## promotion — Promotion against class size

`promotion.png` · expectation M1 · iNaturalist and Places-LT

**Question.** Does the policy promote each class at the rate the formula prescribes?

**What is drawn.** One panel per dataset. The x axis is the class size in vectors, on a logarithmic scale: each labelled tick is ten times the previous one (10⁰ = 1, 10¹ = 10, 10² = 100, 10³ = 1,000), and the unlabelled ticks between them are 2, 3, ..., 9 times the power. Classes are pooled into narrow bins of size (each bin spans a factor of about 1.28) and each point is placed at its bin's mean size, so the points reach the largest classes: 1,000 vectors in iNaturalist, about 5,000 in Places-LT. The y axis is the share of the bin's vectors that reached layer 1 or above, also logarithmic. One line per `α`, mean over builds. The legend gives the slope of each line, fitted on classes of at least 32 vectors.

**How to read it.** On log-log axes the formula's promise is a straight line of slope `−α`: at `α = 1`, a class ten times larger is promoted ten times less often. HNSW (grey) is flat at about 1/M ≈ 6%: every class is promoted at the same rate. As `α` grows the lines rotate clockwise around a pivot near the size of a typical class: small classes go up, large ones go down. At the far left the lines bend: a class of 2 vectors cannot have more than 100% of itself promoted, so the policy saturates there (in LAHNSW.md this is the *capping* property).

**What to look for.** The slopes in the legend against `−α` (the protocol accepts ±0.05). The confirmatory report adds the check that every built index reproduces, class by class, the promotions of the policy simulated alone with the same random draws.

---

## layers — Who is in the upper layers

`layers.png` · expectations M2, M3 · iNaturalist

**Question.** What does the policy change in the composition of the upper layers, and does it change their size?

**Left panel: make-up.** Two groups of stacked bars, layer 1 and layer 2. In each group, the first bar (*base*) is the whole base split by class size; then one bar per `α`. Each bar is split into four size groups (lightest: classes of up to 15 vectors; darkest: 256 or more) and the segments add to 100% of the layer's nodes. The number printed in the lightest segment is the percentage of the layer that comes from classes of up to 15 vectors.

**How to read it.** With `α = 0` the layer looks exactly like the base: promotion ignores classes, so the layer is a random sample. As `α` grows, the light segments grow and the dark ones shrink. This is the policy working.

**Right panel: coverage.** For layers 1 to 3, one bar per `α`: the share of all classes that have at least one node in the layer. The black line over each group is the **ceiling**: a layer of `L` nodes cannot contain more than `L` classes, so coverage cannot exceed `L / C`. Layer 1 of iNaturalist (~27,000 nodes, 8,142 classes) could hold every class; layer 2 (~1,700 nodes) at most 21%; layer 3 (~105) about 1.3%.

**How to read it.** The bars rise with `α` toward the ceiling. Once a layer's ceiling is far below 100%, the policy can at most fill the layer with distinct classes; it cannot make every class present. The layer sizes themselves stay the same for every `α` (largest change 1.9%); RESULTS.md gives them.

---

## order — Insertion order and layer size

`order.png` · expectation M4 · policy simulated alone on iNaturalist labels, M = 16

**Question.** The policy counts classes as their vectors arrive. How wrong do the upper layers get when the arrival order misleads it?

**The three orders.**

- *Random order*: the whole base shuffled uniformly. The default of every other experiment.
- *Rare classes last*: the base is split in two parts, inserted one after the other. First every vector of the non-tail classes, shuffled together (classes mixed); then every vector of the tail classes (the 25% smallest; 16 vectors or fewer in iNaturalist), also shuffled together. Classes are not kept in blocks.
- *One class at a time*: all vectors of a class are inserted together before the next class starts. The classes come in random order, with no sorting by size, and the vectors of each class are shuffled within it.

**What is drawn.** Two panels, layer 1 and layer 2. The x axis is `α`; the y axis is the layer's size relative to `α = 0` with the same order and draws. One line per insertion order, labelled at its end, with a shaded 95% band over replicates (mostly thinner than the line).

**How to read it.** All lines start at 0% because `α = 0` ignores classes. Random order stays at 0%: the running counts are proportional to the final ones, so the policy keeps layer sizes. When rare classes arrive last, the common classes have already filled the counters, so every rare vector looks very rare and is promoted too much. When classes arrive one at a time, every class starts as "one vector, therefore rare", and the first vectors of every class are over-promoted. The growth is larger in layer 2 than in layer 1, because the over-promotion multiplies at each level.

**What it does not show.** Whether the larger layers hurt search; that is `costs`.

---

## entry — Where the descent enters the bottom layer

`entry.png` · expectation M5, test C1 · iNaturalist (top row) and Places-LT (bottom row)

**Question.** Does the descent through the upper layers end closer to queries of rare classes?

**Left panels: rank of the entry node.** For each query, the *entry rank* is the position of the node where the descent ends among all base vectors sorted by distance to the query: 1 means the search starts at the nearest neighbour. The y axis (log) is the median rank over the queries of each size range, then averaged over builds; x is the size range of the query's class. One line per `α`.

**How to read it.** Lower is better. For rare classes the lines go down as `α` grows; for the largest classes they go up, because those classes lost nodes in the upper layers. The crossing point is where the policy stops helping.

**Right panels: entry in the query's class.** The share of queries whose entry node belongs to the query's own class. The dashed black line is how often the query's true nearest neighbour is of its class. It is a reference, not a ceiling: the entry node is usually not the nearest neighbour, so it can belong to the query's class more often than the nearest neighbour does.

**How to read it.** Rising lines on the left, falling on the right, mirror the left panel. On iNaturalist the dashed line sits well above every curve: the embedding often puts a query near its own class, and the upper layers still miss it. On Places-LT the curves of rare classes reach and pass the dashed line: at `α = 1` the descent ends in the query's class more often than the nearest neighbour itself is of that class.

---

## graph — The bottom layer

`graph.png` · expectation M6 · iNaturalist, replicates built with every `α`

A verification figure: it shows that nothing changes, and one sentence says the same (RESULTS.md, M6).

**What is drawn.** Mean number of incoming links per bottom-layer node, by the size range of the node's class, one dot per `α`. Only replicates that exist for every `α` are drawn; averaging each `α` over its own replicates would show replicate noise as an effect.

**How to read it.** The dots of one range coincide: per replicate, the in-degree is the same for every `α` to the third decimal. The 2–3 range is higher because it contains only a couple of nodes; it is not an effect.

---

## quality_cost — Quality against cost

`quality_cost.png` · expectations E0, E1, E2 · iNaturalist (top) and Places-LT (bottom)

**Question.** Is there room for a better upper layer to help, and does the policy use it at equal search cost?

**Left panel: the room.** Recall@1 of all queries against cost (distance computations per query, log scale). The solid grey line is HNSW, one point per `ef` from 1 to 256. Two controls bound what any choice of upper layers could achieve:

- *No hierarchy* (dotted): skip the upper layers and start the bottom search from one fixed node. This is the floor.
- *Best entry* (dashed): start the bottom search at the query's true nearest neighbour. This is the ceiling. With `k = 1` its recall is 100% by construction, since it starts at the answer.

The vertical distance between HNSW and best entry is all a better upper layer could gain. It is large at small `ef` (about 50 points of recall@1 at `ef = 1`), about one point at `ef = 32` and under half a point from `ef = 64` on. With `k = 10` the same gap is already under 0.3 points from `ef = 10`.

**Middle panel: rare classes, per class.** The change in recall@1 of tail queries, `α = 0.5` and `α = 1` minus HNSW, at equal cost. The x axis is the cost of HNSW at each `ef` (so x = 200 means "at the budget HNSW spends with the `ef` that costs 200"). Points and bars: mean and 95% interval over builds.

**Right panel: all queries, per vector.** The same change for all queries weighted by class size, that is, as if searches followed the data.

**How to read it.** In the middle panel the gain is largest at the smallest budget and decays to zero as the budget grows, matching the room in the left panel. In the right panel the change is negative at small budgets: when queries follow the data, the common classes (which lost upper-layer nodes) dominate the average. Both curves converge to zero at large budgets: with enough `ef` the bottom search finds the answer from any entry point.

---

## regimes — Where the change happens: budget × class size

`regimes.png` · expectations E1, E2 · every realistic and controlled dataset

**Question.** For each class size and each search budget, does `α = 1` gain or lose at equal cost?

**What is drawn.** One heat map per dataset or condition. Rows: size ranges (smallest at the bottom). Columns: the reference budget, the cost of HNSW at that `ef`; the left half (labelled *recall@1* on top) has `ef` = 1, 2, 4, the right half (*recall@10*) `ef` = 10, 16, 32. Colour: change in recall, `α = 1` minus HNSW, per class, mean over builds; blue is a gain, red a loss, and the colour scale stops at ±15 points. A dot (•) marks a cell whose 95% interval excludes zero; a diamond (◆) one whose interval lies entirely beyond ±0.5 points. A white cell has no value: at that budget `α = 1` could not be made as cheap as HNSW (most often the largest classes at the smallest `ef` of each `k`).

**How to read it.** Look for the blue corner: small classes, small budgets. Its size and darkness say how strong the effect is; the red band at the top of the left half says what the largest classes pay; the near-white right half says the effect almost disappears with `k = 10` and larger `ef`. Compare panels: balanced CIFAR-100 (ratio 1) should be white (placebo); ratio 10 and 100 should be progressively bluer; the separated synthetic set should be bluer than the mixed one.

---

## query_mix — Who pays: the query mix

`query_mix.png` · expectation E2 · iNaturalist (top) and Places-LT (bottom)

**Question.** The policy moves recall from common to rare classes. Whether that is a net gain depends on how often each class is searched for. For which query mixes is it worth it?

**What is drawn.** The x axis is `β`: a class of size `n` is weighted proportionally to `n^β` when averaging over queries. `β = −1` favours rare classes, `β = 0` counts every class once (per class), `β = 1` counts every vector once (per vector, queries follow the data). The y axis is the change in recall of all queries at equal cost against HNSW, one line per `α`. Left: recall@1 at the budget of HNSW with `ef = 2`; right: recall@10 at `ef = 16`.

**How to read it.** Every line falls from left to right: the more queries come from common classes, the less the policy is worth. The `β` where a line crosses zero is the break-even mix. Stronger `α` gains more on the left and loses more on the right, so the lines fan out and cross each other: the best `α` depends on `β`. In these results `α = 1` gains most for `β ≤ 0`, and near `β = 1` every `α` loses except `α = 0.25` on iNaturalist.

---

## embedding — Same-class and other-class neighbours

`embedding.png` · expectations E1, E3 · iNaturalist (top) and Places-LT (bottom)

**Question.** The policy uses labels, but recall counts every true neighbour, whatever its class. Where does the gain come from?

**Left panel: embedding purity.** For each size range, the share of a query's 10 true nearest neighbours that belong to its class (green, the colour of "the query's class"). It needs no index: it says how much the embedding groups a class together. Rare classes have low purity because they have few vectors to be neighbours with.

**Right panel: the change, split.** At the cost of HNSW with `ef = 16`, the change in recall@10 with `α = 1` counted separately over the true neighbours of the query's class (green) and over those of other classes (grey). Size ranges with fewer than 30 queries are left out.

**How to read it.** If the policy only helped find the query's own class at the expense of the rest, green would be positive and grey negative. Instead both move together in rare classes, with green larger: entering the right region of the graph helps find every nearby neighbour, and the query's class most. In the largest classes both fall together.

---

## conditions — The effect across conditions

`conditions.png` · expectations E3, E4 · every experiment

**Question.** Does the low-budget gain of rare classes hold beyond iNaturalist, and how does it depend on imbalance, separation, number of classes, base size and `M`?

**The form: a forest plot.** A forest plot lists many estimates of the same quantity, one per row, on one shared axis, so they can be compared at a glance. Each estimate is a dot (the mean over replicates) with a horizontal line (its 95% interval). The vertical line at zero is "no effect". Reading a row:

- the **dot** says how large the effect is and in which direction: right of zero is a gain, left a loss;
- the **line** says how sure we are: a short line is a precise estimate, a long one an uncertain estimate;
- a line that **does not cross zero** is an effect distinguishable from none; a line entirely **inside the grey band** (±0.5 points) is an effect too small to matter; a line entirely **outside** it is an effect that matters;
- an **arrow** at the end of a line means the interval continues past the edge of the axis (the axis is kept to the range of the dots, so one very uncertain estimate does not squeeze all the others).

**What is drawn.** Rows are grouped by factor under a bold heading: dataset; imbalance ratio (CIFAR-100-LT); class separation (synthetic); number of classes (iNaturalist subsets); share of the base inserted; links per node `M`. Within a factor, read the rows from top to bottom as a small experiment with one thing changing. Each row has two marks: aqua for rare classes with every class counting once, violet for all queries with every vector counting once, both `α = 1` against HNSW at equal cost. The two columns are two budgets: left, recall@1 at the cost of HNSW with `ef = 2` (the quantity of the round-2 tests); right, recall@10 at `ef = 16` (that of round 1). Each column has one axis for all its rows, so rows compare directly; the two columns have different scales.

**How to read it.** In the left column the aqua marks sit well right of zero almost everywhere and the violet ones left of it: rare classes gain several points, all queries counted per vector lose a few. The placebo (imbalance 1) sits on zero. In the right column almost everything is inside the grey band: at that budget the effect is small.

---

## costs — Costs

`costs.png` · expectations E5, M4 · `α = 1` against HNSW

**Question.** What does the policy cost, beyond what it does to recall?

**What is drawn.** Six rows: iNaturalist (both rounds pooled) and Places-LT in random order; iNaturalist with `M = 8` and `M = 32`; iNaturalist with rare classes last and with one class at a time. Three panels, each the change of `α = 1` against HNSW on the same replicate, in percent, mean and 95% interval (a forest plot, read as described under `conditions`):

1. **Distance computations to build** the index.
2. **Memory of the upper layers**: links stored above layer 0, which grows with the size of the upper layers.
3. **Search cost to reach recall@10 = 0.95**, all queries per vector: how many more distance computations a query needs, on average, to reach the same quality.

The grey band is ±3%. The other experiments (CIFAR-100-LT, synthetic, class subsets) are left out: their build work is within ±0.13% of HNSW, their upper-layer memory within −3.8% to +0.6%, and their search cost within −0.2% to +3.8%. The number of layers never changes measurably (it is 5 or 6, so one layer is a ±17–20% step). RESULTS.md has all of them.

**How to read it.** In random order every row of the first two panels sits at zero. The two skewed orders stand out: the inflated upper layers (`order`) cost memory and build work. The third panel is where the per-vector loss of `quality_cost` shows up as cost.

---

## The confirmatory tests

The eight confirmatory tests are reported as a table, not a figure: each has its own quantity and unit (log rank, points of recall@10, percent of build cost, points of recall@1), so one chart would need eight axes. `results/reports/confirmatory.md` and `confirmatory_round_2.md` hold the estimates, intervals, p-values, decisions and power; RESULTS.md §2 summarises them.

---

## Which figure answers which expectation

| Expectation (PROTOCOL.md §3) | Figures |
|---|---|
| M1 Promotion follows the formula | `promotion` |
| M2 Layers keep their size | `layers`, `order` (random order), `costs` |
| M3 Rare classes appear in the upper layers | `layers` |
| M4 Insertion order matters | `order`, `costs` |
| M5 Rare-class queries start closer | `entry`; test C1 |
| M6 The bottom layer is unchanged | `graph` |
| E0 There is room to improve | `quality_cost` (left) |
| E1 Rare classes gain at equal cost | `quality_cost`, `regimes`, `embedding`; tests C2, C6, C8 |
| E2 Common classes pay; the net depends on the mix | `quality_cost`, `regimes`, `query_mix`; tests C3, C5, C7 |
| E3 Imbalance and separation drive the effect | `regimes`, `conditions` |
| E4 Scale and `M` | `conditions` |
| E5 No hidden costs | `costs`; test C4 |
