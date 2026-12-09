# From nearest neighbours to the label-aware HNSW

This document builds up, step by step, the index this project studies. It starts with the problem (finding the nearest vectors), moves to approximate search and to HNSW, one of its most used methods, and ends with the change this project makes to HNSW: the label-aware layer policy (LAHNSW). No prior knowledge of the field is assumed. Every formula is followed by a worked example with numbers.

---

## Contents

1. [k-nearest-neighbour search](#1-k-nearest-neighbour-search)
2. [Approximate nearest-neighbour search](#2-approximate-nearest-neighbour-search)
3. [HNSW](#3-hnsw)
4. [The label-aware HNSW](#4-the-label-aware-hnsw)
5. [Symbols](#5-symbols)

---

## 1. k-nearest-neighbour search

### 1.1 Objects as vectors

A neural network can turn a photo, a sentence or a product into a list of numbers, a **vector**, called an **embedding**. Networks are trained so that similar objects get nearby vectors: two photos of the same bird species end up close, a bird and a car far apart. In this project every photo becomes a vector of 384 numbers, computed by the image model DINOv2-small.

Once objects are vectors, "find the objects most similar to this one" becomes "find the stored vectors closest to this vector".

### 1.2 Distance

Closeness is measured with the **cosine distance**:

```
d(x, y) = 1 − cos(angle between x and y) = 1 − (x · y) / (|x| |y|)
```

Two vectors pointing the same way have distance 0, perpendicular vectors distance 1, opposite vectors distance 2. Only the direction matters, not the length. If every vector is first scaled to length 1, the distance is simply `1 − x · y`, one dot product.

Example: `x = (0.6, 0.8)` and `y = (1, 0)` both have length 1; `x · y = 0.6`, so `d(x, y) = 0.4`.

### 1.3 The problem

The stored vectors form the **base**, with `N` vectors. A **query** is a vector we search for. **k-nearest-neighbour (kNN) search** returns the `k` base vectors closest to the query.

The exact method compares the query with every base vector and keeps the `k` smallest distances. It always gives the right answer, but its work grows with `N`: with 437,513 vectors of 384 numbers, one query needs 437,513 distances, about 168 million multiplications. For one query that is fast; for millions of queries per day over billions of vectors it is not.

---

## 2. Approximate nearest-neighbour search

### 2.1 Trading accuracy for work

**Approximate nearest-neighbour (ANN)** indexes organise the base in advance so that a query only needs to look at a small part of it. In exchange, they may miss some of the true nearest neighbours. Two numbers describe an ANN search:

- **Recall@k**: the fraction of the true `k` nearest neighbours that the search returned. If the true 10 nearest are `{a, …, j}` and the search returns 9 of them plus a wrong one, recall@10 is 0.9. Recall@1 is simply whether the single nearest neighbour was found.
- **Cost**: the work done. This project counts the number of distance computations, which, unlike time, does not depend on the machine or on what else it is running.

Every ANN index has some knob that moves along this trade-off: more work, higher recall.

### 2.2 Families of indexes

- **Trees** split the space into regions recursively. They work well in few dimensions and poorly in hundreds.
- **Hashing** puts nearby vectors in the same bucket with high probability.
- **Quantisation** compresses vectors so that many distances can be estimated cheaply.
- **Graphs** link each vector to some of its neighbours and search by walking along the links. They give the best recall for a given cost on most benchmarks, and HNSW is the best-known of them.

### 2.3 Searching a graph

Suppose every base vector is a node, linked to a few nearby nodes. A **greedy search** starts at some node, looks at its neighbours, moves to the one closest to the query, and repeats until no neighbour is closer. It is fast, but it can stop at a node that is only closer than its own neighbours (a local minimum), not the true nearest.

The **best-first search** fixes much of this by keeping a list of the `ef` best nodes found so far instead of one:

1. Put the starting node in the list and in a queue of nodes to expand.
2. Take from the queue the node closest to the query. If it is farther than the worst node in a full list, stop.
3. Compute the distance from the query to each of its neighbours not seen before. Each one that beats the worst node in the list (or finds the list not yet full) enters the list and the queue; the list drops its worst node when it grows beyond `ef`.
4. Go back to step 2.
5. Return the `k` best nodes of the list.

With `ef = 1` this is the greedy search. A larger `ef` explores more of the graph, finds more true neighbours and computes more distances. `ef` is the knob of graph indexes.

The remaining difficulty is the starting point: a search that starts far from the query spends its work walking towards it, and with a small `ef` it may get stuck on the way. HNSW solves this with layers.

---

## 3. HNSW

**HNSW** (Hierarchical Navigable Small World; Malkov and Yashunin, 2016) stacks several graphs of decreasing size, like a map with several zoom levels.

### 3.1 Layers

- **Layer 0** holds every node. Each node keeps up to `2M` links to nearby nodes.
- **Layer 1** holds a random sample of about `1/M` of the nodes, **layer 2** about `1/M²`, and so on. In these upper layers each node keeps up to `M` links to nodes of the same layer.
- A node present in layer `l` is present in every layer below it. The highest layer it reaches is its **top layer**.

Because the upper layers are small, the links of their nodes span long distances: a few hops cross the whole space. Layer 0 is dense and has the short links needed for precise answers.

Example: with `M = 16` and 437,513 vectors, layer 1 holds about 437,513 / 16 ≈ 27,345 nodes, layer 2 about 1,709, layer 3 about 107 and layer 4 about 7.

### 3.2 The layer law

When a node is inserted it draws a random number `U`, uniform between 0 and 1, and gets

```
top = floor( −ln(1 − U) / ln M )
```

`−ln(1 − U)` is an exponential random number with mean 1. Dividing it by `ln M` and rounding down gives layer `l` or higher with probability

```
P(top ≥ l) = M^(−l)
```

Example (`M = 16`, `ln 16 = 2.773`): `U = 0.97` gives `−ln 0.03 = 3.507`, and `3.507 / 2.773 = 1.26`, so the node reaches layer 1 but not layer 2. A node reaches layer 1 or higher with probability `1/16 = 0.0625`, and layer 2 or higher with probability `1/256`.

The draw ignores everything about the vector: which nodes reach the upper layers is pure chance.

### 3.3 Search

A search starts at the **entry point**, a node of the highest layer.

1. **Descent.** In each upper layer, from the top down, it runs the greedy search (best-first with a list of one) towards the query, then drops to the layer below, starting from the node where it stopped.
2. **Bottom search.** In layer 0 it runs the best-first search with a list of `ef` nodes and returns the `k` best.

The node where the descent ends and the bottom search begins is called here the **layer 0 entry node**. The descent does not depend on `ef`; the work of the bottom search grows with it.

### 3.4 Insertion

A new node draws its top layer, then:

1. descends greedily from the entry point to its own top layer, as a search would;
2. in each layer from its top layer down to 0, runs a best-first search with a large list (the **construction list**, `efC`), and links to up to `M` of the candidates found (up to `2M` in layer 0);
3. each chosen neighbour links back to the new node; a neighbour whose links are already full measures its current neighbours plus the new one and keeps the best set, chosen with the same heuristic as below.

Neighbours are not simply the closest candidates. A candidate is accepted only if it is closer to the new node than to every neighbour already accepted. This **selection heuristic** spreads the links in different directions, so the graph stays connected across clusters instead of linking only inside dense groups.

If the new node's top layer is higher than any existing one, it becomes the entry point.

In this project: `M = 16` (also 8 and 32 in one experiment), `2M = 32` links in layer 0, `efC = 200` in the upper layers and 400 in layer 0.

### 3.5 What the hierarchy buys

The descent brings the bottom search close to the query before it starts, so even a small `ef` finds good answers. But the bottom search can also recover from a poor start by spending more work. The better the starting point matters most when `ef` is small and only the single nearest neighbour is wanted.

---

## 4. The label-aware HNSW

### 4.1 The problem with long tails

Many real collections are **imbalanced**, or **long-tailed**: a few classes (species, scene types, products) have thousands of examples and most have only a handful. iNaturalist 2018 has 8,142 species, from 2 to 1,000 photos each, with a median of 22.

In HNSW the top layer of a node does not depend on its class, so the upper layers are a uniform sample of the base, and a class's share of them is its share of the base. A class of 16 photos expects `16 / 16 = 1` node in layer 1 and `16 / 256 ≈ 0.06` in layer 2. Rare classes are often absent from the upper layers altogether. A query from such a class may finish the descent far from where its class lives, and the bottom search must cover that distance with its limited `ef`.

### 4.2 The idea

The **label-aware HNSW (LAHNSW)** changes one thing: how the top layer of each node is drawn. Nodes of rare classes are promoted more often, nodes of common classes less often, and the expected size of every layer stays the same as in HNSW. A parameter `α` between 0 and 1 sets the strength of the adjustment:

- `α = 0` is the original HNSW;
- `α = 1` gives every class, on average, the same number of nodes in each upper layer.

Everything else is unchanged: the search, the insertion, the selection heuristic, layer 0. **Queries carry no label**; labels are used only when inserting, to decide promotions.

### 4.3 The label-aware law

Each node `i`, of class `c`, gets

```
top_i = max( 0, floor( (−ln(1 − U_i) + ln q_i) / ln M ) )

q_i   = (t / S) · n_c^(−α)          with  S = Σ_j n_j^(1−α)
```

where `t` is the number of nodes inserted so far, `n_c` the number of nodes of class `c` so far, and the sum runs over every class `j` seen so far. All counts include node `i` itself.

The shift `ln q_i` multiplies the node's chance of promotion by `q_i`:

```
P(top ≥ l) = min( 1, q_i / M^l )
```

that is, the HNSW probability times `q_i`, capped at 1. Rare classes (small `n_c`) get `q > 1`; common classes `q < 1`. The factor `t / S` scales the multipliers so that they average 1 over the inserted nodes.

**Example: one draw.** An iNaturalist-like base, `M = 16`, `α = 1`. Then `S` is the number of classes `C`, and `q = (N/C) / n_c`. With `N/C = 53.7` vectors per class on average, a class of 16 vectors gets `q = 53.7 / 16 = 3.36`, and a class of 1,000 gets `q = 0.054`. A node of the class of 16 drawing `U = 0.995` gets `(5.298 + ln 3.36) / 2.773 = (5.298 + 1.212) / 2.773 = 2.35`: layer 2. With `α = 0` the same `U` gives `5.298 / 2.773 = 1.91`: layer 1.

**Example: probabilities.** Same base, layer 1: the class of 16 is promoted with probability `3.36 / 16 = 0.21` instead of `0.0625`; the class of 1,000 with `0.054 / 16 = 0.0034` instead of `0.0625`.

### 4.4 Properties

**P1. `α = 0` is HNSW.** With `α = 0`, `S = Σ_j n_j = t`, so `q = 1` for every node and the law reduces to Section 3.2. With the same random numbers the two indexes are identical, node for node.

**P2. Layer sizes are kept.** The average of `q` over the inserted nodes is

```
(1/t) Σ_c n_c · (t/S) · n_c^(−α) = (1/S) Σ_c n_c^(1−α) = 1
```

so the expected size of layer `l` is `N / M^l`, as in HNSW, as long as no probability is capped (P5). The memory and the descent cost of the upper layers do not change.

Example: three classes of 100, 10 and 1 vectors (`N = 111`), `α = 0.5`: `S = 10 + 3.162 + 1 = 14.16` and `t/S = 7.84`, so `q = 0.784`, `2.48` and `7.84`. Expected nodes in layer 1 or above (`M = 16`): `100 × 0.784 / 16 = 4.90`, `10 × 2.48 / 16 = 1.55`, `1 × 7.84 / 16 = 0.49`; total 6.94 = 111 / 16. With `α = 0`: 6.25, 0.625 and 0.0625, the same total.

**P3. At `α = 1` every class gets the same share.** The expected number of nodes of class `c` in layer `l` or above is `n_c · q_c / M^l = (N/C) / M^l`, equal for all classes (until capping).

**P4. Promotion falls with class size, with slope `−α`.** Taking logarithms of `P(top ≥ l) = q_c / M^l`:

```
ln P(top ≥ l) = ln(t/S) − l · ln M − α · ln n_c
```

On a log-log plot of promotion rate against class size the policy draws a straight line of slope `−α`. At `α = 0.5`, a class 100 times larger is promoted `100^0.5 = 10` times less often; at `α = 1`, 100 times less often. This holds exactly only when no probability is capped (P5) and when the counts at insertion time match the final counts (Section 4.5).

**P5. Capping.** When `q_i > M^l` the probability is capped at 1: the node is always promoted, but less than the formula asks. Example: `α = 1`, `N/C = 53.7`, a class of 2 vectors has `q = 26.9 > 16`, so its nodes always reach layer 1, while the formula would ask for 1.68 times that. Capping affects only very small classes at high `α`, and makes the upper layers slightly smaller than `N / M^l`.

**P6. Coverage ceiling.** Layer `l` holds about `N / M^l` nodes. If that is fewer than the number of classes `C`, not every class can have a node there, whatever the policy. At most `min(1, (N / M^l) / C)` of the classes can be present.

Example (iNaturalist, `N = 437,513`, `C = 8,142`, `M = 16`): layer 1 has about 27,345 nodes, 3.4 per class, so every class could appear; layer 2 has about 1,709, so at most 21% of the classes can. Above layer `log_M(N/C)` (here `log_16 53.7 = 1.44`) the policy can only change which classes are present, not include them all.

**P7. Only relative sizes matter.** Multiplying every class size by the same factor leaves `q` unchanged.

**P8. Nodes never move.** A node keeps the top layer drawn at its insertion, even when later counts would give it a different `q`.

### 4.5 Online counts and insertion order

The counts in `q` are those of the nodes inserted so far, not the final ones. The policy therefore works when vectors arrive one at a time and the final class sizes are unknown, as in a live system. The price is a dependence on the order in which vectors arrive.

- **Random order.** At time `t` a class of final size `n_c` has about `n_c · t / N` nodes, so running frequencies approximate the final ones and the realised promotion is close to the formula. The approximation is worst for the rarest classes, whose first nodes see very noisy counts.
- **Rare classes last.** Suppose a class of `n` vectors is inserted entirely at the end, with `α = 1`. Its `k`-th node sees `n_c = k`, so `q_k ≈ (N/C) / k`. Summed over its nodes, the class receives `(N/C) · H(n)` units of promotion, where `H(n) = 1 + 1/2 + … + 1/n ≈ ln n + 0.58`, instead of `N/C`. For `n = 20`, `H(20) = 3.6`: the class is promoted 3.6 times more than intended, and the upper layers grow.
- **Classes in blocks** (every vector of one class, then every vector of the next): every class goes through that early phase, so most classes are over-promoted and the upper layers can grow well beyond `N / M^l`, breaking P2.

### 4.6 How the policy can change a search

The policy changes only which nodes are in which upper layers. Since queries carry no label and the search is that of HNSW, there are only two routes by which a result can change:

1. **The layer 0 entry node.** Upper layers with more nodes of rare classes can end the descent closer to rare-class queries, and slightly farther from common-class ones.
2. **The layer 0 graph.** Each inserted node also descends through the upper layers to find where to link, so layer 0 may change slightly. Its links are chosen by a wide search (`efC = 400`), so this route is expected to be small.

Because the bottom search can recover from a poor start by spending more work, any effect should be **largest at small `ef` and `k = 1`** and fade as `ef` grows. Two control searches bound what route 1 can achieve for any layer policy:

- **No hierarchy**: the bottom search starts from the global entry point, skipping the descent.
- **Best entry**: the bottom search starts from the query's true nearest neighbour, the best start possible.

### 4.7 Cost of the policy

Drawing a top layer costs a few arithmetic operations per node. The running sum `S` changes only in the term of the class being inserted, so it is updated in constant time: `S ← S − (n_c − 1)^(1−α) + n_c^(1−α)`. The index needs one counter per class and no other memory.

---

## 5. Symbols

| Symbol | Meaning |
|---|---|
| `N` | Number of vectors in the base |
| `C` | Number of classes in the base |
| `n_c` | Number of base vectors of class `c` (so far, during insertion) |
| `t` | Number of nodes inserted so far, including the current one |
| `M` | Links per node in the upper layers (`2M` in layer 0); each layer is about `M` times smaller than the one below |
| `l` | Layer number, 0 at the bottom |
| `U` | Uniform random number drawn for each node |
| `α` | Strength of the class adjustment, `0 ≤ α ≤ 1` |
| `q_i` | Multiplier of the promotion probability of node `i` |
| `S` | Normalising sum `Σ_j n_j^(1−α)` |
| `ef` | Size of the candidate list of the bottom search |
| `efC` | Size of the candidate list while inserting |
| `k` | Number of neighbours returned |
