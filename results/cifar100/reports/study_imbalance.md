# Study: imbalance

Does the effect of the label-aware policy grow with the imbalance?

- varies: imbalance
- seeds per point: 10
- gains are the challenger minus the baseline, in percentage points, averaged over the costs both curves cover; each cell is mean ± standard deviation over seeds, with the seeds where the challenger was ahead.
- many comparisons are made here: read the size of the gain and the number of wins before any p-value (see the condition reports).

## Reference: exact search

What exact search gets from these vectors. A score below 1 here comes from the embeddings, not from the index. It is a reference and not a bound: an approximate search can score above it.

| point | queries | purity@1 | purity@5 | purity@10 | vote accuracy@1 | vote accuracy@5 | vote accuracy@10 |
|---|---|---|---|---|---|---|---|
| all classes, tail 1 (n≈50000) | 100000 | 0.819 | 0.784 | 0.761 | 0.819 | 0.843 | 0.845 |
| all classes, tail 10 (n≈19629) | 100000 | 0.769 | 0.720 | 0.690 | 0.769 | 0.786 | 0.782 |
| all classes, tail 100, 100% of the base (n≈10899) | 100000 | 0.677 | 0.603 | 0.553 | 0.677 | 0.664 | 0.635 |

## Gain in recall@1

| point | overall | few | medium | many |
|---|---|---|---|---|
| all classes, tail 1 (n≈50000) | +0.07 ± 0.04 (10/10) | +0.08 ± 0.08 (8/10) | +0.05 ± 0.07 (8/10) | +0.10 ± 0.06 (10/10) |
| all classes, tail 10 (n≈19629) | -0.02 ± 0.04 (3/10) | -0.01 ± 0.07 (4/10) | -0.00 ± 0.08 (5/10) | -0.03 ± 0.06 (4/10) |
| all classes, tail 100, 100% of the base (n≈10899) | +0.03 ± 0.04 (7/10) | +0.07 ± 0.08 (9/10) | -0.01 ± 0.05 (4/10) | +0.02 ± 0.05 (6/10) |

## Gain in recall@5

| point | overall | few | medium | many |
|---|---|---|---|---|
| all classes, tail 1 (n≈50000) | +0.12 ± 0.04 (10/10) | +0.12 ± 0.07 (10/10) | +0.10 ± 0.04 (10/10) | +0.13 ± 0.04 (10/10) |
| all classes, tail 10 (n≈19629) | +0.01 ± 0.04 (6/10) | +0.01 ± 0.06 (6/10) | +0.02 ± 0.06 (6/10) | -0.01 ± 0.02 (5/10) |
| all classes, tail 100, 100% of the base (n≈10899) | +0.00 ± 0.03 (4/10) | -0.00 ± 0.03 (3/10) | -0.00 ± 0.02 (4/10) | +0.02 ± 0.04 (5/10) |

## Gain in recall@10

| point | overall | few | medium | many |
|---|---|---|---|---|
| all classes, tail 1 (n≈50000) | +0.15 ± 0.04 (10/10) | +0.16 ± 0.06 (10/10) | +0.14 ± 0.04 (10/10) | +0.16 ± 0.03 (10/10) |
| all classes, tail 10 (n≈19629) | +0.02 ± 0.04 (7/10) | +0.03 ± 0.07 (8/10) | +0.02 ± 0.05 (6/10) | +0.01 ± 0.03 (6/10) |
| all classes, tail 100, 100% of the base (n≈10899) | -0.01 ± 0.04 (2/10) | -0.04 ± 0.04 (1/10) | -0.01 ± 0.04 (3/10) | +0.01 ± 0.04 (5/10) |

## Gain in purity@1

| point | overall | few | medium | many |
|---|---|---|---|---|
| all classes, tail 1 (n≈50000) | +0.01 ± 0.03 (5/10) | +0.01 ± 0.06 (6/10) | +0.01 ± 0.05 (6/10) | +0.02 ± 0.03 (7/10) |
| all classes, tail 10 (n≈19629) | -0.00 ± 0.02 (5/10) | +0.01 ± 0.05 (6/10) | -0.01 ± 0.03 (5/10) | -0.00 ± 0.03 (4/10) |
| all classes, tail 100, 100% of the base (n≈10899) | +0.01 ± 0.02 (9/10) | +0.03 ± 0.04 (7/10) | +0.02 ± 0.03 (9/10) | -0.01 ± 0.03 (3/10) |

## Gain in purity@5

| point | overall | few | medium | many |
|---|---|---|---|---|
| all classes, tail 1 (n≈50000) | +0.01 ± 0.02 (6/10) | +0.01 ± 0.04 (5/10) | +0.02 ± 0.03 (7/10) | +0.01 ± 0.02 (7/10) |
| all classes, tail 10 (n≈19629) | -0.00 ± 0.02 (5/10) | +0.01 ± 0.03 (6/10) | -0.00 ± 0.02 (4/10) | -0.01 ± 0.02 (3/10) |
| all classes, tail 100, 100% of the base (n≈10899) | +0.01 ± 0.01 (9/10) | +0.04 ± 0.03 (8/10) | +0.02 ± 0.02 (6/10) | -0.01 ± 0.02 (4/10) |

## Gain in purity@10

| point | overall | few | medium | many |
|---|---|---|---|---|
| all classes, tail 1 (n≈50000) | +0.01 ± 0.02 (5/10) | +0.01 ± 0.03 (5/10) | +0.01 ± 0.02 (7/10) | +0.00 ± 0.02 (6/10) |
| all classes, tail 10 (n≈19629) | +0.00 ± 0.01 (7/10) | +0.01 ± 0.03 (7/10) | +0.01 ± 0.01 (7/10) | -0.01 ± 0.02 (3/10) |
| all classes, tail 100, 100% of the base (n≈10899) | +0.02 ± 0.01 (9/10) | +0.04 ± 0.02 (9/10) | +0.02 ± 0.03 (9/10) | -0.01 ± 0.02 (1/10) |

## Gain in vote accuracy@1

| point | overall | few | medium | many |
|---|---|---|---|---|
| all classes, tail 1 (n≈50000) | +0.01 ± 0.03 (5/10) | +0.01 ± 0.06 (6/10) | +0.01 ± 0.05 (6/10) | +0.02 ± 0.03 (7/10) |
| all classes, tail 10 (n≈19629) | -0.00 ± 0.02 (5/10) | +0.01 ± 0.05 (6/10) | -0.01 ± 0.03 (5/10) | -0.00 ± 0.03 (4/10) |
| all classes, tail 100, 100% of the base (n≈10899) | +0.01 ± 0.02 (9/10) | +0.03 ± 0.04 (7/10) | +0.02 ± 0.03 (9/10) | -0.01 ± 0.03 (3/10) |

## Gain in vote accuracy@5

| point | overall | few | medium | many |
|---|---|---|---|---|
| all classes, tail 1 (n≈50000) | +0.01 ± 0.02 (8/10) | +0.02 ± 0.05 (5/10) | +0.01 ± 0.03 (6/10) | +0.02 ± 0.06 (7/10) |
| all classes, tail 10 (n≈19629) | +0.00 ± 0.03 (4/10) | +0.01 ± 0.04 (7/10) | +0.00 ± 0.04 (4/10) | -0.00 ± 0.04 (5/10) |
| all classes, tail 100, 100% of the base (n≈10899) | +0.02 ± 0.02 (7/10) | +0.04 ± 0.05 (7/10) | +0.03 ± 0.03 (8/10) | -0.01 ± 0.03 (3/10) |

## Gain in vote accuracy@10

| point | overall | few | medium | many |
|---|---|---|---|---|
| all classes, tail 1 (n≈50000) | +0.01 ± 0.03 (7/10) | +0.02 ± 0.06 (6/10) | +0.03 ± 0.04 (7/10) | +0.00 ± 0.04 (6/10) |
| all classes, tail 10 (n≈19629) | +0.00 ± 0.01 (8/10) | +0.01 ± 0.05 (7/10) | -0.00 ± 0.02 (3/10) | -0.00 ± 0.02 (7/10) |
| all classes, tail 100, 100% of the base (n≈10899) | +0.03 ± 0.02 (9/10) | +0.05 ± 0.04 (9/10) | +0.05 ± 0.04 (8/10) | -0.01 ± 0.04 (4/10) |

## Cost of building the index

| point | hnsw distances | label-aware distances | distances ratio | hnsw seconds | label-aware seconds |
|---|---|---|---|---|---|
| all classes, tail 1 (n≈50000) | 314780872 | 309703746 | 0.98 | 247.3 | 242.8 |
| all classes, tail 10 (n≈19629) | 119076746 | 117596690 | 0.99 | 84.8 | 83.8 |
| all classes, tail 100, 100% of the base (n≈10899) | 62522584 | 61969633 | 0.99 | 47.0 | 46.5 |
