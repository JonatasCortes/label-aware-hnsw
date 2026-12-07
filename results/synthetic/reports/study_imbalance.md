# Study: imbalance

Does the effect of the label-aware policy grow with the imbalance?

- varies: imbalance
- seeds per point: 2
- gains are the challenger minus the baseline, in percentage points, averaged over the costs both curves cover; each cell is mean ± standard deviation over seeds, with the seeds where the challenger was ahead.
- many comparisons are made here: read the size of the gain and the number of wins before any p-value (see the condition reports).

## Reference: exact search

What exact search gets from these vectors. A score below 1 here comes from the embeddings, not from the index. It is a reference and not a bound: an approximate search can score above it.

| point | queries | purity@1 | purity@5 | purity@10 | vote accuracy@1 | vote accuracy@5 | vote accuracy@10 |
|---|---|---|---|---|---|---|---|
| all classes, tail 1 (n≈27000) | 6000 | 0.710 | 0.674 | 0.652 | 0.710 | 0.799 | 0.826 |
| all classes, tail 10 (n≈10651) | 2308 | 0.705 | 0.671 | 0.644 | 0.705 | 0.805 | 0.831 |
| all classes, tail 100, 100% of the base (n≈5957) | 1282 | 0.754 | 0.717 | 0.686 | 0.754 | 0.828 | 0.837 |

## Gain in recall@1

| point | overall | few | medium | many |
|---|---|---|---|---|
| all classes, tail 1 (n≈27000) | +0.17 ± 0.04 (2/2) | +0.03 ± 0.07 (1/2) | +0.10 ± 0.11 (2/2) | +0.39 ± 0.05 (2/2) |
| all classes, tail 10 (n≈10651) | +0.14 ± 0.01 (2/2) | -0.03 ± 0.69 (1/2) | -0.13 ± 0.34 (1/2) | +0.29 ± 0.00 (2/2) |
| all classes, tail 100, 100% of the base (n≈5957) | -0.04 ± 0.11 (1/2) | +0.62 ± 0.91 (1/2) | -0.79 ± 0.11 (0/2) | +0.08 ± 0.08 (2/2) |

## Gain in recall@5

| point | overall | few | medium | many |
|---|---|---|---|---|
| all classes, tail 1 (n≈27000) | +0.10 ± 0.02 (2/2) | +0.06 ± 0.08 (2/2) | +0.07 ± 0.09 (2/2) | +0.18 ± 0.22 (2/2) |
| all classes, tail 10 (n≈10651) | -0.01 ± 0.07 (1/2) | -0.06 ± 0.45 (1/2) | -0.11 ± 0.15 (1/2) | +0.05 ± 0.13 (1/2) |
| all classes, tail 100, 100% of the base (n≈5957) | -0.09 ± 0.16 (1/2) | -0.49 ± 1.56 (1/2) | -0.28 ± 0.20 (0/2) | -0.03 ± 0.22 (1/2) |

## Gain in recall@10

| point | overall | few | medium | many |
|---|---|---|---|---|
| all classes, tail 1 (n≈27000) | +0.14 ± 0.02 (2/2) | +0.07 ± 0.01 (2/2) | +0.16 ± 0.01 (2/2) | +0.19 ± 0.08 (2/2) |
| all classes, tail 10 (n≈10651) | +0.03 ± 0.02 (2/2) | -0.04 ± 0.36 (1/2) | -0.02 ± 0.00 (0/2) | +0.07 ± 0.04 (2/2) |
| all classes, tail 100, 100% of the base (n≈5957) | -0.13 ± 0.16 (0/2) | -0.11 ± 0.14 (0/2) | -0.45 ± 0.24 (0/2) | -0.06 ± 0.16 (1/2) |

## Gain in purity@1

| point | overall | few | medium | many |
|---|---|---|---|---|
| all classes, tail 1 (n≈27000) | -0.03 ± 0.05 (1/2) | +0.04 ± 0.02 (2/2) | -0.08 ± 0.07 (0/2) | -0.04 ± 0.11 (1/2) |
| all classes, tail 10 (n≈10651) | -0.00 ± 0.04 (1/2) | +0.42 ± 0.29 (2/2) | -0.27 ± 0.09 (0/2) | +0.04 ± 0.17 (1/2) |
| all classes, tail 100, 100% of the base (n≈5957) | -0.01 ± 0.05 (1/2) | +0.00 ± 0.00 (0/2) | +0.02 ± 0.20 (1/2) | -0.01 ± 0.02 (1/2) |

## Gain in purity@5

| point | overall | few | medium | many |
|---|---|---|---|---|
| all classes, tail 1 (n≈27000) | +0.07 ± 0.01 (2/2) | +0.14 ± 0.11 (2/2) | +0.04 ± 0.03 (2/2) | +0.04 ± 0.16 (1/2) |
| all classes, tail 10 (n≈10651) | +0.07 ± 0.01 (2/2) | +0.19 ± 0.10 (2/2) | -0.06 ± 0.12 (1/2) | +0.11 ± 0.01 (2/2) |
| all classes, tail 100, 100% of the base (n≈5957) | +0.05 ± 0.03 (2/2) | +0.22 ± 0.08 (2/2) | -0.02 ± 0.55 (1/2) | +0.06 ± 0.07 (2/2) |

## Gain in purity@10

| point | overall | few | medium | many |
|---|---|---|---|---|
| all classes, tail 1 (n≈27000) | +0.05 ± 0.05 (2/2) | +0.11 ± 0.09 (2/2) | -0.02 ± 0.03 (1/2) | +0.05 ± 0.20 (1/2) |
| all classes, tail 10 (n≈10651) | +0.02 ± 0.01 (2/2) | +0.07 ± 0.20 (1/2) | -0.07 ± 0.10 (0/2) | +0.05 ± 0.02 (2/2) |
| all classes, tail 100, 100% of the base (n≈5957) | +0.03 ± 0.09 (1/2) | -0.12 ± 0.18 (1/2) | +0.14 ± 0.43 (1/2) | +0.02 ± 0.03 (1/2) |

## Gain in vote accuracy@1

| point | overall | few | medium | many |
|---|---|---|---|---|
| all classes, tail 1 (n≈27000) | -0.03 ± 0.05 (1/2) | +0.04 ± 0.02 (2/2) | -0.08 ± 0.07 (0/2) | -0.04 ± 0.11 (1/2) |
| all classes, tail 10 (n≈10651) | -0.00 ± 0.04 (1/2) | +0.42 ± 0.29 (2/2) | -0.27 ± 0.09 (0/2) | +0.04 ± 0.17 (1/2) |
| all classes, tail 100, 100% of the base (n≈5957) | -0.01 ± 0.05 (1/2) | +0.00 ± 0.00 (0/2) | +0.02 ± 0.20 (1/2) | -0.01 ± 0.02 (1/2) |

## Gain in vote accuracy@5

| point | overall | few | medium | many |
|---|---|---|---|---|
| all classes, tail 1 (n≈27000) | +0.14 ± 0.08 (2/2) | +0.15 ± 0.27 (1/2) | +0.14 ± 0.03 (2/2) | +0.11 ± 0.01 (2/2) |
| all classes, tail 10 (n≈10651) | +0.01 ± 0.20 (1/2) | +0.24 ± 0.70 (1/2) | -0.21 ± 0.41 (1/2) | +0.07 ± 0.00 (2/2) |
| all classes, tail 100, 100% of the base (n≈5957) | +0.11 ± 0.12 (2/2) | +0.03 ± 0.98 (1/2) | +0.08 ± 0.30 (1/2) | +0.12 ± 0.05 (2/2) |

## Gain in vote accuracy@10

| point | overall | few | medium | many |
|---|---|---|---|---|
| all classes, tail 1 (n≈27000) | +0.16 ± 0.01 (2/2) | +0.23 ± 0.23 (2/2) | +0.10 ± 0.11 (2/2) | +0.15 ± 0.14 (2/2) |
| all classes, tail 10 (n≈10651) | +0.07 ± 0.02 (2/2) | +0.41 ± 0.17 (2/2) | -0.04 ± 0.08 (1/2) | +0.05 ± 0.11 (1/2) |
| all classes, tail 100, 100% of the base (n≈5957) | +0.02 ± 0.06 (1/2) | +0.10 ± 0.12 (2/2) | +0.25 ± 0.33 (2/2) | -0.03 ± 0.00 (0/2) |

## Cost of building the index

| point | hnsw distances | label-aware distances | distances ratio | hnsw seconds | label-aware seconds |
|---|---|---|---|---|---|
| all classes, tail 1 (n≈27000) | 131101613 | 128469476 | 0.98 | 86.1 | 83.9 |
| all classes, tail 10 (n≈10651) | 42143865 | 41082396 | 0.97 | 29.3 | 28.5 |
| all classes, tail 100, 100% of the base (n≈5957) | 21347707 | 20983749 | 0.98 | 15.1 | 14.8 |
