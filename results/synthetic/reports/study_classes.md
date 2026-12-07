# Study: classes

How do recall and class based scores change with the number of classes?

- varies: classes
- seeds per point: 2
- gains are the challenger minus the baseline, in percentage points, averaged over the costs both curves cover; each cell is mean ± standard deviation over seeds, with the seeds where the challenger was ahead.
- many comparisons are made here: read the size of the gain and the number of wins before any p-value (see the condition reports).

## Reference: exact search

What exact search gets from these vectors. A score below 1 here comes from the embeddings, not from the index. It is a reference and not a bound: an approximate search can score above it.

| point | queries | purity@1 | purity@5 | purity@10 | vote accuracy@1 | vote accuracy@5 | vote accuracy@10 |
|---|---|---|---|---|---|---|---|
| 10 classes, tail 100 (n≈1120) | 244 | 0.939 | 0.914 | 0.900 | 0.939 | 0.955 | 0.955 |
| 30 classes, tail 100 (n≈3047) | 658 | 0.825 | 0.781 | 0.764 | 0.825 | 0.878 | 0.884 |
| all classes, tail 100, 100% of the base (n≈5957) | 1282 | 0.754 | 0.717 | 0.686 | 0.754 | 0.828 | 0.837 |

## Gain in recall@1

| point | overall | few | medium | many |
|---|---|---|---|---|
| 10 classes, tail 100 (n≈1120) | +0.08 ± 0.16 (1/2) | +1.74 ± 2.46 (1/2) | -0.01 ± 0.02 (0/2) | +0.02 ± 0.32 (1/2) |
| 30 classes, tail 100 (n≈3047) | -0.13 ± 0.20 (1/2) | -0.70 ± 3.10 (1/2) | -0.29 ± 0.04 (0/2) | -0.08 ± 0.38 (1/2) |
| all classes, tail 100, 100% of the base (n≈5957) | -0.04 ± 0.11 (1/2) | +0.62 ± 0.91 (1/2) | -0.79 ± 0.11 (0/2) | +0.08 ± 0.08 (2/2) |

## Gain in recall@5

| point | overall | few | medium | many |
|---|---|---|---|---|
| 10 classes, tail 100 (n≈1120) | -0.25 ± 0.15 (0/2) | +0.60 ± 0.80 (2/2) | -0.37 ± 0.04 (0/2) | -0.27 ± 0.22 (0/2) |
| 30 classes, tail 100 (n≈3047) | -0.00 ± 0.08 (1/2) | -0.06 ± 2.77 (1/2) | -0.20 ± 0.53 (1/2) | +0.03 ± 0.11 (1/2) |
| all classes, tail 100, 100% of the base (n≈5957) | -0.09 ± 0.16 (1/2) | -0.49 ± 1.56 (1/2) | -0.28 ± 0.20 (0/2) | -0.03 ± 0.22 (1/2) |

## Gain in recall@10

| point | overall | few | medium | many |
|---|---|---|---|---|
| 10 classes, tail 100 (n≈1120) | -0.27 ± 0.09 (0/2) | -0.28 ± 0.47 (1/2) | -0.28 ± 0.19 (0/2) | -0.27 ± 0.05 (0/2) |
| 30 classes, tail 100 (n≈3047) | -0.07 ± 0.06 (0/2) | -0.23 ± 0.25 (0/2) | -0.29 ± 0.39 (0/2) | -0.03 ± 0.01 (0/2) |
| all classes, tail 100, 100% of the base (n≈5957) | -0.13 ± 0.16 (0/2) | -0.11 ± 0.14 (0/2) | -0.45 ± 0.24 (0/2) | -0.06 ± 0.16 (1/2) |

## Gain in purity@1

| point | overall | few | medium | many |
|---|---|---|---|---|
| 10 classes, tail 100 (n≈1120) | -0.07 ± 0.10 (0/2) | +0.00 ± 0.00 (0/2) | +0.00 ± 0.00 (0/2) | -0.09 ± 0.13 (0/2) |
| 30 classes, tail 100 (n≈3047) | +0.27 ± 0.10 (2/2) | +1.44 ± 2.04 (1/2) | +0.96 ± 0.47 (2/2) | +0.10 ± 0.05 (2/2) |
| all classes, tail 100, 100% of the base (n≈5957) | -0.01 ± 0.05 (1/2) | +0.00 ± 0.00 (0/2) | +0.02 ± 0.20 (1/2) | -0.01 ± 0.02 (1/2) |

## Gain in purity@5

| point | overall | few | medium | many |
|---|---|---|---|---|
| 10 classes, tail 100 (n≈1120) | +0.05 ± 0.07 (2/2) | +0.00 ± 0.00 (0/2) | +0.10 ± 0.14 (1/2) | +0.04 ± 0.06 (2/2) |
| 30 classes, tail 100 (n≈3047) | +0.04 ± 0.06 (1/2) | -0.06 ± 0.89 (1/2) | +0.09 ± 0.15 (1/2) | +0.03 ± 0.13 (1/2) |
| all classes, tail 100, 100% of the base (n≈5957) | +0.05 ± 0.03 (2/2) | +0.22 ± 0.08 (2/2) | -0.02 ± 0.55 (1/2) | +0.06 ± 0.07 (2/2) |

## Gain in purity@10

| point | overall | few | medium | many |
|---|---|---|---|---|
| 10 classes, tail 100 (n≈1120) | +0.08 ± 0.08 (2/2) | +0.35 ± 0.49 (1/2) | +0.14 ± 0.20 (1/2) | +0.06 ± 0.08 (1/2) |
| 30 classes, tail 100 (n≈3047) | -0.03 ± 0.02 (0/2) | +0.14 ± 0.20 (1/2) | +0.17 ± 0.07 (2/2) | -0.07 ± 0.05 (0/2) |
| all classes, tail 100, 100% of the base (n≈5957) | +0.03 ± 0.09 (1/2) | -0.12 ± 0.18 (1/2) | +0.14 ± 0.43 (1/2) | +0.02 ± 0.03 (1/2) |

## Gain in vote accuracy@1

| point | overall | few | medium | many |
|---|---|---|---|---|
| 10 classes, tail 100 (n≈1120) | -0.07 ± 0.10 (0/2) | +0.00 ± 0.00 (0/2) | +0.00 ± 0.00 (0/2) | -0.09 ± 0.13 (0/2) |
| 30 classes, tail 100 (n≈3047) | +0.27 ± 0.10 (2/2) | +1.44 ± 2.04 (1/2) | +0.96 ± 0.47 (2/2) | +0.10 ± 0.05 (2/2) |
| all classes, tail 100, 100% of the base (n≈5957) | -0.01 ± 0.05 (1/2) | +0.00 ± 0.00 (0/2) | +0.02 ± 0.20 (1/2) | -0.01 ± 0.02 (1/2) |

## Gain in vote accuracy@5

| point | overall | few | medium | many |
|---|---|---|---|---|
| 10 classes, tail 100 (n≈1120) | +0.22 ± 0.29 (2/2) | +0.00 ± 0.00 (0/2) | +0.00 ± 0.00 (0/2) | +0.28 ± 0.36 (2/2) |
| 30 classes, tail 100 (n≈3047) | +0.05 ± 0.00 (2/2) | -0.03 ± 2.10 (1/2) | +0.16 ± 0.23 (1/2) | +0.03 ± 0.04 (2/2) |
| all classes, tail 100, 100% of the base (n≈5957) | +0.11 ± 0.12 (2/2) | +0.03 ± 0.98 (1/2) | +0.08 ± 0.30 (1/2) | +0.12 ± 0.05 (2/2) |

## Gain in vote accuracy@10

| point | overall | few | medium | many |
|---|---|---|---|---|
| 10 classes, tail 100 (n≈1120) | -0.08 ± 0.11 (0/2) | +0.00 ± 0.00 (0/2) | -0.01 ± 0.02 (0/2) | -0.09 ± 0.13 (0/2) |
| 30 classes, tail 100 (n≈3047) | -0.15 ± 0.28 (1/2) | +0.01 ± 0.02 (1/2) | -0.00 ± 0.44 (1/2) | -0.18 ± 0.43 (1/2) |
| all classes, tail 100, 100% of the base (n≈5957) | +0.02 ± 0.06 (1/2) | +0.10 ± 0.12 (2/2) | +0.25 ± 0.33 (2/2) | -0.03 ± 0.00 (0/2) |

## Cost of building the index

| point | hnsw distances | label-aware distances | distances ratio | hnsw seconds | label-aware seconds |
|---|---|---|---|---|---|
| 10 classes, tail 100 (n≈1120) | 4079284 | 4067984 | 1.00 | 2.0 | 2.0 |
| 30 classes, tail 100 (n≈3047) | 11624787 | 11506214 | 0.99 | 7.5 | 7.4 |
| all classes, tail 100, 100% of the base (n≈5957) | 21347707 | 20983749 | 0.98 | 15.1 | 14.8 |
