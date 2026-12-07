# Study: base_size

How do the scores change with the size of the base when the number of classes is fixed?

- varies: base_size
- seeds per point: 2
- gains are the challenger minus the baseline, in percentage points, averaged over the costs both curves cover; each cell is mean ± standard deviation over seeds, with the seeds where the challenger was ahead.
- many comparisons are made here: read the size of the gain and the number of wins before any p-value (see the condition reports).

## Reference: exact search

What exact search gets from these vectors. A score below 1 here comes from the embeddings, not from the index. It is a reference and not a bound: an approximate search can score above it.

| point | queries | purity@1 | purity@5 | purity@10 | vote accuracy@1 | vote accuracy@5 | vote accuracy@10 |
|---|---|---|---|---|---|---|---|
| all classes, tail 100, 10% of the base (n≈596) | 1266 | 0.665 | 0.588 | 0.523 | 0.665 | 0.755 | 0.780 |
| all classes, tail 100, 25% of the base (n≈1489) | 1276 | 0.692 | 0.654 | 0.611 | 0.692 | 0.785 | 0.810 |
| all classes, tail 100, 50% of the base (n≈2978) | 1281 | 0.728 | 0.686 | 0.650 | 0.728 | 0.806 | 0.813 |
| all classes, tail 100, 100% of the base (n≈5957) | 1282 | 0.754 | 0.717 | 0.686 | 0.754 | 0.828 | 0.837 |

## Gain in recall@1

| point | overall | few | medium | many |
|---|---|---|---|---|
| all classes, tail 100, 10% of the base (n≈596) | -0.22 ± 0.24 (0/2) | +0.18 ± 0.35 (1/2) | +0.17 ± 0.38 (1/2) | -0.35 ± 0.26 (0/2) |
| all classes, tail 100, 25% of the base (n≈1489) | +0.10 ± 0.10 (2/2) | +0.41 ± 0.37 (2/2) | +0.36 ± 0.41 (2/2) | +0.02 ± 0.02 (2/2) |
| all classes, tail 100, 50% of the base (n≈2978) | +0.08 ± 0.08 (2/2) | +1.57 ± 1.04 (2/2) | -0.06 ± 0.27 (1/2) | +0.04 ± 0.08 (1/2) |
| all classes, tail 100, 100% of the base (n≈5957) | -0.04 ± 0.11 (1/2) | +0.62 ± 0.91 (1/2) | -0.79 ± 0.11 (0/2) | +0.08 ± 0.08 (2/2) |

## Gain in recall@5

| point | overall | few | medium | many |
|---|---|---|---|---|
| all classes, tail 100, 10% of the base (n≈596) | -0.13 ± 0.15 (0/2) | -0.65 ± 0.06 (0/2) | -0.09 ± 0.01 (0/2) | -0.11 ± 0.20 (1/2) |
| all classes, tail 100, 25% of the base (n≈1489) | -0.02 ± 0.06 (1/2) | -0.50 ± 0.68 (0/2) | -0.09 ± 0.01 (0/2) | +0.02 ± 0.12 (1/2) |
| all classes, tail 100, 50% of the base (n≈2978) | +0.11 ± 0.09 (2/2) | -0.30 ± 0.04 (0/2) | -0.02 ± 0.52 (1/2) | +0.15 ± 0.01 (2/2) |
| all classes, tail 100, 100% of the base (n≈5957) | -0.09 ± 0.16 (1/2) | -0.49 ± 1.56 (1/2) | -0.28 ± 0.20 (0/2) | -0.03 ± 0.22 (1/2) |

## Gain in recall@10

| point | overall | few | medium | many |
|---|---|---|---|---|
| all classes, tail 100, 10% of the base (n≈596) | -0.17 ± 0.03 (0/2) | -0.72 ± 0.46 (0/2) | -0.27 ± 0.13 (0/2) | -0.10 ± 0.03 (0/2) |
| all classes, tail 100, 25% of the base (n≈1489) | -0.00 ± 0.09 (1/2) | -0.68 ± 0.35 (0/2) | -0.09 ± 0.22 (1/2) | +0.05 ± 0.08 (1/2) |
| all classes, tail 100, 50% of the base (n≈2978) | +0.12 ± 0.18 (1/2) | -0.09 ± 0.22 (1/2) | -0.04 ± 0.42 (1/2) | +0.16 ± 0.13 (2/2) |
| all classes, tail 100, 100% of the base (n≈5957) | -0.13 ± 0.16 (0/2) | -0.11 ± 0.14 (0/2) | -0.45 ± 0.24 (0/2) | -0.06 ± 0.16 (1/2) |

## Gain in purity@1

| point | overall | few | medium | many |
|---|---|---|---|---|
| all classes, tail 100, 10% of the base (n≈596) | +0.13 ± 0.17 (2/2) | +0.00 ± 0.00 (0/2) | -0.09 ± 0.34 (1/2) | +0.20 ± 0.14 (2/2) |
| all classes, tail 100, 25% of the base (n≈1489) | +0.13 ± 0.22 (1/2) | -0.02 ± 0.03 (1/2) | +0.41 ± 0.59 (1/2) | +0.07 ± 0.15 (1/2) |
| all classes, tail 100, 50% of the base (n≈2978) | -0.00 ± 0.10 (1/2) | -0.72 ± 1.08 (1/2) | +0.00 ± 0.02 (1/2) | +0.02 ± 0.07 (1/2) |
| all classes, tail 100, 100% of the base (n≈5957) | -0.01 ± 0.05 (1/2) | +0.00 ± 0.00 (0/2) | +0.02 ± 0.20 (1/2) | -0.01 ± 0.02 (1/2) |

## Gain in purity@5

| point | overall | few | medium | many |
|---|---|---|---|---|
| all classes, tail 100, 10% of the base (n≈596) | -0.05 ± 0.06 (0/2) | -0.06 ± 0.09 (0/2) | -0.10 ± 0.03 (0/2) | -0.03 ± 0.06 (1/2) |
| all classes, tail 100, 25% of the base (n≈1489) | -0.03 ± 0.07 (1/2) | +0.21 ± 0.28 (2/2) | +0.28 ± 0.15 (2/2) | -0.11 ± 0.04 (0/2) |
| all classes, tail 100, 50% of the base (n≈2978) | -0.01 ± 0.01 (0/2) | -0.30 ± 0.67 (1/2) | +0.14 ± 0.38 (1/2) | -0.02 ± 0.04 (1/2) |
| all classes, tail 100, 100% of the base (n≈5957) | +0.05 ± 0.03 (2/2) | +0.22 ± 0.08 (2/2) | -0.02 ± 0.55 (1/2) | +0.06 ± 0.07 (2/2) |

## Gain in purity@10

| point | overall | few | medium | many |
|---|---|---|---|---|
| all classes, tail 100, 10% of the base (n≈596) | -0.01 ± 0.00 (0/2) | +0.06 ± 0.00 (2/2) | -0.05 ± 0.01 (0/2) | -0.01 ± 0.01 (0/2) |
| all classes, tail 100, 25% of the base (n≈1489) | +0.00 ± 0.08 (1/2) | +0.13 ± 0.29 (1/2) | +0.30 ± 0.18 (2/2) | -0.07 ± 0.04 (0/2) |
| all classes, tail 100, 50% of the base (n≈2978) | -0.08 ± 0.01 (0/2) | -0.16 ± 0.56 (1/2) | +0.00 ± 0.13 (1/2) | -0.10 ± 0.01 (0/2) |
| all classes, tail 100, 100% of the base (n≈5957) | +0.03 ± 0.09 (1/2) | -0.12 ± 0.18 (1/2) | +0.14 ± 0.43 (1/2) | +0.02 ± 0.03 (1/2) |

## Gain in vote accuracy@1

| point | overall | few | medium | many |
|---|---|---|---|---|
| all classes, tail 100, 10% of the base (n≈596) | +0.13 ± 0.17 (2/2) | +0.00 ± 0.00 (0/2) | -0.09 ± 0.34 (1/2) | +0.20 ± 0.14 (2/2) |
| all classes, tail 100, 25% of the base (n≈1489) | +0.13 ± 0.22 (1/2) | -0.02 ± 0.03 (1/2) | +0.41 ± 0.59 (1/2) | +0.07 ± 0.15 (1/2) |
| all classes, tail 100, 50% of the base (n≈2978) | -0.00 ± 0.10 (1/2) | -0.72 ± 1.08 (1/2) | +0.00 ± 0.02 (1/2) | +0.02 ± 0.07 (1/2) |
| all classes, tail 100, 100% of the base (n≈5957) | -0.01 ± 0.05 (1/2) | +0.00 ± 0.00 (0/2) | +0.02 ± 0.20 (1/2) | -0.01 ± 0.02 (1/2) |

## Gain in vote accuracy@5

| point | overall | few | medium | many |
|---|---|---|---|---|
| all classes, tail 100, 10% of the base (n≈596) | +0.06 ± 0.04 (2/2) | -0.01 ± 0.06 (1/2) | +0.02 ± 0.41 (1/2) | +0.08 ± 0.06 (2/2) |
| all classes, tail 100, 25% of the base (n≈1489) | +0.19 ± 0.05 (2/2) | -0.02 ± 0.03 (0/2) | +0.80 ± 0.49 (2/2) | +0.07 ± 0.05 (2/2) |
| all classes, tail 100, 50% of the base (n≈2978) | +0.03 ± 0.02 (2/2) | +0.28 ± 0.45 (1/2) | +0.04 ± 0.82 (1/2) | +0.02 ± 0.12 (1/2) |
| all classes, tail 100, 100% of the base (n≈5957) | +0.11 ± 0.12 (2/2) | +0.03 ± 0.98 (1/2) | +0.08 ± 0.30 (1/2) | +0.12 ± 0.05 (2/2) |

## Gain in vote accuracy@10

| point | overall | few | medium | many |
|---|---|---|---|---|
| all classes, tail 100, 10% of the base (n≈596) | +0.04 ± 0.05 (1/2) | +0.02 ± 0.02 (1/2) | +0.03 ± 0.40 (1/2) | +0.04 ± 0.18 (1/2) |
| all classes, tail 100, 25% of the base (n≈1489) | +0.01 ± 0.25 (1/2) | +0.02 ± 0.94 (1/2) | +0.25 ± 0.53 (1/2) | -0.04 ± 0.16 (1/2) |
| all classes, tail 100, 50% of the base (n≈2978) | -0.04 ± 0.09 (1/2) | -1.29 ± 1.89 (1/2) | +0.51 ± 0.71 (2/2) | -0.09 ± 0.17 (1/2) |
| all classes, tail 100, 100% of the base (n≈5957) | +0.02 ± 0.06 (1/2) | +0.10 ± 0.12 (2/2) | +0.25 ± 0.33 (2/2) | -0.03 ± 0.00 (0/2) |

## Cost of building the index

| point | hnsw distances | label-aware distances | distances ratio | hnsw seconds | label-aware seconds |
|---|---|---|---|---|---|
| all classes, tail 100, 10% of the base (n≈596) | 1857933 | 1861990 | 1.00 | 0.8 | 0.8 |
| all classes, tail 100, 25% of the base (n≈1489) | 5358690 | 5336313 | 1.00 | 2.9 | 2.9 |
| all classes, tail 100, 50% of the base (n≈2978) | 10005855 | 9855630 | 0.98 | 6.7 | 6.5 |
| all classes, tail 100, 100% of the base (n≈5957) | 21347707 | 20983749 | 0.98 | 15.1 | 14.8 |
