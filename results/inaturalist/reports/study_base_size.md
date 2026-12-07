# Study: base_size

How do the scores change with the size of the base when the number of classes is fixed?

- varies: base_size
- seeds per point: 10
- gains are the challenger minus the baseline, in percentage points, averaged over the costs both curves cover; each cell is mean ± standard deviation over seeds, with the seeds where the challenger was ahead.
- many comparisons are made here: read the size of the gain and the number of wins before any p-value (see the condition reports).

## Reference: exact search

What exact search gets from these vectors. A score below 1 here comes from the embeddings, not from the index. It is a reference and not a bound: an approximate search can score above it.

| point | queries | purity@1 | purity@5 | purity@10 | vote accuracy@1 | vote accuracy@5 | vote accuracy@10 |
|---|---|---|---|---|---|---|---|
| 1000 classes, 10% of the base (n≈5449) | 26502 | 0.561 | 0.312 | 0.211 | 0.561 | 0.460 | 0.341 |
| 1000 classes, 25% of the base (n≈13623) | 29718 | 0.644 | 0.443 | 0.320 | 0.644 | 0.583 | 0.495 |
| 1000 classes, 50% of the base (n≈27246) | 29985 | 0.714 | 0.567 | 0.450 | 0.714 | 0.685 | 0.630 |
| 1000 classes, 100% of the base (n≈54492) | 30000 | 0.767 | 0.663 | 0.577 | 0.767 | 0.753 | 0.721 |

## Gain in recall@1

| point | overall | few | medium | many |
|---|---|---|---|---|
| 1000 classes, 10% of the base (n≈5449) | +0.00 ± 0.03 (6/10) | +0.06 ± 0.07 (7/10) | -0.03 ± 0.06 (3/10) | -0.01 ± 0.04 (4/10) |
| 1000 classes, 25% of the base (n≈13623) | -0.04 ± 0.05 (1/10) | +0.01 ± 0.06 (5/10) | -0.11 ± 0.16 (2/10) | -0.01 ± 0.08 (5/10) |
| 1000 classes, 50% of the base (n≈27246) | +0.00 ± 0.04 (5/10) | +0.02 ± 0.05 (7/10) | -0.00 ± 0.06 (6/10) | -0.02 ± 0.06 (4/10) |
| 1000 classes, 100% of the base (n≈54492) | +0.01 ± 0.04 (7/10) | +0.03 ± 0.11 (5/10) | -0.00 ± 0.15 (6/10) | +0.01 ± 0.07 (5/10) |

## Gain in recall@5

| point | overall | few | medium | many |
|---|---|---|---|---|
| 1000 classes, 10% of the base (n≈5449) | -0.03 ± 0.02 (1/10) | -0.02 ± 0.04 (4/10) | -0.05 ± 0.03 (0/10) | -0.01 ± 0.04 (3/10) |
| 1000 classes, 25% of the base (n≈13623) | -0.06 ± 0.05 (2/10) | -0.08 ± 0.06 (0/10) | -0.06 ± 0.07 (2/10) | -0.04 ± 0.06 (3/10) |
| 1000 classes, 50% of the base (n≈27246) | -0.03 ± 0.02 (1/10) | -0.04 ± 0.05 (2/10) | -0.01 ± 0.04 (4/10) | -0.05 ± 0.04 (1/10) |
| 1000 classes, 100% of the base (n≈54492) | +0.02 ± 0.04 (8/10) | +0.01 ± 0.06 (7/10) | +0.05 ± 0.05 (9/10) | +0.01 ± 0.06 (6/10) |

## Gain in recall@10

| point | overall | few | medium | many |
|---|---|---|---|---|
| 1000 classes, 10% of the base (n≈5449) | -0.07 ± 0.02 (0/10) | -0.08 ± 0.03 (0/10) | -0.09 ± 0.02 (0/10) | -0.05 ± 0.04 (1/10) |
| 1000 classes, 25% of the base (n≈13623) | -0.12 ± 0.08 (2/10) | -0.14 ± 0.09 (2/10) | -0.12 ± 0.10 (2/10) | -0.08 ± 0.06 (1/10) |
| 1000 classes, 50% of the base (n≈27246) | -0.08 ± 0.03 (0/10) | -0.10 ± 0.05 (0/10) | -0.05 ± 0.04 (1/10) | -0.07 ± 0.03 (0/10) |
| 1000 classes, 100% of the base (n≈54492) | +0.00 ± 0.03 (6/10) | -0.02 ± 0.06 (4/10) | +0.03 ± 0.04 (7/10) | +0.01 ± 0.04 (7/10) |

## Gain in purity@1

| point | overall | few | medium | many |
|---|---|---|---|---|
| 1000 classes, 10% of the base (n≈5449) | +0.00 ± 0.02 (4/10) | +0.04 ± 0.05 (8/10) | -0.03 ± 0.03 (0/10) | -0.01 ± 0.03 (2/10) |
| 1000 classes, 25% of the base (n≈13623) | +0.00 ± 0.02 (6/10) | +0.03 ± 0.04 (8/10) | -0.02 ± 0.03 (2/10) | -0.00 ± 0.04 (5/10) |
| 1000 classes, 50% of the base (n≈27246) | +0.02 ± 0.03 (8/10) | +0.04 ± 0.04 (9/10) | +0.01 ± 0.05 (5/10) | +0.01 ± 0.03 (7/10) |
| 1000 classes, 100% of the base (n≈54492) | +0.03 ± 0.05 (8/10) | +0.03 ± 0.06 (6/10) | +0.03 ± 0.07 (7/10) | +0.03 ± 0.08 (5/10) |

## Gain in purity@5

| point | overall | few | medium | many |
|---|---|---|---|---|
| 1000 classes, 10% of the base (n≈5449) | +0.00 ± 0.01 (7/10) | +0.01 ± 0.01 (7/10) | +0.00 ± 0.01 (6/10) | -0.00 ± 0.02 (5/10) |
| 1000 classes, 25% of the base (n≈13623) | +0.00 ± 0.01 (6/10) | +0.01 ± 0.02 (8/10) | +0.00 ± 0.01 (6/10) | -0.00 ± 0.02 (4/10) |
| 1000 classes, 50% of the base (n≈27246) | +0.01 ± 0.02 (9/10) | +0.02 ± 0.02 (7/10) | +0.00 ± 0.04 (4/10) | +0.02 ± 0.03 (7/10) |
| 1000 classes, 100% of the base (n≈54492) | +0.03 ± 0.03 (8/10) | +0.03 ± 0.03 (8/10) | +0.03 ± 0.05 (7/10) | +0.02 ± 0.05 (6/10) |

## Gain in purity@10

| point | overall | few | medium | many |
|---|---|---|---|---|
| 1000 classes, 10% of the base (n≈5449) | +0.00 ± 0.00 (8/10) | +0.01 ± 0.01 (8/10) | -0.00 ± 0.01 (7/10) | +0.00 ± 0.01 (6/10) |
| 1000 classes, 25% of the base (n≈13623) | +0.00 ± 0.01 (7/10) | +0.01 ± 0.01 (7/10) | +0.00 ± 0.01 (6/10) | +0.00 ± 0.02 (6/10) |
| 1000 classes, 50% of the base (n≈27246) | +0.02 ± 0.01 (9/10) | +0.02 ± 0.01 (10/10) | +0.01 ± 0.03 (7/10) | +0.02 ± 0.02 (8/10) |
| 1000 classes, 100% of the base (n≈54492) | +0.02 ± 0.02 (9/10) | +0.03 ± 0.03 (10/10) | +0.03 ± 0.05 (9/10) | +0.01 ± 0.04 (6/10) |

## Gain in vote accuracy@1

| point | overall | few | medium | many |
|---|---|---|---|---|
| 1000 classes, 10% of the base (n≈5449) | +0.00 ± 0.02 (4/10) | +0.04 ± 0.05 (8/10) | -0.03 ± 0.03 (0/10) | -0.01 ± 0.03 (2/10) |
| 1000 classes, 25% of the base (n≈13623) | +0.00 ± 0.02 (6/10) | +0.03 ± 0.04 (8/10) | -0.02 ± 0.03 (2/10) | -0.00 ± 0.04 (5/10) |
| 1000 classes, 50% of the base (n≈27246) | +0.02 ± 0.03 (8/10) | +0.04 ± 0.04 (9/10) | +0.01 ± 0.05 (5/10) | +0.01 ± 0.03 (7/10) |
| 1000 classes, 100% of the base (n≈54492) | +0.03 ± 0.05 (8/10) | +0.03 ± 0.06 (6/10) | +0.03 ± 0.07 (7/10) | +0.03 ± 0.08 (5/10) |

## Gain in vote accuracy@5

| point | overall | few | medium | many |
|---|---|---|---|---|
| 1000 classes, 10% of the base (n≈5449) | -0.00 ± 0.02 (5/10) | +0.01 ± 0.05 (7/10) | +0.01 ± 0.05 (7/10) | -0.02 ± 0.07 (3/10) |
| 1000 classes, 25% of the base (n≈13623) | -0.01 ± 0.02 (3/10) | +0.01 ± 0.05 (5/10) | -0.01 ± 0.04 (4/10) | -0.02 ± 0.04 (1/10) |
| 1000 classes, 50% of the base (n≈27246) | +0.02 ± 0.03 (7/10) | +0.03 ± 0.05 (8/10) | +0.00 ± 0.04 (6/10) | +0.01 ± 0.06 (7/10) |
| 1000 classes, 100% of the base (n≈54492) | +0.03 ± 0.03 (8/10) | +0.04 ± 0.05 (9/10) | +0.02 ± 0.06 (5/10) | +0.03 ± 0.06 (7/10) |

## Gain in vote accuracy@10

| point | overall | few | medium | many |
|---|---|---|---|---|
| 1000 classes, 10% of the base (n≈5449) | -0.01 ± 0.03 (2/10) | +0.01 ± 0.04 (4/10) | -0.05 ± 0.04 (0/10) | +0.00 ± 0.08 (5/10) |
| 1000 classes, 25% of the base (n≈13623) | +0.00 ± 0.03 (6/10) | -0.01 ± 0.04 (5/10) | +0.01 ± 0.05 (5/10) | -0.00 ± 0.05 (5/10) |
| 1000 classes, 50% of the base (n≈27246) | +0.02 ± 0.03 (7/10) | +0.03 ± 0.07 (6/10) | -0.01 ± 0.05 (3/10) | +0.04 ± 0.06 (8/10) |
| 1000 classes, 100% of the base (n≈54492) | +0.03 ± 0.04 (7/10) | +0.04 ± 0.08 (7/10) | +0.03 ± 0.06 (7/10) | +0.01 ± 0.06 (8/10) |

## Cost of building the index

| point | hnsw distances | label-aware distances | distances ratio | hnsw seconds | label-aware seconds |
|---|---|---|---|---|---|
| 1000 classes, 10% of the base (n≈5449) | 28995570 | 30598454 | 1.06 | 19.9 | 21.1 |
| 1000 classes, 25% of the base (n≈13623) | 82489574 | 85036201 | 1.03 | 59.9 | 62.0 |
| 1000 classes, 50% of the base (n≈27246) | 170703713 | 173468532 | 1.02 | 128.5 | 131.2 |
| 1000 classes, 100% of the base (n≈54492) | 341777971 | 344892724 | 1.01 | 265.3 | 269.1 |
