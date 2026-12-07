# Study: classes

How do recall and class based scores change with the number of classes?

- varies: classes
- seeds per point: 10
- gains are the challenger minus the baseline, in percentage points, averaged over the costs both curves cover; each cell is mean ± standard deviation over seeds, with the seeds where the challenger was ahead.
- many comparisons are made here: read the size of the gain and the number of wins before any p-value (see the condition reports).

## Reference: exact search

What exact search gets from these vectors. A score below 1 here comes from the embeddings, not from the index. It is a reference and not a bound: an approximate search can score above it.

| point | queries | purity@1 | purity@5 | purity@10 | vote accuracy@1 | vote accuracy@5 | vote accuracy@10 |
|---|---|---|---|---|---|---|---|
| 10 classes, tail 100 (n≈1242) | 10000 | 0.879 | 0.819 | 0.763 | 0.879 | 0.845 | 0.807 |
| 25 classes, tail 100 (n≈2841) | 25000 | 0.795 | 0.731 | 0.682 | 0.795 | 0.777 | 0.742 |
| 50 classes, tail 100 (n≈5522) | 50000 | 0.757 | 0.689 | 0.637 | 0.757 | 0.746 | 0.716 |
| all classes, tail 100, 100% of the base (n≈10899) | 100000 | 0.677 | 0.603 | 0.553 | 0.677 | 0.664 | 0.635 |

## Gain in recall@1

| point | overall | few | medium | many |
|---|---|---|---|---|
| 10 classes, tail 100 (n≈1242) | +0.11 ± 0.07 (9/10) | +0.14 ± 0.16 (8/10) | +0.06 ± 0.09 (9/10) | +0.11 ± 0.15 (7/10) |
| 25 classes, tail 100 (n≈2841) | +0.06 ± 0.05 (8/10) | +0.11 ± 0.14 (8/10) | +0.06 ± 0.08 (8/10) | -0.01 ± 0.07 (5/10) |
| 50 classes, tail 100 (n≈5522) | +0.05 ± 0.04 (9/10) | +0.13 ± 0.11 (9/10) | +0.02 ± 0.05 (5/10) | -0.00 ± 0.04 (5/10) |
| all classes, tail 100, 100% of the base (n≈10899) | +0.03 ± 0.04 (7/10) | +0.07 ± 0.08 (9/10) | -0.01 ± 0.05 (4/10) | +0.02 ± 0.05 (6/10) |

## Gain in recall@5

| point | overall | few | medium | many |
|---|---|---|---|---|
| 10 classes, tail 100 (n≈1242) | +0.07 ± 0.05 (9/10) | +0.08 ± 0.11 (8/10) | +0.06 ± 0.05 (9/10) | +0.08 ± 0.04 (10/10) |
| 25 classes, tail 100 (n≈2841) | +0.05 ± 0.04 (9/10) | +0.09 ± 0.09 (9/10) | +0.06 ± 0.08 (9/10) | +0.01 ± 0.07 (6/10) |
| 50 classes, tail 100 (n≈5522) | +0.05 ± 0.04 (8/10) | +0.10 ± 0.09 (8/10) | +0.02 ± 0.04 (7/10) | +0.02 ± 0.05 (7/10) |
| all classes, tail 100, 100% of the base (n≈10899) | +0.00 ± 0.03 (4/10) | -0.00 ± 0.03 (3/10) | -0.00 ± 0.02 (4/10) | +0.02 ± 0.04 (5/10) |

## Gain in recall@10

| point | overall | few | medium | many |
|---|---|---|---|---|
| 10 classes, tail 100 (n≈1242) | +0.08 ± 0.07 (9/10) | +0.08 ± 0.10 (8/10) | +0.05 ± 0.06 (8/10) | +0.12 ± 0.08 (9/10) |
| 25 classes, tail 100 (n≈2841) | +0.05 ± 0.05 (8/10) | +0.05 ± 0.08 (6/10) | +0.06 ± 0.06 (8/10) | +0.03 ± 0.07 (7/10) |
| 50 classes, tail 100 (n≈5522) | +0.05 ± 0.04 (8/10) | +0.07 ± 0.07 (7/10) | +0.03 ± 0.04 (8/10) | +0.04 ± 0.05 (8/10) |
| all classes, tail 100, 100% of the base (n≈10899) | -0.01 ± 0.04 (2/10) | -0.04 ± 0.04 (1/10) | -0.01 ± 0.04 (3/10) | +0.01 ± 0.04 (5/10) |

## Gain in purity@1

| point | overall | few | medium | many |
|---|---|---|---|---|
| 10 classes, tail 100 (n≈1242) | +0.04 ± 0.04 (8/10) | +0.09 ± 0.11 (8/10) | +0.01 ± 0.04 (3/10) | +0.01 ± 0.02 (1/10) |
| 25 classes, tail 100 (n≈2841) | +0.04 ± 0.05 (7/10) | +0.09 ± 0.14 (7/10) | +0.02 ± 0.05 (7/10) | -0.00 ± 0.03 (5/10) |
| 50 classes, tail 100 (n≈5522) | +0.03 ± 0.02 (9/10) | +0.09 ± 0.09 (9/10) | -0.01 ± 0.03 (4/10) | +0.01 ± 0.03 (7/10) |
| all classes, tail 100, 100% of the base (n≈10899) | +0.01 ± 0.02 (9/10) | +0.03 ± 0.04 (7/10) | +0.02 ± 0.03 (9/10) | -0.01 ± 0.03 (3/10) |

## Gain in purity@5

| point | overall | few | medium | many |
|---|---|---|---|---|
| 10 classes, tail 100 (n≈1242) | +0.03 ± 0.03 (9/10) | +0.06 ± 0.06 (9/10) | +0.01 ± 0.04 (7/10) | +0.00 ± 0.02 (6/10) |
| 25 classes, tail 100 (n≈2841) | +0.03 ± 0.03 (9/10) | +0.09 ± 0.09 (9/10) | +0.01 ± 0.03 (5/10) | -0.00 ± 0.02 (4/10) |
| 50 classes, tail 100 (n≈5522) | +0.03 ± 0.02 (10/10) | +0.08 ± 0.06 (10/10) | +0.02 ± 0.02 (8/10) | -0.01 ± 0.01 (4/10) |
| all classes, tail 100, 100% of the base (n≈10899) | +0.01 ± 0.01 (9/10) | +0.04 ± 0.03 (8/10) | +0.02 ± 0.02 (6/10) | -0.01 ± 0.02 (4/10) |

## Gain in purity@10

| point | overall | few | medium | many |
|---|---|---|---|---|
| 10 classes, tail 100 (n≈1242) | +0.03 ± 0.02 (9/10) | +0.05 ± 0.05 (9/10) | +0.01 ± 0.04 (7/10) | +0.00 ± 0.02 (7/10) |
| 25 classes, tail 100 (n≈2841) | +0.03 ± 0.02 (10/10) | +0.07 ± 0.07 (9/10) | +0.02 ± 0.03 (7/10) | +0.00 ± 0.02 (4/10) |
| 50 classes, tail 100 (n≈5522) | +0.03 ± 0.02 (10/10) | +0.06 ± 0.05 (10/10) | +0.02 ± 0.01 (9/10) | -0.00 ± 0.01 (5/10) |
| all classes, tail 100, 100% of the base (n≈10899) | +0.02 ± 0.01 (9/10) | +0.04 ± 0.02 (9/10) | +0.02 ± 0.03 (9/10) | -0.01 ± 0.02 (1/10) |

## Gain in vote accuracy@1

| point | overall | few | medium | many |
|---|---|---|---|---|
| 10 classes, tail 100 (n≈1242) | +0.04 ± 0.04 (8/10) | +0.09 ± 0.11 (8/10) | +0.01 ± 0.04 (3/10) | +0.01 ± 0.02 (1/10) |
| 25 classes, tail 100 (n≈2841) | +0.04 ± 0.05 (7/10) | +0.09 ± 0.14 (7/10) | +0.02 ± 0.05 (7/10) | -0.00 ± 0.03 (5/10) |
| 50 classes, tail 100 (n≈5522) | +0.03 ± 0.02 (9/10) | +0.09 ± 0.09 (9/10) | -0.01 ± 0.03 (4/10) | +0.01 ± 0.03 (7/10) |
| all classes, tail 100, 100% of the base (n≈10899) | +0.01 ± 0.02 (9/10) | +0.03 ± 0.04 (7/10) | +0.02 ± 0.03 (9/10) | -0.01 ± 0.03 (3/10) |

## Gain in vote accuracy@5

| point | overall | few | medium | many |
|---|---|---|---|---|
| 10 classes, tail 100 (n≈1242) | +0.04 ± 0.04 (8/10) | +0.09 ± 0.09 (9/10) | -0.00 ± 0.05 (6/10) | +0.02 ± 0.03 (5/10) |
| 25 classes, tail 100 (n≈2841) | +0.04 ± 0.04 (8/10) | +0.10 ± 0.09 (9/10) | +0.03 ± 0.06 (7/10) | -0.01 ± 0.03 (2/10) |
| 50 classes, tail 100 (n≈5522) | +0.05 ± 0.03 (9/10) | +0.11 ± 0.08 (9/10) | +0.01 ± 0.04 (5/10) | +0.01 ± 0.03 (4/10) |
| all classes, tail 100, 100% of the base (n≈10899) | +0.02 ± 0.02 (7/10) | +0.04 ± 0.05 (7/10) | +0.03 ± 0.03 (8/10) | -0.01 ± 0.03 (3/10) |

## Gain in vote accuracy@10

| point | overall | few | medium | many |
|---|---|---|---|---|
| 10 classes, tail 100 (n≈1242) | +0.04 ± 0.05 (7/10) | +0.07 ± 0.09 (8/10) | +0.03 ± 0.06 (7/10) | -0.00 ± 0.04 (4/10) |
| 25 classes, tail 100 (n≈2841) | +0.04 ± 0.03 (9/10) | +0.08 ± 0.11 (8/10) | +0.04 ± 0.09 (8/10) | +0.01 ± 0.03 (4/10) |
| 50 classes, tail 100 (n≈5522) | +0.02 ± 0.03 (9/10) | +0.06 ± 0.10 (7/10) | +0.00 ± 0.04 (4/10) | -0.00 ± 0.04 (4/10) |
| all classes, tail 100, 100% of the base (n≈10899) | +0.03 ± 0.02 (9/10) | +0.05 ± 0.04 (9/10) | +0.05 ± 0.04 (8/10) | -0.01 ± 0.04 (4/10) |

## Cost of building the index

| point | hnsw distances | label-aware distances | distances ratio | hnsw seconds | label-aware seconds |
|---|---|---|---|---|---|
| 10 classes, tail 100 (n≈1242) | 4154095 | 4143716 | 1.00 | 2.6 | 2.6 |
| 25 classes, tail 100 (n≈2841) | 12549607 | 12476822 | 0.99 | 8.4 | 8.4 |
| 50 classes, tail 100 (n≈5522) | 28890119 | 28634212 | 0.99 | 20.9 | 20.7 |
| all classes, tail 100, 100% of the base (n≈10899) | 62522584 | 61969633 | 0.99 | 47.0 | 46.5 |
