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
| all classes, tail 100, 10% of the base (n≈1090) | 88700 | 0.583 | 0.448 | 0.370 | 0.583 | 0.530 | 0.470 |
| all classes, tail 100, 25% of the base (n≈2725) | 97900 | 0.606 | 0.500 | 0.436 | 0.606 | 0.570 | 0.521 |
| all classes, tail 100, 50% of the base (n≈5450) | 100000 | 0.638 | 0.548 | 0.492 | 0.638 | 0.616 | 0.575 |
| all classes, tail 100, 100% of the base (n≈10899) | 100000 | 0.677 | 0.603 | 0.553 | 0.677 | 0.664 | 0.635 |

## Gain in recall@1

| point | overall | few | medium | many |
|---|---|---|---|---|
| all classes, tail 100, 10% of the base (n≈1090) | +0.03 ± 0.04 (8/10) | +0.10 ± 0.12 (8/10) | -0.03 ± 0.03 (2/10) | +0.00 ± 0.04 (5/10) |
| all classes, tail 100, 25% of the base (n≈2725) | +0.05 ± 0.03 (10/10) | +0.12 ± 0.06 (10/10) | +0.04 ± 0.05 (7/10) | +0.00 ± 0.02 (5/10) |
| all classes, tail 100, 50% of the base (n≈5450) | +0.03 ± 0.06 (7/10) | +0.05 ± 0.10 (8/10) | +0.03 ± 0.06 (7/10) | +0.00 ± 0.04 (4/10) |
| all classes, tail 100, 100% of the base (n≈10899) | +0.03 ± 0.04 (7/10) | +0.07 ± 0.08 (9/10) | -0.01 ± 0.05 (4/10) | +0.02 ± 0.05 (6/10) |

## Gain in recall@5

| point | overall | few | medium | many |
|---|---|---|---|---|
| all classes, tail 100, 10% of the base (n≈1090) | -0.02 ± 0.01 (0/10) | -0.02 ± 0.02 (1/10) | -0.03 ± 0.03 (0/10) | -0.01 ± 0.02 (2/10) |
| all classes, tail 100, 25% of the base (n≈2725) | +0.05 ± 0.02 (10/10) | +0.07 ± 0.05 (9/10) | +0.04 ± 0.03 (9/10) | +0.03 ± 0.02 (9/10) |
| all classes, tail 100, 50% of the base (n≈5450) | +0.03 ± 0.07 (6/10) | +0.05 ± 0.10 (6/10) | +0.02 ± 0.07 (5/10) | +0.02 ± 0.06 (5/10) |
| all classes, tail 100, 100% of the base (n≈10899) | +0.00 ± 0.03 (4/10) | -0.00 ± 0.03 (3/10) | -0.00 ± 0.02 (4/10) | +0.02 ± 0.04 (5/10) |

## Gain in recall@10

| point | overall | few | medium | many |
|---|---|---|---|---|
| all classes, tail 100, 10% of the base (n≈1090) | -0.06 ± 0.03 (0/10) | -0.09 ± 0.06 (1/10) | -0.07 ± 0.04 (0/10) | -0.02 ± 0.02 (1/10) |
| all classes, tail 100, 25% of the base (n≈2725) | +0.05 ± 0.02 (10/10) | +0.07 ± 0.03 (10/10) | +0.05 ± 0.03 (10/10) | +0.05 ± 0.02 (10/10) |
| all classes, tail 100, 50% of the base (n≈5450) | +0.04 ± 0.09 (6/10) | +0.04 ± 0.12 (6/10) | +0.04 ± 0.09 (6/10) | +0.04 ± 0.07 (6/10) |
| all classes, tail 100, 100% of the base (n≈10899) | -0.01 ± 0.04 (2/10) | -0.04 ± 0.04 (1/10) | -0.01 ± 0.04 (3/10) | +0.01 ± 0.04 (5/10) |

## Gain in purity@1

| point | overall | few | medium | many |
|---|---|---|---|---|
| all classes, tail 100, 10% of the base (n≈1090) | +0.03 ± 0.05 (9/10) | +0.10 ± 0.12 (8/10) | -0.00 ± 0.02 (4/10) | -0.01 ± 0.02 (4/10) |
| all classes, tail 100, 25% of the base (n≈2725) | +0.04 ± 0.03 (9/10) | +0.10 ± 0.06 (9/10) | +0.02 ± 0.03 (8/10) | -0.00 ± 0.03 (6/10) |
| all classes, tail 100, 50% of the base (n≈5450) | +0.01 ± 0.02 (8/10) | +0.04 ± 0.03 (9/10) | +0.01 ± 0.02 (6/10) | -0.01 ± 0.03 (4/10) |
| all classes, tail 100, 100% of the base (n≈10899) | +0.01 ± 0.02 (9/10) | +0.03 ± 0.04 (7/10) | +0.02 ± 0.03 (9/10) | -0.01 ± 0.03 (3/10) |

## Gain in purity@5

| point | overall | few | medium | many |
|---|---|---|---|---|
| all classes, tail 100, 10% of the base (n≈1090) | +0.02 ± 0.01 (10/10) | +0.05 ± 0.03 (10/10) | +0.01 ± 0.01 (7/10) | +0.00 ± 0.01 (3/10) |
| all classes, tail 100, 25% of the base (n≈2725) | +0.02 ± 0.01 (10/10) | +0.05 ± 0.02 (10/10) | +0.02 ± 0.02 (8/10) | -0.00 ± 0.01 (4/10) |
| all classes, tail 100, 50% of the base (n≈5450) | +0.01 ± 0.01 (9/10) | +0.04 ± 0.02 (9/10) | +0.01 ± 0.02 (7/10) | -0.01 ± 0.02 (4/10) |
| all classes, tail 100, 100% of the base (n≈10899) | +0.01 ± 0.01 (9/10) | +0.04 ± 0.03 (8/10) | +0.02 ± 0.02 (6/10) | -0.01 ± 0.02 (4/10) |

## Gain in purity@10

| point | overall | few | medium | many |
|---|---|---|---|---|
| all classes, tail 100, 10% of the base (n≈1090) | +0.01 ± 0.01 (10/10) | +0.03 ± 0.02 (10/10) | +0.01 ± 0.01 (8/10) | +0.00 ± 0.01 (6/10) |
| all classes, tail 100, 25% of the base (n≈2725) | +0.01 ± 0.01 (10/10) | +0.03 ± 0.01 (10/10) | +0.02 ± 0.02 (8/10) | -0.01 ± 0.01 (4/10) |
| all classes, tail 100, 50% of the base (n≈5450) | +0.02 ± 0.01 (10/10) | +0.03 ± 0.02 (9/10) | +0.02 ± 0.02 (7/10) | -0.00 ± 0.02 (5/10) |
| all classes, tail 100, 100% of the base (n≈10899) | +0.02 ± 0.01 (9/10) | +0.04 ± 0.02 (9/10) | +0.02 ± 0.03 (9/10) | -0.01 ± 0.02 (1/10) |

## Gain in vote accuracy@1

| point | overall | few | medium | many |
|---|---|---|---|---|
| all classes, tail 100, 10% of the base (n≈1090) | +0.03 ± 0.05 (9/10) | +0.10 ± 0.12 (8/10) | -0.00 ± 0.02 (4/10) | -0.01 ± 0.02 (4/10) |
| all classes, tail 100, 25% of the base (n≈2725) | +0.04 ± 0.03 (9/10) | +0.10 ± 0.06 (9/10) | +0.02 ± 0.03 (8/10) | -0.00 ± 0.03 (6/10) |
| all classes, tail 100, 50% of the base (n≈5450) | +0.01 ± 0.02 (8/10) | +0.04 ± 0.03 (9/10) | +0.01 ± 0.02 (6/10) | -0.01 ± 0.03 (4/10) |
| all classes, tail 100, 100% of the base (n≈10899) | +0.01 ± 0.02 (9/10) | +0.03 ± 0.04 (7/10) | +0.02 ± 0.03 (9/10) | -0.01 ± 0.03 (3/10) |

## Gain in vote accuracy@5

| point | overall | few | medium | many |
|---|---|---|---|---|
| all classes, tail 100, 10% of the base (n≈1090) | +0.02 ± 0.02 (8/10) | +0.05 ± 0.05 (9/10) | +0.00 ± 0.04 (4/10) | -0.01 ± 0.03 (4/10) |
| all classes, tail 100, 25% of the base (n≈2725) | +0.03 ± 0.02 (10/10) | +0.05 ± 0.05 (7/10) | +0.03 ± 0.05 (8/10) | +0.01 ± 0.04 (7/10) |
| all classes, tail 100, 50% of the base (n≈5450) | +0.02 ± 0.02 (8/10) | +0.04 ± 0.03 (10/10) | +0.01 ± 0.04 (7/10) | -0.00 ± 0.03 (7/10) |
| all classes, tail 100, 100% of the base (n≈10899) | +0.02 ± 0.02 (7/10) | +0.04 ± 0.05 (7/10) | +0.03 ± 0.03 (8/10) | -0.01 ± 0.03 (3/10) |

## Gain in vote accuracy@10

| point | overall | few | medium | many |
|---|---|---|---|---|
| all classes, tail 100, 10% of the base (n≈1090) | +0.00 ± 0.03 (7/10) | +0.00 ± 0.04 (7/10) | -0.00 ± 0.04 (5/10) | +0.01 ± 0.03 (5/10) |
| all classes, tail 100, 25% of the base (n≈2725) | +0.02 ± 0.03 (7/10) | +0.02 ± 0.03 (6/10) | +0.03 ± 0.05 (7/10) | +0.01 ± 0.03 (7/10) |
| all classes, tail 100, 50% of the base (n≈5450) | +0.02 ± 0.03 (9/10) | +0.05 ± 0.03 (10/10) | +0.03 ± 0.05 (8/10) | -0.01 ± 0.03 (4/10) |
| all classes, tail 100, 100% of the base (n≈10899) | +0.03 ± 0.02 (9/10) | +0.05 ± 0.04 (9/10) | +0.05 ± 0.04 (8/10) | -0.01 ± 0.04 (4/10) |

## Cost of building the index

| point | hnsw distances | label-aware distances | distances ratio | hnsw seconds | label-aware seconds |
|---|---|---|---|---|---|
| all classes, tail 100, 10% of the base (n≈1090) | 3781438 | 3799879 | 1.00 | 2.3 | 2.3 |
| all classes, tail 100, 25% of the base (n≈2725) | 12367110 | 12296577 | 0.99 | 8.5 | 8.5 |
| all classes, tail 100, 50% of the base (n≈5450) | 28573033 | 28165696 | 0.99 | 20.6 | 20.2 |
| all classes, tail 100, 100% of the base (n≈10899) | 62522584 | 61969633 | 0.99 | 47.0 | 46.5 |
