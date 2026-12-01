# synthetic (default), ratio 1000

Seeds: 0, 1, 2, 3, 4. Base: 26694 vectors. Queries per seed: 2949.

## Curves (pooled over seeds)

**hnsw**

| candidates | distances/query | nodes visited | hops | overall | few | medium | many |
|---|---|---|---|---|---|---|---|
| 10 | 342.4 | 342.4 | 19.8 | 0.691 | 0.492 (n=185) | 0.585 (n=590) | 0.698 (n=13970) |
| 20 | 511.7 | 511.7 | 29.1 | 0.835 | 0.671 (n=185) | 0.745 (n=590) | 0.841 (n=13970) |
| 40 | 815.4 | 815.4 | 48.2 | 0.933 | 0.839 (n=185) | 0.873 (n=590) | 0.937 (n=13970) |
| 80 | 1352.7 | 1352.7 | 87.5 | 0.980 | 0.941 (n=185) | 0.957 (n=590) | 0.982 (n=13970) |
| 160 | 2266.0 | 2266.0 | 167.1 | 0.997 | 0.988 (n=185) | 0.993 (n=590) | 0.997 (n=13970) |
| 320 | 3786.9 | 3786.9 | 326.9 | 1.000 | 0.999 (n=185) | 0.999 (n=590) | 1.000 (n=13970) |

**label-aware**

| candidates | distances/query | nodes visited | hops | overall | few | medium | many |
|---|---|---|---|---|---|---|---|
| 10 | 347.5 | 347.5 | 18.4 | 0.690 | 0.505 (n=185) | 0.586 (n=590) | 0.697 (n=13970) |
| 20 | 517.1 | 517.1 | 27.8 | 0.835 | 0.690 (n=185) | 0.748 (n=590) | 0.841 (n=13970) |
| 40 | 820.2 | 820.2 | 46.8 | 0.933 | 0.851 (n=185) | 0.877 (n=590) | 0.937 (n=13970) |
| 80 | 1357.0 | 1357.0 | 86.1 | 0.980 | 0.941 (n=185) | 0.958 (n=590) | 0.982 (n=13970) |
| 160 | 2269.6 | 2269.6 | 165.7 | 0.997 | 0.988 (n=185) | 0.993 (n=590) | 0.997 (n=13970) |
| 320 | 3789.9 | 3789.9 | 325.4 | 1.000 | 0.999 (n=185) | 0.999 (n=590) | 1.000 (n=13970) |

## Build cost (mean over seeds)

| algorithm | build distances | vs first | build seconds |
|---|---|---|---|
| hnsw | 124535670 | +0.0% | 69.22 |
| label-aware | 124229892 | -0.2% | 69.20 |

## Recall at equal cost (pooled over seeds)

| recall of | distances/query | hnsw | label-aware | gain (pp) |
|---|---|---|---|---|
| overall | 347.5 | 0.695 | 0.690 | -0.5 |
| overall | 488.8 | 0.816 | 0.811 | -0.5 |
| overall | 687.5 | 0.892 | 0.891 | -0.1 |
| overall | 967.1 | 0.946 | 0.946 | -0.0 |
| overall | 1360.5 | 0.981 | 0.980 | -0.0 |
| overall | 1913.7 | 0.990 | 0.990 | -0.0 |
| overall | 2692.0 | 0.997 | 0.997 | -0.0 |
| overall | 3786.9 | 1.000 | 1.000 | -0.0 |
| few | 347.5 | 0.497 | 0.505 | +0.8 |
| few | 488.8 | 0.647 | 0.659 | +1.2 |
| few | 687.5 | 0.769 | 0.781 | +1.2 |
| few | 967.1 | 0.868 | 0.876 | +0.8 |
| few | 1360.5 | 0.941 | 0.941 | -0.1 |
| few | 1913.7 | 0.970 | 0.970 | -0.0 |
| few | 2692.0 | 0.991 | 0.991 | +0.0 |
| few | 3786.9 | 0.999 | 0.999 | -0.0 |
| medium | 347.5 | 0.590 | 0.586 | -0.4 |
| medium | 488.8 | 0.724 | 0.721 | -0.3 |
| medium | 687.5 | 0.820 | 0.821 | +0.1 |
| medium | 967.1 | 0.897 | 0.900 | +0.3 |
| medium | 1360.5 | 0.958 | 0.959 | +0.1 |
| medium | 1913.7 | 0.979 | 0.979 | +0.0 |
| medium | 2692.0 | 0.994 | 0.994 | -0.0 |
| medium | 3786.9 | 0.999 | 0.999 | -0.0 |
| many | 347.5 | 0.702 | 0.697 | -0.5 |
| many | 488.8 | 0.822 | 0.817 | -0.5 |
| many | 687.5 | 0.896 | 0.895 | -0.2 |
| many | 967.1 | 0.949 | 0.949 | -0.0 |
| many | 1360.5 | 0.982 | 0.982 | -0.0 |
| many | 1913.7 | 0.991 | 0.991 | -0.0 |
| many | 2692.0 | 0.998 | 0.998 | -0.0 |
| many | 3786.9 | 1.000 | 1.000 | -0.0 |

## Gain per seed

Mean recall difference over the shared cost range, in percentage points.

- overall: mean -0.14 pp, std 0.06, positive in 0/5 seeds, Wilcoxon p=0.0625
- few: mean +0.48 pp, std 0.15, positive in 5/5 seeds, Wilcoxon p=0.0625
- medium: mean -0.02 pp, std 0.23, positive in 2/5 seeds, Wilcoxon p=1.0000
- many: mean -0.15 pp, std 0.07, positive in 0/5 seeds, Wilcoxon p=0.0625

## Extra distances to reach a recall

- recall 0.9 (overall): +0.5%
- recall 0.95 (overall): +0.1%
- recall 0.9 (few): -2.0%
- recall 0.95 (few): +0.7%
- recall 0.9 (medium): -1.6%
- recall 0.95 (medium): -0.4%
- recall 0.9 (many): +0.7%
- recall 0.95 (many): +0.4%
