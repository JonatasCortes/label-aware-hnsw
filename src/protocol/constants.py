"""Every number the experimental plan fixes in advance, and the versions that enter job identity.

Values come from PLANNING.md (section in brackets). They are shared by every
experiment, by the execution (what to run and store) and by the analysis
(how to aggregate and judge), so each number is written exactly once.
"""

# Versions. Increase one when a change alters stored outputs: every job whose
# identity includes it becomes stale and runs again.
PROTOCOL_VERSION = 1
CORE_VERSION = 1

# Index [5.3]. The metric is the value of ``src.core.Metric``.
METRIC = "cosine"
DEFAULT_MAX_NEIGHBORS = 16
CONSTRUCTION_CANDIDATES = 200
BOTTOM_LAYER_FACTOR = 2

# Searches [5.3, 5.6]. ``ef < k`` is impossible, so k = 10 uses ef >= 10 only.
EF_GRID = (1, 2, 3, 4, 6, 8, 10, 12, 16, 24, 32, 48, 64, 128, 256)
PREFIX_EF_GRID = (1, 2, 4, 10, 16, 32)
KS = (1, 10)
MAX_RETURNED = 10

# Base size shared by every ratio of the matched long tail (CIFAR-100-LT, synthetic) [5.2].
MATCHED_BASE_SIZE = 10_899

# Exact answers stored per condition [6.2] and entry-rank sample [7.2].
EXACT_NEIGHBORS = 100
CLASS_EXACT_NEIGHBORS = 10
ENTRY_RANK_SAMPLE = 1_000

# Aggregation [7.4]. Classes are grouped by base size; the last range is open.
SIZE_RANGES = ((2, 3), (4, 7), (8, 15), (16, 31), (32, 63), (64, 127), (128, 255), (256, None))
FADED_BELOW_QUERIES = 30
BETAS = (-1.0, -0.5, 0.0, 0.5, 1.0)
RECALL_TOLERANCE = 1e-6

# Cost [7.5]: reference ef for matched-cost comparisons, per k.
REFERENCE_EF = {1: (1, 2, 4), 10: (10, 16, 32)}
CONFIRMATORY_K = 10
# Confirmatory point moved from ef = 10 to 16 after the pilot (PLANNING.md §11, item 8): at ef = 10
# the cost of alpha = 0 fell below the cheapest point of the alpha = 1 curve, leaving C3 undefined.
CONFIRMATORY_EF = 16
TARGET_RECALLS = (0.90, 0.95, 0.99)

# Mechanism [7.1]: elasticity is fitted on classes at least this large.
ELASTICITY_MIN_CLASS_SIZE = 32

# Judgement [9.3-9.5]: family level, recall margin (fraction, 0.5 points) and cost margin.
FAMILY_LEVEL = 0.05
RECALL_MARGIN = 0.005
COST_MARGIN = 0.03

# Hypotheses an experiment may address [4]; C1-C4 are the confirmatory family.
HYPOTHESES = frozenset({"M1", "M2", "M3", "M4", "M5", "M6",
                        "E0", "E1", "E2", "E3", "E4", "E5",
                        "C1", "C2", "C3", "C4"})
CONFIRMATORY = ("C1", "C2", "C3", "C4")
