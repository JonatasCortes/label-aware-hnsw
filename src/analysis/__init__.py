"""Analysis: metrics, statistics, figures and reports, computed from stored results only.

``plot.py`` uses ``run_analyses`` and ``list_analyses``. The analysis reads
the plan the execution wrote, the stored jobs (through
``execution.storage``) and the dataset labels; it never builds an index.
"""

from src.analysis.analyses import Analysis, AnalysisStatus, Settings, all_analyses, list_analyses, run_analyses

__all__ = ["Analysis", "AnalysisStatus", "Settings", "all_analyses", "list_analyses", "run_analyses"]
