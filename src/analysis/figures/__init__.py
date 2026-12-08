"""Figures F1-F12 of PLANNING.md §8, grouped by what they draw from.

- ``mechanism``: layers and the layer-0 graph (F1, F2, F3, F5);
- ``search``: entry node and quality curves (F4, F6, F9);
- ``effects``: paired effects of ``alpha`` against ``alpha = 0`` (F7, F8, F10, F11, F12).

Importing this package registers every figure as an analysis.
"""

from src.analysis.figures import effects, mechanism, search

__all__ = ["effects", "mechanism", "search"]
