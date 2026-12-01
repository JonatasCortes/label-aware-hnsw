"""Visual identity and SVG building blocks shared by every chart.

Pure Python, no matplotlib. Each helper returns an SVG string, so charts are
built by concatenation. Hover effects use only CSS and ``<title>``: they work
when the file is opened in a browser (GitHub shows README images as static).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from html import escape
from pathlib import Path

from src.core.types import ClassGroup
from src.evaluation.comparison import Selection

# ---------------------------------------------------------------- palette
BASELINE = "#2F6FDE"      # HNSW clássico
CHALLENGER = "#F26B3A"    # versão com rótulos
INK = "#1F2430"           # texto principal
MUTED = "#6B7280"         # texto secundário
GRID = "#E8EBF0"
ZERO = "#9AA3AF"
CARD = "#FFFFFF"
PAGE = "#F5F7FA"
EMPTY = "#C5CBD3"

GROUP_COLORS: dict[Selection, str] = {
    None: "#6B7280",
    ClassGroup.FEW: "#0B6E4F",
    ClassGroup.MEDIUM: "#3DAA7D",
    ClassGroup.MANY: "#9ADBB9",
}
GROUP_NAMES: dict[Selection, str] = {
    None: "Todas as consultas",
    ClassGroup.FEW: "Classes raras",
    ClassGroup.MEDIUM: "Classes intermediárias",
    ClassGroup.MANY: "Classes frequentes",
}

VERDICTS: dict[str, tuple[str, str, str]] = {
    # key: (label, text color, background)
    "success": ("Atingido", "#1B6B3A", "#DDF3E4"),
    "inconclusive": ("Inconclusivo", "#8A5A00", "#FFF0CC"),
    "failure": ("Não atingido", "#9B1C1C", "#FDE0E0"),
    "pending": ("Aguardando", "#6B7280", "#EEF0F3"),
}

FONT = ("-apple-system, 'Segoe UI', Inter, Roboto, 'Helvetica Neue', "
        "Arial, sans-serif")
WAITING_TEXT = "aguardando execução"


# ---------------------------------------------------------------- text
def esc(text: object) -> str:
    """Escape text for SVG."""
    return escape(str(text), quote=True)


def num(value: float, decimals: int = 1) -> str:
    """Format a number with a decimal comma (Brazilian style)."""
    return f"{value:.{decimals}f}".replace(".", ",").replace("-", "−")


def signed(value: float, decimals: int = 1, unit: str = "") -> str:
    """Format with an explicit sign: ``+0,5 pp`` or ``−1,2 pp``."""
    sign = "+" if value > 0 else ""
    return f"{sign}{num(value, decimals)}{unit}"


def ratio_label(ratio: float | None) -> str:
    """Label of a ratio: ``1:100`` or ``natural``."""
    return "natural" if ratio is None else f"1:{ratio:g}"


def verdict_for(value: float | None, success: Callable[[float], bool],
                failure: Callable[[float], bool]) -> str:
    """Pick a verdict key; ``None`` means the data does not exist yet."""
    if value is None:
        return "pending"
    if success(value):
        return "success"
    return "failure" if failure(value) else "inconclusive"


# ---------------------------------------------------------------- scales
@dataclass(frozen=True)
class Scale:
    """Linear map from data values to pixels."""

    d0: float
    d1: float
    r0: float
    r1: float

    def __call__(self, value: float) -> float:
        if self.d1 == self.d0:
            return (self.r0 + self.r1) / 2
        return self.r0 + (value - self.d0) / (self.d1 - self.d0) * (self.r1 - self.r0)


def nice_ticks(low: float, high: float, target: int = 5) -> list[float]:
    """Round tick values covering ``[low, high]`` (always includes 0 if inside)."""
    if high <= low:
        high = low + 1.0
    raw = (high - low) / max(target, 1)
    magnitude = 10 ** math.floor(math.log10(raw))
    step = next(m * magnitude for m in (1, 2, 2.5, 5, 10)
                if m * magnitude >= raw)
    first = math.floor(low / step) * step
    ticks: list[float] = []
    value = first
    while value <= high + step * 0.5:
        ticks.append(round(value, 10))
        value += step
    return ticks


def padded_range(values: Sequence[float], include: Sequence[float] = (0.0,),
                 margin: float = 0.15) -> tuple[float, float]:
    """Data range with margin, always including the ``include`` values."""
    points = [*values, *include]
    low, high = min(points), max(points)
    pad = (high - low) * margin or 1.0
    return low - (pad if low < min(include, default=low) else 0.0), high + pad


# ---------------------------------------------------------------- document
_CSS = f"""
text {{ font-family: {FONT}; fill: {INK}; }}
.title {{ font-size: 20px; font-weight: 700; }}
.question {{ font-size: 13px; fill: {MUTED}; }}
.label {{ font-size: 12px; fill: {INK}; }}
.small {{ font-size: 11px; fill: {MUTED}; }}
.axis {{ font-size: 11px; fill: {MUTED}; }}
.value {{ font-size: 12px; font-weight: 600; }}
.strong {{ font-weight: 700; }}
.hit {{ cursor: default; }}
.hit .mark {{ transition: opacity .12s, stroke-width .12s; }}
.hit:hover .mark {{ opacity: 1; stroke: {INK}; stroke-width: 2; }}
.hit:hover .halo {{ opacity: .12; }}
.halo {{ opacity: 0; }}
"""


def svg_document(width: int, height: int, body: str, title: str,
                 description: str = "") -> str:
    """Wrap ``body`` into a complete, self-contained SVG file."""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'width="{width}" height="{height}" role="img" aria-label="{esc(title)}">'
            f"<title>{esc(title)}</title><desc>{esc(description)}</desc>"
            f"<style>{_CSS}</style>"
            f'<rect width="{width}" height="{height}" rx="18" fill="{PAGE}"/>'
            f"{body}</svg>")


def save_svg(svg: str, directory: Path, name: str) -> Path:
    """Write an SVG file, creating the folder when needed."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.svg"
    path.write_text(svg, encoding="utf-8")
    return path


# ---------------------------------------------------------------- primitives
def text(x: float, y: float, content: object, css: str = "label",
         anchor: str = "start", fill: str | None = None) -> str:
    color = f' style="fill:{fill}"' if fill else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" class="{css}" '
            f'text-anchor="{anchor}"{color}>{esc(content)}</text>')


def line(x1: float, y1: float, x2: float, y2: float, color: str = GRID,
         width: float = 1.0, dash: str | None = None) -> str:
    dashed = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{color}" stroke-width="{width}"{dashed}/>')


def tip(inner: str, *lines: str) -> str:
    """Wrap a mark so hovering shows ``lines`` as a tooltip and highlights it."""
    return f'<g class="hit"><title>{esc(chr(10).join(lines))}</title>{inner}</g>'


def card(x: float, y: float, width: float, height: float, title: str,
         question: str = "") -> str:
    """White rounded card with a title and, below it, the question it answers."""
    body = (f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="14" '
            f'fill="{CARD}" stroke="{GRID}"/>')
    body += text(x + 24, y + 36, title, "title")
    if question:
        body += text(x + 24, y + 58, question, "question")
    return body


def empty_panel(x: float, y: float, width: float, height: float,
                label: str, message: str = WAITING_TEXT) -> str:
    """Dashed placeholder for a dataset with no runs yet."""
    cx, cy = x + width / 2, y + height / 2
    return (f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="12" '
            f'fill="none" stroke="{EMPTY}" stroke-width="1.5" stroke-dasharray="6 5"/>'
            + text(cx, cy - 4, label, "label", "middle")
            + text(cx, cy + 16, message, "small", "middle"))


def y_axis(scale: Scale, ticks: Sequence[float], x0: float, x1: float,
           fmt: Callable[[float], str] = lambda v: num(v, 1),
           label: str = "", zero_line: bool = True) -> str:
    """Horizontal grid lines with tick labels at the left; highlights zero."""
    body = ""
    for tick in ticks:
        y = scale(tick)
        is_zero = zero_line and abs(tick) < 1e-9
        body += line(x0, y, x1, y, ZERO if is_zero else GRID,
                     1.6 if is_zero else 1.0)
        body += text(x0 - 8, y + 4, fmt(tick), "axis", "end")
    if label:
        mid = (scale(ticks[0]) + scale(ticks[-1])) / 2
        body += (f'<text transform="translate({x0 - 46:.1f},{mid:.1f}) rotate(-90)" '
                 f'class="axis" text-anchor="middle">{esc(label)}</text>')
    return body


def threshold(scale: Scale, value: float, x0: float, x1: float, color: str,
              caption: str) -> str:
    """Dashed horizontal limit with a short caption at the right end."""
    y = scale(value)
    return line(x0, y, x1, y, color, 1.5, "6 4") + text(x1, y - 5, caption, "small", "end", color)


def dot_with_interval(cx: float, scale: Scale, mean: float, low: float | None,
                      high: float | None, color: str, tooltip: Sequence[str],
                      radius: float = 7) -> str:
    """Dot at the mean with a vertical bar for the 95% interval (if known)."""
    bar = ""
    if low is not None and high is not None and not (math.isnan(low) or math.isnan(high)):
        bar = (line(cx, scale(low), cx, scale(high), color, 2.5)
               + line(cx - 5, scale(low), cx + 5, scale(low), color, 2.5)
               + line(cx - 5, scale(high), cx + 5, scale(high), color, 2.5))
    inner = (f'<circle class="halo" cx="{cx:.1f}" cy="{scale(mean):.1f}" r="{radius + 9}" fill="{color}"/>'
             + bar
             + f'<circle class="mark" cx="{cx:.1f}" cy="{scale(mean):.1f}" r="{radius}" '
             f'fill="{color}" stroke="#FFFFFF" stroke-width="2"/>')
    return tip(inner, *tooltip)


def bar(cx: float, scale: Scale, value: float, width: float, color: str,
        tooltip: Sequence[str], low: float | None = None,
        high: float | None = None) -> str:
    """Vertical bar from zero to ``value`` with an optional 95% interval."""
    y0, y1 = scale(0.0), scale(value)
    top, height = min(y0, y1), max(abs(y1 - y0), 1.5)
    whisker = ""
    if low is not None and high is not None and not (math.isnan(low) or math.isnan(high)):
        whisker = (line(cx, scale(low), cx, scale(high), INK, 1.6)
                   + line(cx - 5, scale(low), cx + 5, scale(low), INK, 1.6)
                   + line(cx - 5, scale(high), cx + 5, scale(high), INK, 1.6))
    inner = (f'<rect class="mark" x="{cx - width / 2:.1f}" y="{top:.1f}" '
             f'width="{width:.1f}" height="{height:.1f}" rx="4" fill="{color}" opacity=".92"/>'
             + whisker)
    return tip(inner, *tooltip)


def badge(x: float, y: float, verdict: str, width: float = 108) -> str:
    """Rounded pill with the verdict (``success``, ``inconclusive``, ...)."""
    label, color, background = VERDICTS[verdict]
    return (f'<rect x="{x:.1f}" y="{y - 15:.1f}" width="{width}" height="22" rx="11" fill="{background}"/>'
            + text(x + width / 2, y, label, "label strong", "middle", color))


def legend(x: float, y: float, items: Sequence[tuple[str, str]],
           gap: float = 22) -> str:
    """Row of colored dots with labels: ``items = [(color, text), ...]``."""
    body, cursor = "", x
    for color, label in items:
        body += f'<circle cx="{cursor + 5:.1f}" cy="{y - 4:.1f}" r="5" fill="{color}"/>'
        body += text(cursor + 15, y, label, "label")
        cursor += 15 + 6.4 * len(label) + gap
    return body
