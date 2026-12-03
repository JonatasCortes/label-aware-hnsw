"""Os cinco gráficos, cada um respondendo uma pergunta.

Cada função recebe a lista de ``DatasetResults`` (com ou sem dados) e devolve
o texto de um SVG. Dataset sem runs vira um painel vazio, nunca um erro.
Os gráficos mostram só os números medidos: a escala dos eixos é definida
pelos dados, sem metas nem limites.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from src.core.types import ClassGroup
from src.evaluation.comparison import Selection

from experiments.visualization.collect import DatasetResults, RatioResult
from experiments.visualization.stats import GainSummary
from experiments.visualization.style import (
    BASELINE, CHALLENGER, GROUP_COLORS, GROUP_NAMES, MUTED, GRID,
    Scale, bar, card, dot_with_interval, empty_panel, legend, line,
    nice_ticks, num, padded_range, ratio_label, signed, svg_document, text,
    tip, y_axis)

CARD_X = 20
PANEL_W = 280
PANEL_H = 330
HEADER_H = 96
FOOTER_H = 60
GROUPS = (ClassGroup.FEW, ClassGroup.MEDIUM, ClassGroup.MANY)
MISSING = "—"


@dataclass(frozen=True)
class Plot:
    """Área de desenho de um painel, em pixels."""

    x0: float
    x1: float
    top: float
    bottom: float


# ------------------------------------------------------------------ helpers
def _pick(ds: DatasetResults) -> RatioResult | None:
    """Razão usada nos gráficos de um painel só: a mais desbalanceada com dados.

    A distribuição natural (``None``) conta como a mais desbalanceada de todas.
    A base equilibrada (1) só é usada se for a única disponível.
    """
    available = {r: v for r, v in ds.results.items() if v is not None}
    if not available:
        return None
    pool = [r for r in available if r != 1.0] or list(available)
    best = max(pool, key=lambda r: math.inf if r is None else r)
    return available[best]


def _span(g: GainSummary) -> list[float]:
    """Média e extremos do intervalo, sem os NaN."""
    values = [g.mean]
    if not math.isnan(g.ci_low):
        values += [g.ci_low, g.ci_high]
    return values


def _ticks(values: Sequence[float], include: Sequence[float] = (0.0,)) -> list[float]:
    return nice_ticks(*padded_range(values, include), 5)


def _empty(plot: Plot, ds: DatasetResults, message: str = "aguardando execução") -> str:
    return empty_panel(plot.x0 - 40, plot.top, plot.x1 - plot.x0 + 40,
                       plot.bottom - plot.top, ds.config.label, message)


def _subtitle(plot: Plot, content: str) -> str:
    return text(plot.x0, plot.top - 8, content, "small")


def _gain_tip(label: str, ratio: float | None, selection: Selection,
              g: GainSummary) -> list[str]:
    return [f"{label} · {GROUP_NAMES[selection]}",
            f"Desbalanceamento: {ratio_label(ratio)}",
            f"Acerto a mais: {signed(g.mean, 2)} pontos %",
            f"A favor em {g.positive} de {g.seeds} rodadas"]


def _panel_chart(datasets: Sequence[DatasetResults], title: str, question: str,
                 draw: Callable[[int, DatasetResults, Plot], str],
                 notes: Sequence[str] = (),
                 legend_items: Sequence[tuple[str, str]] = ()) -> str:
    """Um cartão com um painel por dataset, lado a lado."""
    inner = max(len(datasets) * PANEL_W, 640)
    width = 2 * CARD_X + 48 + inner
    card_height = HEADER_H + PANEL_H + FOOTER_H
    height = card_height + 2 * CARD_X
    body = card(CARD_X, CARD_X, width - 2 * CARD_X,
                card_height, title, question)
    if legend_items:
        body += legend(CARD_X + 24, CARD_X + 84, legend_items)
    for index, ds in enumerate(datasets):
        px, py = CARD_X + 24 + index * PANEL_W, CARD_X + HEADER_H
        plot = Plot(px + 58, px + PANEL_W - 16, py + 38, py + PANEL_H - 52)
        body += text(plot.x0, py + 12, ds.config.label, "value")
        body += draw(index, ds, plot)
    for k, note in enumerate(notes):
        body += text(CARD_X + 24, CARD_X + HEADER_H +
                     PANEL_H + 20 + 16 * k, note, "small")
    return svg_document(width, height, body, title, question)


# ------------------------------------------------------------------ 1
def rare_gain(datasets: Sequence[DatasetResults]) -> str:
    """A versão nova ajuda as classes raras?"""
    chosen = [_pick(ds) for ds in datasets]
    values = [v for r in chosen if r and r.gains.get(ClassGroup.FEW)
              for v in _span(r.gains[ClassGroup.FEW])]
    ticks = _ticks(values)

    def draw(i: int, ds: DatasetResults, plot: Plot) -> str:
        r = chosen[i]
        g = r.gains.get(ClassGroup.FEW) if r else None
        if r is None or g is None:
            return _empty(plot, ds)
        scale = Scale(ticks[0], ticks[-1], plot.bottom, plot.top)
        cx = (plot.x0 + plot.x1) / 2
        return (y_axis(scale, ticks, plot.x0, plot.x1, lambda v: signed(v, 0),
                       "Acerto a mais (pontos %)")
                + _subtitle(plot, f"desbalanceamento {ratio_label(r.ratio)}")
                + dot_with_interval(cx, scale, g.mean, g.ci_low, g.ci_high,
                                    GROUP_COLORS[ClassGroup.FEW],
                                    _gain_tip(ds.config.label,
                                              r.ratio, ClassGroup.FEW, g),
                                    radius=9)
                + text(cx, plot.bottom + 16, f"a favor em {g.positive} de {g.seeds} rodadas",
                       "small", "middle"))

    return _panel_chart(
        datasets, "A versão nova ajuda as classes raras?",
        "Quantos pontos % a mais de vizinhos corretos ela acha nas classes raras, gastando o mesmo.",
        draw,
        ["Ponto = média de várias rodadas; a barra vertical é a margem de erro (95%).",
         "Se a barra cruza o zero, não dá para afirmar que há ganho."])


# ------------------------------------------------------------------ 2
def extra_cost(datasets: Sequence[DatasetResults]) -> str:
    """Quanto isso custa?"""
    chosen = [_pick(ds) for ds in datasets]
    values: list[float] = []
    for r in chosen:
        if r:
            values += _span(r.build_overhead)
            if r.search_overhead:
                values += _span(r.search_overhead)
    ticks = _ticks(values)

    def draw(i: int, ds: DatasetResults, plot: Plot) -> str:
        r = chosen[i]
        if r is None:
            return _empty(plot, ds)
        scale = Scale(ticks[0], ticks[-1], plot.bottom, plot.top)
        span = plot.x1 - plot.x0
        body = (y_axis(scale, ticks, plot.x0, plot.x1, lambda v: signed(v, 0, "%"),
                       "Gasto a mais (%)")
                + _subtitle(plot, f"desbalanceamento {ratio_label(r.ratio)}"))
        items = [(plot.x0 + 0.27 * span, "Busca", "por consulta", r.search_overhead),
                 (plot.x0 + 0.73 * span, "Construção", "do índice", r.build_overhead)]
        for cx, name, sub, g in items:
            body += text(cx, plot.bottom + 18, name, "label", "middle")
            body += text(cx, plot.bottom + 34, sub, "small", "middle")
            if g is None:
                body += text(cx, scale(0) - 8, "sem dado", "small", "middle")
                continue
            tops = [scale(0.0), scale(g.mean)] + (
                [scale(g.ci_high)] if not math.isnan(g.ci_high) else [])
            body += bar(cx, scale, g.mean, 56, CHALLENGER,
                        [f"{ds.config.label} · {name}",
                         f"Gasto a mais que o HNSW clássico: {signed(g.mean, 1, '%')}"],
                        g.ci_low, g.ci_high)
            body += text(cx, min(tops) - 8,
                         signed(g.mean, 1, "%"), "value", "middle")
        return body

    return _panel_chart(
        datasets, "Quanto isso custa?",
        "Quanto trabalho a mais a versão nova faz em relação ao HNSW clássico.",
        draw,
        ["Busca: trabalho por consulta para chegar a 95% de acerto. Construção: trabalho para montar o índice.",
         "Abaixo de zero, a versão nova gasta menos que o HNSW clássico. A barra preta é a margem de erro (95%)."])


# ------------------------------------------------------------------ 3
def growth(datasets: Sequence[DatasetResults]) -> str:
    """O ganho muda quando o desbalanceamento cresce?"""
    values = [v for ds in datasets for r in ds.results.values() if r
              for g in r.gains.values() if g for v in _span(g)]
    ticks = _ticks(values)

    def draw(i: int, ds: DatasetResults, plot: Plot) -> str:
        if not ds.has_data:
            return _empty(plot, ds)
        scale = Scale(ticks[0], ticks[-1], plot.bottom, plot.top)
        body = y_axis(scale, ticks, plot.x0, plot.x1, lambda v: signed(v, 1),
                      "Acerto a mais (pontos %)")
        ratios = list(ds.config.ratios)
        cell = (plot.x1 - plot.x0) / len(ratios)
        for k, ratio in enumerate(ratios):
            cx = plot.x0 + cell * (k + 0.5)
            body += text(cx, plot.bottom + 18,
                         ratio_label(ratio), "label", "middle")
            r = ds.results.get(ratio)
            if r is None:
                body += text(cx, scale(0) - 8, "sem dados", "small", "middle")
                continue
            dots = ([(None, 0.0)] if r.ratio == 1.0
                    else list(zip(GROUPS, (-15.0, 0.0, 15.0))))
            for selection, offset in dots:
                g = r.gains.get(selection)
                if g is not None:
                    body += dot_with_interval(
                        cx + offset, scale, g.mean, g.ci_low, g.ci_high,
                        GROUP_COLORS[selection],
                        _gain_tip(ds.config.label, ratio, selection, g), radius=5)
        return body + text((plot.x0 + plot.x1) / 2, plot.bottom + 40,
                           "Desbalanceamento (maior classe : menor classe)",
                           "small", "middle")

    return _panel_chart(
        datasets, "O ganho muda quando o desbalanceamento cresce?",
        "O ponto verde-escuro (classes raras) sobe, desce ou fica parado conforme o desbalanceamento aumenta?",
        draw,
        ["Cada grupo de pontos é uma proporção entre a maior e a menor classe. Em 1:1 todas as classes têm o mesmo tamanho,",
         "então só dá para olhar o acerto geral (ponto cinza). Bases com uma única proporção mostram um só grupo."],
        [(GROUP_COLORS[g], GROUP_NAMES[g]) for g in GROUPS]
        + [(GROUP_COLORS[None], "Base equilibrada")])


# ------------------------------------------------------------------ 4
def room_to_improve(datasets: Sequence[DatasetResults]) -> str:
    """Havia o que melhorar?"""
    chosen = [_pick(ds) for ds in datasets]
    values = [v for r in chosen if r for v in (r.gap_baseline, r.gap_challenger)
              if v is not None]
    ticks = _ticks(values)

    def draw(i: int, ds: DatasetResults, plot: Plot) -> str:
        r = chosen[i]
        if r is None:
            return _empty(plot, ds)
        if r.gap_baseline is None or r.gap_challenger is None:
            return _empty(plot, ds, "sem classes raras nesta base")
        scale = Scale(ticks[0], ticks[-1], plot.bottom, plot.top)
        span = plot.x1 - plot.x0
        body = (y_axis(scale, ticks, plot.x0, plot.x1, lambda v: num(v, 0),
                       "Raras atrás das frequentes (pontos %)")
                + _subtitle(plot, f"desbalanceamento {ratio_label(r.ratio)}"))
        for cx, name, color, value in (
                (plot.x0 + 0.27 * span, "HNSW clássico", BASELINE, r.gap_baseline),
                (plot.x0 + 0.73 * span, "Versão nova", CHALLENGER, r.gap_challenger)):
            body += bar(cx, scale, value, 60, color,
                        [f"{ds.config.label} · {name}",
                         f"Classes frequentes acertam {num(value, 1)} pontos % a mais que as raras"])
            body += text(cx, min(scale(0.0), scale(value)) -
                         8, num(value, 1), "value", "middle")
            body += text(cx, plot.bottom + 18, name, "label", "middle")
        return body

    return _panel_chart(
        datasets, "Havia o que melhorar?",
        "Quanto as classes raras ficam atrás das frequentes, com a busca mais barata.",
        draw,
        ["Perto de zero: o HNSW clássico já trata as classes raras tão bem quanto as frequentes,",
         "e há pouco a corrigir. Quanto mais alta a barra, mais espaço para melhorar."],
        [(BASELINE, "HNSW clássico"), (CHALLENGER, "Versão nova")])


# ------------------------------------------------------------------ 5
MEASURES: tuple[tuple[str, str], ...] = (
    ("Acerto a mais nas classes raras", "pontos %, média das rodadas"),
    ("Acerto a mais em todas as consultas", "pontos %, média das rodadas"),
    ("Gasto a mais na busca", "% de trabalho por consulta, para 95% de acerto"),
    ("Gasto a mais na construção", "% de trabalho para montar o índice"),
    ("Chance de ser sorte (p)", "teste estatístico nas classes raras"),
    ("Ganho nas raras, da menor à maior proporção",
     "pontos %; só em bases com mais de uma proporção"),
    ("Base equilibrada (1:1)", "acerto a mais em todas as consultas, pontos %"),
)


def _gain_text(g: GainSummary | None) -> str:
    """Acerto a mais em pontos %, ou ``MISSING`` sem dado."""
    return MISSING if g is None else f"{signed(g.mean, 2)} pontos %"


def _overhead_text(g: GainSummary | None) -> str:
    """Gasto a mais em %, ou ``MISSING`` sem dado."""
    return MISSING if g is None else signed(g.mean, 1, "%")


def _few_gain_trend(ds: DatasetResults) -> str:
    """Ganho nas raras na menor e na maior proporção desbalanceada."""
    by_ratio: list[tuple[float, float]] = []
    for ratio, result in ds.results.items():
        if result is None or ratio == 1.0:
            continue
        gain = result.gains.get(ClassGroup.FEW)
        if gain is not None:
            by_ratio.append((math.inf if ratio is None else ratio, gain.mean))
    if len(by_ratio) < 2:
        return MISSING
    by_ratio.sort(key=lambda pair: pair[0])
    return f"{signed(by_ratio[0][1], 2)} → {signed(by_ratio[-1][1], 2)}"


def _measure(ds: DatasetResults) -> list[str]:
    """Texto de cada linha de ``MEASURES`` para um dataset."""
    r = _pick(ds)
    if r is None:
        return [MISSING] * len(MEASURES)
    significance = (MISSING if r.p_few is None
                    else f"p = {num(r.p_few, 3)} · {r.seeds} rodadas")
    balanced = ds.results.get(1.0)
    return [_gain_text(r.gains.get(ClassGroup.FEW)),
            _gain_text(r.gains.get(None)),
            _overhead_text(r.search_overhead),
            _overhead_text(r.build_overhead),
            significance,
            _few_gain_trend(ds),
            _gain_text(balanced.gains.get(None)) if balanced else MISSING]


def scoreboard(datasets: Sequence[DatasetResults]) -> str:
    """Quais foram os números de cada base?"""
    label_w, col_w, row_h, head_h = 340, 170, 58, 44
    width = 2 * CARD_X + 48 + label_w + col_w * max(len(datasets), 2)
    top = CARD_X + HEADER_H
    card_height = HEADER_H + head_h + row_h * len(MEASURES) + 24
    height = card_height + 2 * CARD_X
    body = card(CARD_X, CARD_X, width - 2 * CARD_X, card_height,
                "Resumo dos números", "Quais foram os números de cada base?")
    x_left = CARD_X + 24
    columns = [_measure(ds) for ds in datasets]
    for j, ds in enumerate(datasets):
        cx = x_left + label_w + col_w * (j + 0.5)
        body += text(cx, top + 24, ds.config.label, "value", "middle")
    for row, (name, hint) in enumerate(MEASURES):
        y = top + head_h + row * row_h
        body += line(x_left, y, width - CARD_X - 24, y, GRID)
        body += text(x_left, y + 26, name, "label strong")
        body += text(x_left, y + 44, hint, "small", fill=MUTED)
        for j, ds in enumerate(datasets):
            cx = x_left + label_w + col_w * (j + 0.5)
            value = columns[j][row]
            missing = value == MISSING
            cell = text(cx, y + 34, value, "value", "middle",
                        MUTED if missing else None)
            body += tip(cell, f"{ds.config.label} · {name}",
                        "sem dados" if missing else value)
    return svg_document(width, height, body, "Resumo dos números",
                        "Números de cada base.")


# ------------------------------------------------------------------ all
def all_charts(datasets: Sequence[DatasetResults]) -> dict[str, str]:
    """Nome do arquivo (sem extensão) -> texto do SVG."""
    return {"1_ajuda_as_raras": rare_gain(datasets),
            "2_quanto_custa": extra_cost(datasets),
            "3_efeito_do_desbalanceamento": growth(datasets),
            "4_havia_o_que_melhorar": room_to_improve(datasets),
            "5_resumo_dos_numeros": scoreboard(datasets)}
