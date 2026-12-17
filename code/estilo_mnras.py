"""Estilo das figuras no padrão da MNRAS e verificador de legibilidade.

Instruções da MNRAS (2.4, 5.3, 6.1): letras de cerca de 8 pt no tamanho final, linhas >= 0,3 pt, bordas e marcas nos
quatro lados, painéis (a), (b)..., cores seguras para daltônicos. As figuras são feitas no tamanho exato em que entram
no artigo (sem bbox "tight"), para que 8 pt aqui sejam 8 pt na página.
"""
import itertools

import numpy as np
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.text import Text

COL, LARG = 244 / 72.27, 508 / 72.27   # \columnwidth e \textwidth do mnras.cls, em polegadas
PT, PT_EIXO = 8, 9                     # texto, marcas e legendas; nomes dos eixos
MNRAS = {"font.family": "serif", "font.serif": ["Liberation Serif", "DejaVu Serif"], "mathtext.fontset": "stix",
         "font.size": PT, "axes.labelsize": PT_EIXO, "axes.titlesize": PT, "legend.fontsize": PT,
         "legend.title_fontsize": PT, "xtick.labelsize": PT, "ytick.labelsize": PT,
         "axes.spines.top": True, "axes.spines.right": True, "axes.linewidth": 0.6,
         "xtick.top": True, "ytick.right": True, "xtick.direction": "in", "ytick.direction": "in",
         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
         "xtick.major.size": 3.5, "ytick.major.size": 3.5, "xtick.minor.size": 2, "ytick.minor.size": 2,
         "figure.constrained_layout.use": True, "savefig.bbox": None, "pdf.fonttype": 42}


def _obstaculos(ax):
    """Pontos (em pixels) ocupados por dados e linhas do eixo, com o raio do símbolo: lista de (xy, raio)."""
    px = ax.figure.dpi / 72
    out = []
    for ln in ax.lines:
        xy = ln.get_transform().transform(np.column_stack([np.asarray(ln.get_xdata(), float),
                                                           np.asarray(ln.get_ydata(), float)]))
        xy = xy[np.isfinite(xy).all(axis=1)]
        if ln.get_marker() not in (None, "None", "", " ") and len(xy):
            out.append((xy, ln.get_markersize() / 2 * px))
        if ln.get_linestyle() not in ("None", "", " ") and len(xy) > 1:
            t = np.linspace(0, 1, 200)[:, None]
            out.append((np.vstack([a + t * (b - a) for a, b in zip(xy[:-1], xy[1:])]), 0))
    for c in ax.collections:
        if isinstance(c, PathCollection) and len(c.get_offsets()):
            xy = c.get_offset_transform().transform(np.ma.filled(c.get_offsets().astype(float), np.nan))
            out.append((xy[np.isfinite(xy).all(axis=1)], np.sqrt(np.max(c.get_sizes())) / 2 * px))
        elif isinstance(c, LineCollection):
            t = np.linspace(0, 1, 100)[:, None]
            for s in c.get_segments():
                s = c.get_transform().transform(s)
                out += [(a + t * (b - a), 0) for a, b in zip(s[:-1], s[1:])]
    cx = ax.get_window_extent()
    return [(xy[(xy[:, 0] >= cx.x0) & (xy[:, 0] <= cx.x1) & (xy[:, 1] >= cx.y0) & (xy[:, 1] <= cx.y1)], r) for xy, r in out]


def confere(fig, nome, minimo=PT):
    """Imprime os problemas da figura: letra < minimo, texto sobre texto, sobre dados ou linhas, cruzando a borda de um
    painel ou fora da página. Devolve a lista (vazia = sem problemas)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    tx = []
    for t in fig.findobj(Text):
        if not (t.get_visible() and t.get_text().strip()):
            continue
        a, vis = t.axes, True
        if a is not None and not a.get_visible():
            vis = False
        b = t.get_window_extent(r)
        if vis and b.width > 0 and b.height > 0:
            tx.append((t, b))
    # os rótulos de marca fora dos limites do eixo não são desenhados: ficam só os que o eixo desenha
    des = set()
    eixos = list(fig.axes) + [c for a in fig.axes for c in a.child_axes]
    marcas = set()
    for a in eixos:
        for e in (a.xaxis, a.yaxis):
            for q in e.get_major_ticks() + e.get_minor_ticks():
                marcas |= {q.label1, q.label2}
            for q in e._update_ticks():
                des |= {l for l in (q.label1, q.label2) if l.get_visible()}
    tx = [(t, b) for t, b in tx if t not in marcas or t in des]
    p = []
    rot = lambda t: repr(t.get_text()[:38])
    for t, b in tx:
        if t.get_fontsize() < minimo - 1e-6:
            p.append(f"letra de {t.get_fontsize():.1f} pt: {rot(t)}")
        if b.x0 < -0.5 or b.y0 < -0.5 or b.x1 > fig.bbox.x1 + 0.5 or b.y1 > fig.bbox.y1 + 0.5:
            p.append(f"fora da página: {rot(t)}")
    for (t, b), (u, c) in itertools.combinations(tx, 2):
        if min(b.x1, c.x1) - max(b.x0, c.x0) > 0.5 and min(b.y1, c.y1) - max(b.y0, c.y0) > 0.5:
            p.append(f"texto sobre texto: {rot(t)} e {rot(u)}")
    for a in fig.axes:
        obs, cx = _obstaculos(a), a.get_window_extent()
        for t, b in tx:
            sob = min(b.x1, cx.x1) - max(b.x0, cx.x0) > 0.5 and min(b.y1, cx.y1) - max(b.y0, cx.y0) > 0.5
            if not sob:
                continue
            if b.x0 < cx.x0 or b.x1 > cx.x1 or b.y0 < cx.y0 or b.y1 > cx.y1:
                p.append(f"texto cruza a borda do painel: {rot(t)}")
            n = sum(int(((xy[:, 0] > b.x0 - q) & (xy[:, 0] < b.x1 + q) & (xy[:, 1] > b.y0 - q) & (xy[:, 1] < b.y1 + q)).sum())
                    for xy, q in obs)
            if n:
                p.append(f"texto sobre dados ou linha ({n} pontos): {rot(t)}")
    print(f"{nome}: {fig.get_figwidth() * 72.27:.0f} x {fig.get_figheight() * 72.27:.0f} pt;",
          "sem problemas" if not p else "\n   " + "\n   ".join(p))
    return p
