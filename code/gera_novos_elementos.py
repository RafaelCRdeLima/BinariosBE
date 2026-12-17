"""Tabelas e figuras novas da revisão 1 do paper, geradas dos produtos da análise.

Uso: python gera_novos_elementos.py <resultados> <saida>
  <resultados>  pasta results/ (torque/, sintese/)
  <saida>       escreve em <saida>/tables/ e <saida>/figures/

Escreve:
  tables/tab_coverage.tex     inventário temporal GBM/MAXI por fonte e surto (referee, item 3)
  tables/tab_kbol.tex         calibração de K_bol: todas as medidas, regime, fator de conversão (item 5)
  figures/fig_kbol.pdf        K_bol contra L/L_max por fonte, com as faixas adotadas (item 5)
  tables/tab_compilation.tex  as 28 luminosidades de transição publicadas (versão submetida; não é chamada)
  figures/fig_coverage.pdf    L contra MJD, por fonte, com o sinal de nu-ponto
  figures/fig_consistency.pdf L_lim previsto pela reversão contra as luminosidades com acreção
  figures/fig_contours.pdf    regiões conjuntas do ajuste B (grade fina de torque_refino.py; item 9)
  tables/tab_torque.tex       ajustes A e B (grade fina onde existe)
  tables/tab_fitB.tex         os três tipos de incerteza do ajuste B (torque_refino.py)

Lê só produtos já existentes; não refaz ajustes. As curvas MAXI vêm de dados/maxi (baixar_dados.py).
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.time import Time
from matplotlib.lines import Line2D
from matplotlib.ticker import (AutoMinorLocator, FixedLocator, LogFormatterSciNotation, MaxNLocator, MultipleLocator,
                               NullFormatter)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from estilo_mnras import COL, LARG, MNRAS, confere  # noqa: E402

RES, REV = sys.argv[1], sys.argv[2]
TAB, FIG = os.path.join(REV, "tables"), os.path.join(REV, "figures")
os.makedirs(TAB, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

ORDEM = ["4U 0115+63", "V 0332+53", "1A 0535+262", "Swift J0243.6+6124"]
CHAVE = {"4U 0115+63": "4u0115", "V 0332+53": "v0332", "1A 0535+262": "a0535", "Swift J0243.6+6124": "swiftj0243"}
TEX = {"4U 0115+63": "4U~0115+63", "V 0332+53": "V~0332+53", "1A 0535+262": "1A~0535+262",
       "Swift J0243.6+6124": r"\swj{}"}
D_GAIA = {"4U 0115+63": 5.7, "V 0332+53": 5.9, "1A 0535+262": 1.77, "Swift J0243.6+6124": 5.2}
COR = dict(zip(ORDEM, ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]))
KPC = 3.0857e21
R_NS = 1.2e6
LB = np.log10(2 / R_NS ** 3)   # log B_dip = log mu + LB (R = 12 km)
plt.rcParams.update(MNRAS)


def e(x, nd=1):
    """1.23e37 -> 1.2\\times10^{37} (LaTeX, sem $)."""
    if not np.isfinite(x) or x <= 0:
        return "--"
    p = int(np.floor(np.log10(x)))
    m = x / 10 ** p
    if round(m, nd) >= 10:
        m, p = m / 10, p + 1
    return rf"{m:.{nd}f}\times10^{{{p}}}"


def ano(mjd):
    return int(Time(mjd, format="mjd").decimalyear)


def pontos(fonte):
    p = list(csv.DictReader(open(os.path.join(RES, "torque", f"pontos_{CHAVE[fonte]}.csv"))))
    f = lambda k: np.array([float(x[k]) for x in p])
    mjd, L, nd = f("mjd"), f("L"), f("nudot")
    snr = f("taxa_maxi") / f("sig_taxa")
    return mjd, L, nd, snr >= 3


# --- surtos: grupos de pontos separados por > 50 d; na Swift, o decaimento do surto gigante é separado dos
# surtos menores de 2018-2019 em MJD 58287 (não há medidas entre 58280 e 58293, de modo que o corte em 58280 de
# Liu, Ji & Ge 2023, citado na legenda e usado em reversao.py, dá os mesmos grupos)
def surtos(fonte, mjd):
    if fonte == "Swift J0243.6+6124":
        # limites explícitos: decaimento do surto gigante (com a lacuna de MJD 58173-58241, sem MAXI em
        # 58177-58199 e com detecções do GBM a mais de 8 d entre si em 58192-58239), surtos menores, 2023
        cortes = [int(np.searchsorted(mjd, 58287)), int(np.searchsorted(mjd, 59000))]
    else:
        cortes = list(np.where(np.diff(mjd) > 50)[0] + 1)
    return np.split(np.arange(mjd.size), sorted(set(cortes)))


def tab_coverage():
    linhas = []
    resumo = {}
    for fonte in ORDEM:
        mjd, L, nd, det = pontos(fonte)
        Lmax = L[det].max()
        alto = det & (L >= 0.3 * Lmax)
        grupos = surtos(fonte, mjd)
        resumo[fonte] = dict(n=mjd.size, det=int(det.sum()), alto=int(alto.sum()), baixo=int((det & ~alto).sum()),
                             neg=int((det & (nd < 0)).sum()), ngr=len(grupos), Lmax=Lmax)
        for k, g in enumerate(grupos):
            d = det[g]
            if d.any():
                lr = rf"${e(L[g][d].min())}$--${e(L[g][d].max())}$"
            else:
                lr = "--"
            nome = TEX[fonte] if k == 0 else ""
            linhas.append(rf"{nome} & {ano(mjd[g][0])} & {mjd[g][0]:.0f}--{mjd[g][-1]:.0f} & {g.size} & {int(d.sum())} & "
                          rf"{int(alto[g].sum())} & {lr} & {int((d & (nd[g] < 0)).sum())} \\")
        r = resumo[fonte]
        linhas.append(rf"\multicolumn{{3}}{{r}}{{\textit{{total ({r['ngr']} episode{'s' if r['ngr'] > 1 else ''})}}}} & {r['n']} & {r['det']} & {r['alto']} & "
                      rf"$L_{{\max}}={e(Lmax)}$ & {r['neg']} \\[2pt]")
    cab = r"""\begin{table*}
\centering
\footnotesize
\caption{Temporal coverage of the spin-up measurements. Each measurement is a finite difference between two
consecutive Fermi/GBM frequency detections separated by at most 8\,d (Section~\ref{sec:gbm}); all GBM detections
available up to MJD~61330 (2026 October) were used. Measurements are grouped into outburst episodes separated by
more than 50\,d without measurements. For \swj{}, the decay of the 2017 giant outburst is separated from the
2018--2019 minor outbursts at MJD~58280 \citep{Liu2023}; within the giant outburst there are no measurements
between MJD~58173 and 58241, because MAXI has no data there or the GBM detections are more than 8\,d apart. In 1A~0535+262 an episode can contain several
periastron outbursts. $N$: spin-up measurements; $N_{\rm M}$: those with a MAXI/GSC detection at
$\geq3\sigma$ in the same interval, which enter the fits; $N_{\rm high}$: those with $L\geq0.3L_{\max}$ (fit~A);
$N_{<0}$: measurements with $\nudot<0$ among the $N_{\rm M}$. $L$ is the nominal luminosity ($\Kbol=2$, Gaia
distance).}
\label{tab:coverage}
\begin{tabular}{llcrrrcr}
\hline
Source & Year & MJD range & $N$ & $N_{\rm M}$ & $N_{\rm high}$ & $L$ range ($\ergs$) & $N_{<0}$ \\
\hline
"""
    open(os.path.join(TAB, "tab_coverage.tex"), "w").write(cab + "\n".join(linhas) + "\n\\hline\n\\end{tabular}\n\\end{table*}\n")
    return resumo


# --- K_bol: medidas de torque/kbol_auditado.csv e faixas de torque/kbol_faixas.json (kbol_auditoria.py)
CITE = {"Roy+2024": r"\citet{Roy2024}", "Doroshenko+2017": r"\citet{Doroshenko2017}",
        "Cusumano+2016": r"\citet{Cusumano2016}", "Tsygankov+2019": r"\citet{Tsygankov2019}",
        "Kong+2021": r"\citet{Kong2021}", "Kong+2022": r"\citet{Kong2022}",
        "Wilson-Hodge+2018": r"\citet{WilsonHodge2018}", "Jaisawal+2018": r"\citet{Jaisawal2018}"}
INSTR = {"Roy+2024": "NuSTAR", "Cusumano+2016": "Swift/BAT+XRT", "Tsygankov+2019": "NuSTAR",
         "Kong+2021": "Insight-HXMT", "Kong+2022": "Insight-HXMT", "Wilson-Hodge+2018": "NuSTAR$^{b}$",
         "Jaisawal+2018": "NuSTAR"}
BANDA = {"Roy+2024": "3--50", "Doroshenko+2017": "3--80", "Cusumano+2016": "1--150", "Tsygankov+2019": "0.5--100",
         "Kong+2021": "2--150", "Kong+2022": "n.s.$^{a}$", "Wilson-Hodge+2018": "3--70", "Jaisawal+2018": "3--70"}
USO = {"pico": "T1", "baixa": "T2", "intermediario": "--"}
METODO = {"interpolação": "", "média na observação": "", "média +-1 d": "^{c}", "sem MAXI": ""}


def instr(ref, mjd):
    if ref == "Doroshenko+2017":
        return "INTEGRAL/SPI" if round(mjd) in (57220, 57233, 57302) else "NuSTAR"
    return INSTR[ref]


def fase(f, mjd):
    """Fase do surto pelo máximo da curva MAXI a +-60 d: pico se o fluxo do dia é >= 0,85 do máximo ou se está
    a +-2 d dele; senão subida ou declínio."""
    m = np.loadtxt(os.path.join(MAXI_DIR, MAXI_NOME[f] + "_1day.dat"))
    s = (m[:, 0] > mjd - 60) & (m[:, 0] < mjd + 60)
    tmax, fmax = m[s, 0][np.argmax(m[s, 1])], m[s, 1].max()
    dia = m[np.argmin(abs(m[:, 0] - mjd)), 1]
    if abs(mjd - tmax) <= 2 or dia >= 0.85 * fmax:
        return "peak"
    return "rise" if mjd < tmax else "decline"


MAXI_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dados", "maxi")
MAXI_NOME = {"4U 0115+63": "J0118+637", "V 0332+53": "J0334+531", "1A 0535+262": "J0538+263",
             "Swift J0243.6+6124": "J0243+614"}


def kbol_medidas():
    kb = [x for x in csv.DictReader(open(os.path.join(RES, "torque", "kbol_auditado.csv")))
          if x["qualidade"] != "sem_maxi"]
    for x in kb:
        for c in ("mjd", "K", "eK", "fator_conv", "L_sobre_Lmax", "L_sobre_Leq", "L_lit_gaia", "snr_maxi"):
            x[c] = float(x[c])
    kb.sort(key=lambda x: (ORDEM.index(x["fonte"]), x["mjd"]))
    return kb


def tab_kbol():
    import json
    fx = json.load(open(os.path.join(RES, "torque", "kbol_faixas.json")))
    kb = kbol_medidas()
    linhas, ant = [], None
    for x in kb:
        f, ref, mjd = x["fonte"], x["ref"], x["mjd"]
        nome = TEX[f] if f != ant else ""
        if f != ant and ant is not None:
            linhas.append(r"\hline")
        ant = f
        if x["qualidade"] == "ok":
            k = rf"${x['K']:.2f}\pm{x['eK']:.2f}{METODO[x['metodo_maxi']]}$"
            uso = USO[x["regime"]]
            conv = f"{x['fator_conv']:.2f}"
        else:
            k = rf"(${x['K']:.2f}$)$^{{d}}$"
            uso, conv = "excl.", "--"
        linhas.append(rf"{nome} & {CITE[ref]} & {instr(ref, mjd)} & {mjd:.1f} & {fase(f, mjd)} & {BANDA[ref]} & "
                      rf"${e(x['L_lit_gaia'])}$ & {x['L_sobre_Lmax']:.2f} & {k} & {conv} & {uso} \\".replace("& -0.00 &", "& $<0.01$ &"))
    faixas = []
    for f in ORDEM:
        d = fx["faixas"].get(f, {})
        t = "; ".join(f"{ {'pico': 'peak', 'baixa': 'low'}[r]} {v['faixa'][0]:.2f}--{v['faixa'][1]:.2f}"
                      for r, v in d.items())
        faixas.append(f"{TEX[f]}: {t}")
    cab = (r"""\begin{table*}
\centering
\scriptsize
\caption{Calibration of the bolometric correction (Section~\ref{sec:kbol}). For each published observation with a
broad-band flux, $\Kbol=F_{\rm bb}/F_{2-20}$, where $F_{\rm bb}$ is the published flux in the band given by the
authors (column Band, in keV) and $F_{2-20}$ is the MAXI/GSC 2--20\,keV flux at the middle of the observation (linear
interpolation between the two adjacent daily bins; mean over the observation for observations longer than one
day), converted from count rate to energy flux with the Crab rate. The error is the MAXI statistical error only.
Phase: position in the outburst relative to the MAXI maximum. $L_{\rm bb}$: published broad-band luminosity
rescaled to the Gaia distance. $L/L_{\max}$: MAXI luminosity on the nominal scale ($\Kbol=2$, Gaia distance) over
$L_{\max}$, the highest luminosity of the source among the spin-up measurements. $f_{\rm conv}$: ratio of the 2--20\,keV flux obtained by converting the
three MAXI sub-bands separately to that obtained with the single Crab conversion; values above one mean that the
spectrum is harder than that of the Crab and that $\Kbol$ exceeds the ratio of broad-band to true 2--20\,keV flux
by this factor. Use: T1, near the peak, $L\geq0.3L_{\max}$ (luminosity scale of the spin-up amplitude); T2, at
low luminosity, $L\leq3L_{\rm eq}$ (zero-torque luminosity and consistency test); --, intermediate luminosity,
not used. Adopted ranges, the central 68 per cent of the
measurements of each regime with their statistical errors and a 12 per cent cross-calibration error: """
           + "; ".join(faixas) + r""".
$^{a}$Band not specified in the paper. $^{b}$NuSTAR luminosity scaled to the GBM rate by the authors.
$^{c}$No MAXI bin on one side of the observation; mean over $\pm1$\,d. $^{d}$MAXI flux below $5\sigma$; not used.}
\label{tab:kbol}
\begin{tabular}{lllcllccccc}
\hline
Source & Reference & Instrument & MJD & Phase & Band & $L_{\rm bb}$ ($\ergs$) & $L/L_{\max}$ & $\Kbol$ &
$f_{\rm conv}$ & Use \\
\hline
""")
    open(os.path.join(TAB, "tab_kbol.tex"), "w").write(cab + "\n".join(linhas) + "\n\\hline\n\\end{tabular}\n\\end{table*}\n")


def fig_kbol():
    """K_bol contra L/L_max, um painel por fonte: estimador (cheio), conversão por bandas (vazio, cinza),
    faixas adotadas (sombreado) nos regimes em que são usadas. Legendas fora dos painéis, para não cobrir dados."""
    import json
    fx = json.load(open(os.path.join(RES, "torque", "kbol_faixas.json")))["faixas"]
    leq = {x["fonte"]: float(x["L_eq"]) for x in csv.DictReader(open(os.path.join(RES, "torque", "reversao.csv")))
           if float(x["L_eq"]) > 0}
    kb = [x for x in kbol_medidas() if x["qualidade"] == "ok"]
    mk = {"Roy+2024": "o", "Doroshenko+2017": "s", "Cusumano+2016": "D", "Tsygankov+2019": "s", "Kong+2021": "^",
          "Kong+2022": "^", "Wilson-Hodge+2018": "v", "Jaisawal+2018": "o"}
    nome_ins = {"Roy+2024": "NuSTAR", "Doroshenko+2017": "NuSTAR/INTEGRAL", "Cusumano+2016": "Swift/BAT+XRT",
                "Tsygankov+2019": "NuSTAR", "Kong+2021": "Insight-HXMT", "Kong+2022": "Insight-HXMT",
                "Wilson-Hodge+2018": "NuSTAR, scaled", "Jaisawal+2018": "NuSTAR"}
    fig, axs = plt.subplots(2, 2, figsize=(LARG, 4.9), sharex=True, sharey=True)
    for k, (ax, f) in enumerate(zip(axs.flat, ORDEM)):
        d = fx.get(f, {})
        if "pico" in d:
            ax.fill_between([0.3, 1.5], *d["pico"]["faixa"], color=COR[f], alpha=0.18, lw=0)
            ax.text(1.4, d["pico"]["faixa"][1] + 0.05, "peak range", ha="right", va="bottom")
        if "baixa" in d:
            # L_eq em unidades de L_max: a L_max nominal do kbol_auditado (L_nominal / L_sobre_Lmax)
            x0 = [x for x in kbol_medidas() if x["fonte"] == f][0]
            lm = float(x0["L_nominal"]) / x0["L_sobre_Lmax"]
            hi = 3 * leq[f] / lm
            ax.fill_between([3e-3, hi], *d["baixa"]["faixa"], color=COR[f], alpha=0.18, lw=0)
            ax.axvline(leq[f] / lm, color="0.3", lw=0.8, ls=":")
            ax.text(leq[f] / lm * 1.1, 3.55, r"$L_{\rm eq}$", va="center")
            ax.text(3.3e-3, d["baixa"]["faixa"][1] + 0.05, "low range", va="bottom")
        ax.axhline(1, color="0.6", lw=0.6)
        h = {}
        for x in [x for x in kb if x["fonte"] == f]:
            r = x["ref"]
            ax.errorbar(x["L_sobre_Lmax"], x["K"], yerr=x["eK"], fmt=mk[r], ms=4.5, color=COR[f], mec="white", mew=0.4,
                        elinewidth=0.7, capsize=0)
            ax.plot(x["L_sobre_Lmax"], x["K"] / x["fator_conv"], mk[r], ms=3.8, mfc="none", mec="0.4", mew=0.7)
            h[r] = Line2D([], [], ls="none", marker=mk[r], ms=4.5, color=COR[f], mec="white", mew=0.4,
                          label=f"{r.replace('+', ' et al. ')} ({nome_ins[r]})")
        h = list(h.values())
        if k == 0:
            h.append(Line2D([], [], ls="none", marker="o", ms=3.8, mfc="none", mec="0.4", mew=0.7,
                            label="sub-band conversion (open symbols, all panels)"))
        ax.set_xscale("log")
        ax.set_xlim(3e-3, 1.5)
        ax.set_ylim(0.7, 3.9)
        ax.legend(handles=h, title=f"({'abcd'[k]}) {f}", alignment="left", loc="lower left", bbox_to_anchor=(0, 1),
                  frameon=False, handletextpad=0.3, borderaxespad=0.1, borderpad=0.1, labelspacing=0.25)
    for ax in axs[1]:
        ax.set_xlabel(r"$L/L_{\max}$ (MAXI, nominal scale)")
    for ax in axs[:, 0]:
        ax.set_ylabel(r"$K_{\rm bol}=F_{\rm bb}/F_{\rm 2–20}$")
    confere(fig, "fig_kbol")
    fig.savefig(os.path.join(FIG, "fig_kbol.pdf"))
    plt.close(fig)


# --- compilação das transições: estado de cada uma das 28 em inglês
TIPO = {"inversao_Ecyc_L": r"$\Ecyc$--$L$ reversal", "troca_ramo_HID": "HID branch change",
        "transicao_perfil": "pulse-profile change", "minimo_PF": "pulsed-fraction minimum"}
REFC = {"Tsygankov+2007": r"\citet{Tsygankov2007}", "Müller+2013": r"\citet{Muller2013}", "Roy+2024": r"\citet{Roy2024}",
        "Reig & Nespoli 2013": r"\citet{Reig2013}", "Doroshenko+2017": r"\citet{Doroshenko2017}",
        "Vybornov+2018": r"\citet{Vybornov2018}", "Tsygankov+2006": r"\citet{Tsygankov2006}", "Kong+2021": r"\citet{Kong2021}",
        "Reig+2022": r"\citet{Reig2022}", "Wilson-Hodge+2018": r"\citet{WilsonHodge2018}",
        "Tsygankov+2018": r"\citet{Tsygankov2018}", "Doroshenko+2020": r"\citet{Doroshenko2020}", "Kong+2022": r"\citet{Kong2022}"}
# índice da linha em transicoes_h1.csv -> (estado, motivo em inglês)
STATUS = {
    0: ("excluded", "our choice: the jump appears only with some continuum models \\citep{Muller2013}, and we adopt the line near 11 keV (Section~\\ref{sec:sample})"),
    1: ("excluded", "our choice: the jump appears only with some continuum models; with others the authors find no correlation"),
    2: ("excluded", "our choice: a single point, on the 16-keV line; we use the line near 11 keV (Section~\\ref{sec:sample})"),
    6: ("excluded", "range quoted for the whole sample of the paper, not a value for this source"),
    13: ("excluded", "range quoted for the whole sample of the paper, not a value for this source"),
    15: ("duplicate", "same data and fit as the previous entry, repeated with a linear drift of $\\Ecyc$ removed"),
    19: ("excluded", "the authors associate this branch with the Coulomb-stopping luminosity, not $\\Lcrit$"),
    21: ("duplicate", "summary of the two following entries"),
    30: ("duplicate", "same GBM hardness turnover as an earlier entry, converted with a second (BAT) flux scale"),
    31: ("duplicate", "same GBM hardness turnover as an earlier entry, converted with a second (BAT) flux scale"),
    36: ("excluded", "the authors attribute it to the inner disc becoming radiation-pressure dominated"),
    38: ("duplicate", "value quoted from \\citet{Doroshenko2020}"),
    39: ("duplicate", "value quoted from \\citet{Doroshenko2020}"),
}


def tab_compilation():
    r = list(csv.DictReader(open(os.path.join(RES, "sintese", "transicoes_h1.csv"))))
    linhas, ant, cont = [], None, {"selected": 0, "duplicate": 0, "excluded": 0}
    for i, x in enumerate(r):
        if not x["h1"].strip():
            continue
        st, mot = STATUS.get(i, ("selected", ""))
        assert (st == "selected") == (x["h1"] == "sim"), (i, x["h1"])
        cont[st] += 1
        f = x["fonte"]
        nome = TEX[f] if f != ant else ""
        ant = f
        banda = x["banda_L"].split("(")[0].strip().replace("-", "--").replace("bolométrica", "bol.").replace(
            "não especificada", "n.s.")
        linhas.append(rf"{nome} & {TIPO[x['tipo']]} & {REFC[x['ref']]} & ${e(float(x['L_gaia']))}$ & {banda} & "
                      rf"{st}{(': ' + mot) if mot else ''} \\")
    assert cont == {"selected": 15, "duplicate": 6, "excluded": 7}, cont
    cab = r"""\begin{table*}
\centering
\footnotesize
\caption{The 28 published luminosities of observational transitions proposed as indicators of the onset of the
accretion column (Section~\ref{sec:ell}), rescaled to the Gaia distance and not converted between bands.
Selected: enters the selected sample. Duplicate: the same measurement already appears in the compilation.
Excluded: the original authors associate the feature with a different physical transition, the value does
not refer to this source, or (``our choice'') the value depends on a continuum model or line identification
that we do not adopt. Values that the original papers computed from a model rather than measured are not
listed.}
\label{tab:compilation}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lllcl>{\raggedright\arraybackslash}p{5.6cm}}
\hline
Source & Indicator & Reference & $L$ ($\ergs$) & Band (keV) & Status \\
\hline
"""
    open(os.path.join(TAB, "tab_compilation.tex"), "w").write(cab + "\n".join(linhas) + "\n\\hline\n\\end{tabular}\n\\end{table*}\n")


def fig_coverage(resumo):
    para_ano = lambda m: 2000 + (m - 51544.5) / 365.25
    para_mjd = lambda a: 51544.5 + (a - 2000) * 365.25
    fig, axs = plt.subplots(4, 1, figsize=(LARG, 5.9), sharex=True)
    fig.get_layout_engine().set(h_pad=0.02, hspace=0.01)
    for k, (ax, fonte) in enumerate(zip(axs, ORDEM)):
        mjd, L, nd, det = pontos(fonte)
        Lmax = L[det].max()
        pos, neg = det & (nd >= 0), det & (nd < 0)
        ax.scatter(mjd[pos], L[pos], s=8, c=COR[fonte], lw=0)
        ax.scatter(mjd[neg], L[neg], s=10, facecolors="none", edgecolors="k", lw=0.6)
        ax.scatter(mjd[~det], L[~det], s=10, marker="x", c="0.45", lw=0.8)
        ax.axhline(0.3 * Lmax, ls=":", c="0.3", lw=0.8)
        ax.set_yscale("log")
        ax.set_xlim(54600, 61400)
        lo, hi = np.log10(L.min()), np.log10(L.max())
        ax.set_ylim(10 ** (lo - 0.08 * (hi - lo)), 10 ** (hi + 0.28 * (hi - lo)))   # folga em cima para o título
        if hi - lo < 1:     # menos de uma década: três marcas com rótulo
            ax.yaxis.set_major_locator(FixedLocator([5e37, 1e38, 2e38]))
            ax.yaxis.set_major_formatter(LogFormatterSciNotation(labelOnlyBase=False, minor_thresholds=(np.inf, np.inf)))
            ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_ylabel(r"$L$ (erg s$^{-1}$)")
        ngr = resumo[fonte]["ngr"]
        ax.text(0.008, 0.955, f"({'abcd'[k]}) {fonte}: {resumo[fonte]['det']} measurements, {ngr} "
                f"episode{'s' if ngr > 1 else ''}", transform=ax.transAxes, va="top")
        ax.tick_params(axis="x", top=False)      # em cima, as marcas são de anos
        sec = ax.secondary_xaxis("top", functions=(para_ano, para_mjd))
        sec.set_xticks(range(2010, 2027, 2))
        sec.tick_params(axis="x", direction="in", labeltop=k == 0)
        if k == 0:
            sec.set_xlabel("Year")
    axs[-1].set_xlabel("MJD")
    h = [Line2D([], [], ls="none", marker="o", ms=3.2, color="0.35", mew=0, label=r"$\dot\nu\geq0$ (colour of the source)"),
         Line2D([], [], ls="none", marker="o", ms=3.2, mfc="none", mec="k", mew=0.6, label=r"$\dot\nu<0$"),
         Line2D([], [], ls="none", marker="x", ms=3.2, color="0.45", mew=0.8, label=r"MAXI $<3\sigma$"),
         Line2D([], [], ls=":", color="0.3", lw=0.8, label=r"$0.3L_{\max}$")]
    fig.legend(handles=h, loc="outside upper center", ncol=4, frameon=False, handletextpad=0.4)
    confere(fig, "fig_coverage")
    fig.savefig(os.path.join(FIG, "fig_coverage.pdf"))
    plt.close(fig)


def envoltoria(fonte):
    v = [x for x in csv.DictReader(open(os.path.join(RES, "torque", "reversao_variantes.csv")))
         if x["fonte"] == fonte and float(x["delta_m2lnL_sem_reversao"]) >= 4]
    return min(float(x["L_eq_lo"]) for x in v), max(float(x["L_eq_hi"]) for x in v)


def fig_consistency():
    """L_eq dos ajustes está na escala nominal (K_bol = 2); as luminosidades publicadas em baixa L são de banda
    larga. Para compará-las, L_eq vai para a escala de banda larga com a faixa de K_bol em baixa L
    (kbol_faixas.json): L_eq,bb = L_eq,nom K_baixa / 2 (revisão 1; antes, K_baixa = 2 implícito)."""
    import json
    kfx = json.load(open(os.path.join(RES, "torque", "kbol_faixas.json")))["faixas"]
    WC_GL = 0.35
    obs = {"Swift J0243.6+6124": [(1.8e34, "pulsations\n(Do20)", "o"), (3.5e35, "no transition\n(Ts18)", ">")],
           "1A 0535+262": [(5.5e34, "pulsations\n(Ts19)", "o")]}
    fig, axs = plt.subplots(2, 1, figsize=(COL, 3.5), sharex=True)
    for k, (ax, fonte) in enumerate(zip(axs, ["Swift J0243.6+6124", "1A 0535+262"])):
        lo, hi = envoltoria(fonte)
        k0, k1 = kfx[fonte]["baixa"]["faixa"]
        lo, hi = lo * k0 / 2, hi * k1 / 2
        print(f"L_eq na escala de banda larga {fonte}: {lo:.3g}-{hi:.3g}; L_lim GL79 {lo * WC_GL ** (7 / 3):.3g}-"
              f"{hi * WC_GL ** (7 / 3):.3g}")
        y = {"eq": 3, "gl": 2, "lin": 1, "obs": 0}
        ax.plot([lo, hi], [y["eq"]] * 2, c="k", lw=4, solid_capstyle="butt")
        ax.plot([lo * WC_GL ** (7 / 3), hi * WC_GL ** (7 / 3)], [y["gl"]] * 2, c=COR[fonte], lw=4, solid_capstyle="butt")
        ax.plot([lo, hi], [y["lin"]] * 2, c=COR[fonte], lw=4, alpha=0.5, solid_capstyle="butt")
        for L, lab, m in obs[fonte]:
            ax.plot(L, y["obs"], marker=m, c="k", ms=4.5, ls="none", mfc="w" if m == ">" else "k")
            ax.annotate(lab, (L, y["obs"]), xytext=(5, 0), textcoords="offset points", ha="left", va="center",
                        linespacing=1.1)
        ax.set_yticks([3, 2, 1, 0])
        ax.set_yticklabels([r"$L_{\rm eq}$ (observed)", r"$L_{\rm lim}$, GL79", r"$L_{\rm lim}$, linear", "accreting"])
        ax.tick_params(axis="y", length=0)
        ax.set_xscale("log")
        ax.set_ylim(-0.75, 3.6)
        ax.set_title(f"({'ab'[k]}) {fonte}", loc="left")
        ax.axvspan(1e33, max(L for L, _, m in obs[fonte] if m == "o"), color="0.9", zorder=0)
    axs[-1].set_xlim(5e33, 6e37)
    axs[-1].set_xlabel(r"Luminosity (erg s$^{-1}$)")
    confere(fig, "fig_consistency")
    fig.savefig(os.path.join(FIG, "fig_consistency.pdf"))
    plt.close(fig)


def fig_contours():
    """Ajuste B da 1A 0535+262 e da Swift J0243.6+6124 (item 9 do referee).
    Linha de cima: regiões conjuntas (Delta = 2,30 e 6,18) no plano (log B_dip, log lam), da grade fina de
    torque_refino.py, para a solução de mu alto; cruzes: intervalos de perfil 1D de 68%.
    Linha de baixo: perfil 1D em toda a faixa de mu (grade grossa de torque_ajuste.py), Delta(-2lnL) do ajuste B
    (mínimo em lam) e do ajuste A (lam = 1), cada um em relação ao próprio mínimo: o ajuste A tem dois mínimos
    locais, o B só um. Linha pontilhada: fronteira entre as soluções do ajuste B, no lam do seu melhor ponto do lado
    de mu baixo; faixa cinza: a janela da linha de cima."""
    ref = {(x["fonte"], x["torque"], x["ajuste"], x["ramo"]): x
           for x in csv.DictReader(open(os.path.join(RES, "torque", "refino", "refino.csv")))}
    fig, axs = plt.subplots(2, 4, figsize=(LARG, 4.1), gridspec_kw={"height_ratios": [1.1, 1]})
    k = 0
    for fonte in ["1A 0535+262", "Swift J0243.6+6124"]:
        for n, rot in (("GL79", "GL79"), ("lin", "linear")):
            ax, bx = axs[0, k], axs[1, k]
            z = np.load(os.path.join(RES, "torque", "refino", f"perfil_fino_B_{CHAVE[fonte]}_{n}_alto-mu.npz"))
            c = z["c"] - np.min(z["c"])
            B = z["lmu"] + LB
            ax.contourf(B, z["llam"], c, levels=[0, 2.30], colors=[COR[fonte]], alpha=0.85)
            ax.contourf(B, z["llam"], c, levels=[2.30, 6.18], colors=[COR[fonte]], alpha=0.35)
            ax.contour(B, z["llam"], c, levels=[2.30, 6.18], colors="k", linewidths=0.5)
            r = ref[(fonte, n, "B", "alto-mu")]
            b0, l0 = float(r["log_mu"]) + LB, float(r["log_lam"])
            ax.errorbar(b0, l0, xerr=[[b0 - float(r["mu_1d68_lo"]) - LB], [float(r["mu_1d68_hi"]) + LB - b0]],
                        yerr=[[l0 - float(r["lam_1d68_lo"])], [float(r["lam_1d68_hi"]) - l0]], fmt="k+", ms=4,
                        elinewidth=0.7, capsize=1.5)
            jj, ii = np.where(c <= 9)
            x0, x1 = B[ii.min()] - 0.02, B[ii.max()] + 0.02
            ax.set_xlim(x0, x1)
            y0, y1 = z["llam"][jj.min()] - 0.004, z["llam"][jj.max()] + 0.004
            ax.set_ylim(y0, y1)
            ax.set_title(f"({'abcd'[k]}) {fonte}\n{rot} torque")
            ax.xaxis.set_major_locator(MaxNLocator(3, steps=[1, 5, 10]))
            ax.yaxis.set_major_locator(MaxNLocator(6, steps=[1, 2, 5, 10]))
            ax.xaxis.set_minor_locator(AutoMinorLocator(5))
            bx.xaxis.set_major_locator(MultipleLocator(1))
            bx.yaxis.set_major_locator(MultipleLocator(20))
            ax.set_xlabel(r"$\log B_{\rm dip}$ (G)")
            bx.text(0.04, 0.05, f"({'efgh'[k]})", transform=bx.transAxes)
            # perfis 1D na faixa toda (grade grossa)
            a = np.load(os.path.join(RES, "torque", f"perfil_A_{CHAVE[fonte]}_{n}.npz"))
            b = np.load(os.path.join(RES, "torque", f"perfil_B_{CHAVE[fonte]}_{n}.npz"))
            cb = b["c"].min(axis=0)
            bx.plot(b["lmu"] + LB, cb - cb.min(), color=COR[fonte], lw=1.4, label="fit B (all points, $\\lambda$ free)")
            bx.plot(a["lmu"] + LB, a["c"] - a["c"].min(), color="0.25", lw=1.0, ls=(0, (4, 2)),
                    label="fit A ($L\\geq0.3L_{\\max}$, $\\lambda=1$)")
            baixo = ref.get((fonte, n, "B", "baixo-mu"))
            if baixo and baixo.get("log_mu"):
                xc = float(baixo["log_mu"]) + LB
                bx.axvline(xc, color="0.4", lw=0.6, ls=":")
            bx.axvspan(x0, x1, color="0.85", lw=0, zorder=0)
            bx.set_xlim(11.0, 14.6)
            bx.set_ylim(-3, 100)
            bx.set_xlabel(r"$\log B_{\rm dip}$ (G)")
            if k == 0:
                ax.set_ylabel(r"$\log\lambda$")
                bx.set_ylabel(r"$\Delta(-2\ln\mathcal{L})$")
            k += 1
    h = [Line2D([], [], color="0.45", lw=1.4, label=r"fit B (all data, $\lambda$ free; colour of the source)"),
         Line2D([], [], color="0.25", lw=1.0, ls=(0, (4, 2)), label=r"fit A ($L\geq0.3L_{\max}$, $\lambda=1$)"),
         Line2D([], [], color="0.4", lw=0.8, ls=":", label="boundary between the solutions of fit B")]
    fig.legend(handles=h, loc="outside lower center", ncol=3, frameon=False, handlelength=2.2, columnspacing=1.2,
               handletextpad=0.5)
    confere(fig, "fig_contours")
    fig.savefig(os.path.join(FIG, "fig_contours.pdf"))
    plt.close(fig)


NOME_N = {"GL79": "GL79", "lin": "linear"}


def tab_torque():
    """Tabela 7: os dois ajustes, com os valores da grade fina (torque_refino.py) onde existem (ajuste A nas
    quatro fontes; ajuste B na 1A 0535+262 e na Swift J0243.6+6124) e os de torque_ajuste.py (perfil contínuo
    em (s, s0), grade de 0,01 dex em mu e 0,02 em lam) no ajuste B da 4U 0115+63 e da V 0332+53."""
    gl = {(x["fonte"], x["torque"], x["ajuste"], x["ramo"]): x
          for x in csv.DictReader(open(os.path.join(RES, "torque", "ajuste_global.csv")))}
    fi = {(x["fonte"], x["torque"], x["ajuste"], x["ramo"]): x
          for x in csv.DictReader(open(os.path.join(RES, "torque", "refino", "refino.csv")))}

    def marca(v, flag):
        return "${" + v + "}^{\\rm e}$" if flag else "$" + v + "$"

    def cel(f, n, aj, ramo):
        """(texto do campo, -2lnL, lam) da solução: da grade fina se as duas soluções do ajuste foram refinadas,
        senão das duas da grade grossa (para que Delta_high compare valores da mesma grade)."""
        r = fi.get((f, n, aj, ramo))
        outra = fi.get((f, n, aj, "alto-mu" if ramo == "baixo-mu" else "baixo-mu"))
        if r and r.get("m2lnL") and outra and outra.get("m2lnL"):
            b = 10 ** (float(r["log_mu"]) + LB)
            flag = r.get("sem_minimo_interior") == "True" or r.get("borda") == "True"
            return marca(e(b), flag), float(r["m2lnL"]), 10 ** float(r["log_lam"] or 0)
        x = gl[(f, n, aj, ramo)]
        return (marca(e(float(x['B_dip_G'])), x["na_borda"] == "True"),
                float(x["m2lnL"]), float(x["lam"]))

    linhas = []
    for f in ORDEM:
        for k, n in enumerate(("GL79", "lin")):
            nA = gl[(f, n, "A", "baixo-mu")]["N"]
            nB = gl[(f, n, "B", "baixo-mu")]["N"]
            aL, mAL, _ = cel(f, n, "A", "baixo-mu")
            aH, mAH, _ = cel(f, n, "A", "alto-mu")
            bL, mBL, lL = cel(f, n, "B", "baixo-mu")
            bH, mBH, lH = cel(f, n, "B", "alto-mu")
            lam = lH if mBH <= mBL else lL
            nome = f if k == 0 else ""
            linhas.append(rf"{nome} & {NOME_N[n]} & {nA} & {aL} & {aH} & ${mAH - mAL:+.1f}$ & {nB} & {bL} & {bH} & "
                          rf"{lam:.2f} & ${mBH - mBL:+.1f}$ \\")
    cab = r"""\begin{table*}
\centering
\small
\caption{Likelihood fits of the spin-up rate as a function of luminosity (equations~\ref{eq:gl}--\ref{eq:like};
Section~\ref{sec:fitres}). Fit A uses the measurements with $L\geq0.3L_{\max}$ and the nominal luminosity scale
($\Kbol=2$, Gaia distance, $\lambda=1$); fit B uses all measurements with a MAXI detection at $\geq3\sigma$ and
leaves $\lambda$ free. For each fit both solutions are given: the low-$\mu$ solution (low-fastness regime) and the
high-$\mu$ solution (near $\omega_{\rm c}$), separated at the $\mu$ that maximizes the model $\nudot$ at the median
luminosity; $\Delta_{\rm high}$ is $-2\ln\mathcal{L}$ of the high-$\mu$ minus that of the low-$\mu$ solution
(negative: high $\mu$ preferred). The additional-scatter parameters are minimized continuously at each
$(\mu,\lambda)$. Values come from the fine grid of Section~\ref{sec:like} for fit~A (except in 4U~0115+63, where its
two solutions meet at their boundary) and for fit~B of 1A~0535+262 and \swj{}; the other values come from the
coarse grid. Uncertainties in fit~B are given in Table~\ref{tab:fitB}. Fields assume $\xi=0.5$, $M=1.4\,{\rm M}_\odot$, $R=12$\,km and
$I=10^{45}$\,g\,cm$^2$. $^{\rm e}$No interior minimum: the best point of that solution lies at the boundary with the
other solution or at the edge of the grid in $\mu$ or $\lambda$ ($\pm0.8$\,dex). The linear torque spins the star
down for $\omega>1$.}
\label{tab:torque}
\begin{tabular}{llccccccccc}
\hline
 & & \multicolumn{4}{c}{Fit A ($L\geq0.3L_{\max}$, $\lambda=1$)} & \multicolumn{5}{c}{Fit B (all points, $\lambda$ free)} \\
Source & $n(\omega)$ & $N$ & $\Bdip$ low $\mu$ (G) & $\Bdip$ high $\mu$ (G) & $\Delta_{\rm high}$ & $N$ & $\Bdip$ low $\mu$ (G) & $\Bdip$ high $\mu$ (G) & $\lambda$ (pref.) & $\Delta_{\rm high}$ \\
\hline
"""
    open(os.path.join(TAB, "tab_torque.tex"), "w").write(cab + "\n".join(linhas).replace("Swift J0243.6+6124", r"\swj{}")
                                                         + "\n\\hline\n\\end{tabular}\n\\end{table*}\n")


def tab_fitB():
    """Ajuste B, solução de mu alto (o único mínimo local) da 1A 0535+262 e da Swift J0243.6+6124: intervalos de
    perfil 1D, regiões conjuntas e o deslocamento com cada hipótese externa (torque_refino.py)."""
    fi = {(x["fonte"], x["torque"], x["ajuste"], x["ramo"]): x
          for x in csv.DictReader(open(os.path.join(RES, "torque", "refino", "refino.csv")))}
    ex = {}
    for x in csv.DictReader(open(os.path.join(RES, "torque", "refino", "externos.csv"))):
        ex[(x["fonte"], x["torque"], x["variante"])] = np.log10(float(x["B_dip_G"]))
    linhas = []
    for f in ("1A 0535+262", "Swift J0243.6+6124"):
        for k, n in enumerate(("GL79", "lin")):
            r = fi[(f, n, "B", "alto-mu")]
            b = float(r["log_mu"]) + LB
            q = lambda c: float(r[c]) + LB  # noqa: E731
            l0 = float(r["log_lam"])
            d = {v: ex[(f, n, v)] - ex[(f, n, "fiducial")] for v in ("xi = 1", "I = 1.43e45", "M = 1.1", "M = 2.0",
                                                                    "R = 11 km", "R = 13 km")}
            nome = (r"\swj{}" if f.startswith("Swift") else f) if k == 0 else ""
            ud = lambda x, lo, hi: rf"${x}^{{{hi:+.3f}}}_{{{lo:+.3f}}}$"  # noqa: E731
            linhas.append(
                rf"{nome} & {NOME_N[n]} & " + ud(f"{b:.3f}", q('mu_1d68_lo') - b, q('mu_1d68_hi') - b) + " & "
                + ud("", q('mu_2d_68_lo') - b, q('mu_2d_68_hi') - b) + " & " + ud("", q('mu_2d_95_lo') - b, q('mu_2d_95_hi') - b)
                + " & " + ud(f"{l0:.3f}", float(r['lam_1d68_lo']) - l0, float(r['lam_1d68_hi']) - l0)
                + rf" & ${d['xi = 1']:+.2f}$ & ${d['I = 1.43e45']:+.2f}$ & ${d['M = 1.1']:+.2f}$/${d['M = 2.0']:+.2f}$ & "
                  rf"${d['R = 11 km']:+.2f}$/${d['R = 13 km']:+.2f}$ \\")
    cab = r"""\begin{table*}
\centering
\footnotesize
\caption{Uncertainties in fit B for the high-$\mu$ solution, the only local minimum of $-2\ln\mathcal{L}$ in
1A~0535+262 and \swj{} (Section~\ref{sec:syst}). Three kinds of uncertainty are listed separately, as offsets in
dex from the best-fitting value. Profile (superscripts and subscripts of the best-fitting value): interval $\Delta(-2\ln\mathcal{L})\leq1$ of the one-dimensional profile
likelihood (68 per cent for one parameter), minimizing over all other fitted parameters. Joint: extent in
$\log\Bdip$ of the joint region in $(\mu,\lambda)$ with $\Delta(-2\ln\mathcal{L})\leq2.30$ and 6.18 (68.3 and 95.4 per cent for two
parameters; Fig.~\ref{fig:contours}). External: change in the best-fitting $\log\Bdip$ when one fixed parameter is changed
from its fiducial value ($\xi=0.5$, $I=10^{45}$\,g\,cm$^2$, $M=1.4\,{\rm M}_\odot$, $R=12$\,km) and the fit is
repeated; the minimum of $-2\ln\mathcal{L}$ does not change in any of these refits, so the data do not
constrain these parameters.}
\label{tab:fitB}
\setlength{\tabcolsep}{4pt}
\renewcommand{\arraystretch}{1.45}
\begin{tabular}{llcccccccc}
\hline
 & & \multicolumn{3}{c}{$\log\Bdip$ (G)} & $\log\lambda$ & \multicolumn{4}{c}{External: $\Delta\log\Bdip$} \\
Source & $n(\omega)$ & best and profile & joint 68\% & joint 95\% & best and profile & $\xi=1$ & $I=1.43\times10^{45}$ & $M=1.1/2.0\,{\rm M}_\odot$ & $R=11/13$\,km \\
\hline
"""
    open(os.path.join(TAB, "tab_fitB.tex"), "w").write(cab + "\n".join(linhas) + "\n\\hline\n\\end{tabular}\n\\end{table*}\n")


if __name__ == "__main__":
    resumo = tab_coverage()
    for f in ORDEM:
        print(f, resumo[f])
    tab_kbol()
    fig_kbol()
    # tab_compilation()  # só na versão submetida (as transições saíram na revisão 1)
    fig_coverage(resumo)
    fig_consistency()
    for f in ("Swift J0243.6+6124", "1A 0535+262"):
        print("envoltória L_eq (Delta>=4)", f, "%.3g %.3g" % envoltoria(f))
    fig_contours()
    tab_torque()
    tab_fitB()
