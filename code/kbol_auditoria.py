"""Auditoria da calibração de K_bol e faixas adotadas (revisão 1 do paper; referee, item 5). Uso:

    python kbol_auditoria.py <resultados>

Escreve em <resultados>/torque/:
  kbol_auditado.csv   uma linha por medida publicada, com todos os estimadores e diagnósticos
  kbol_faixas.json    faixas de K_bol por fonte e regime, pela regra abaixo (copiadas à mão em indice.py)
  kbol_auditoria.txt  resumo legível

Definição. O que se calibra é K = F_bb / F_MAXI: o fluxo publicado para uma observação, na banda mais larga dada
pelos autores, dividido pelo fluxo MAXI/GSC 2-20 keV da mesma época, convertido de contagens para energia pela
taxa do Caranguejo (F_Crab(2-20) = 3,0e-8 erg/cm2/s). É o fator que leva a escala MAXI usada nos ajustes de
torque (L = 4 pi d^2 K F_MAXI) ao fluxo de banda larga. Não é a correção bolométrica física F_bol/F(2-20):
  K = [F_bb / F_bol] x [F_bol / F_2-20] x [F_2-20 / F_MAXI],
com F_bb/F_bol <= 1 (banda finita) e F_2-20/F_MAXI o erro da conversão pelo Caranguejo, que passa de 1 para
espectros mais duros que o dele. Este último fator é estimado aqui pela conversão banda a banda (2-4, 4-10,
10-20 keV, cada uma pela taxa e pelo fluxo do Caranguejo na banda: lei de potência Gamma = 2,1,
N(1 keV) = 9,7 ph/cm2/s/keV); é uma correção de primeira ordem (ainda supõe espectro igual ao do Caranguejo
dentro de cada banda).

Diferenças em relação a reversao.kbol(), que gerou a calibração da versão submetida:
  1. Épocas: quando a compilação dá a MJD da observação entre parênteses (Cusumano+2016: "t=5.00 d após
     MJD 57188.24 (MJD 57193.24)"), usa essa MJD. reversao.kbol() descartava toda época com "após": as 22
     medidas Swift/BAT+XRT de Cusumano+2016 (1-150 keV, V 0332+53 em 2015) ficavam de fora. Nenhuma outra
     medida foi afetada (Caballero+2007 e as demais sem MJD são anteriores ao MAXI).
  2. Fluxo MAXI (estimador principal): para observações de menos de 1 d, interpolação linear no meio da
     observação entre os dois dias MAXI que o cercam; para observações mais longas, média ponderada sobre a
     observação; sem par que cerque o meio, média ponderada de +-1 d. Antes: média simples de +-1 d, que no
     declínio rápido da 1A 0535+262 (fluxo caindo ~40%/d) mistura dias de fluxo bem diferente. As médias de
     +-0,5, +-1 e +-2 d ficam como teste.
  3. Qualidade: 'ok' se o fluxo MAXI do estimador principal tem S/N >= 5; senão 'snr_baixo' ou 'sem_maxi'.
     Antes, medidas com fluxo MAXI <= 0 eram descartadas em silêncio e as de S/N baixo entravam.
  4. Regime, pela luminosidade nominal do MAXI (K = 2, distância do Gaia; a escala dos ajustes): 'pico' se
     L >= 0,3 L_max (o corte do ajuste A, que dá T1); 'baixa' se L <= 3 L_eq, nas fontes com reversão medida
     (T2 e teste de consistência); senão 'intermediario'.
  5. Faixa adotada por fonte e regime: intervalo central de 68% da mistura das medidas 'ok' do regime, cada uma
     com seu erro estatístico e um erro sistemático de SIS_K (calibração cruzada entre instrumentos e bandas,
     estimado pelos pares Swift/BAT+XRT x NuSTAR/INTEGRAL do mesmo dia na V 0332+53; ver o resumo).
"""
import csv
import json
import os
import re
import sys

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(AQUI, "resultados")
KPC = 3.0857e21
MAXI = {"4U 0115+63": "J0118+637", "V 0332+53": "J0334+531", "1A 0535+262": "J0538+263",
        "Swift J0243.6+6124": "J0243+614"}
CHAVE = {"4U 0115+63": "4u0115", "V 0332+53": "v0332", "1A 0535+262": "a0535", "Swift J0243.6+6124": "swiftj0243"}
SNR_MIN = 5.0
SIS_K = 0.12
# faixas da versão submetida (indice.py até 10/12/2026), só para comparação
K_SUBMETIDO = {("4U 0115+63", "pico"): (2.6, 3.0), ("V 0332+53", "pico"): (1.6, 2.0),
               ("1A 0535+262", "pico"): (2.6, 3.0), ("Swift J0243.6+6124", "pico"): (1.3, 1.6),
               ("1A 0535+262", "baixa"): (2.1, 2.5), ("Swift J0243.6+6124", "baixa"): (1.8, 2.6)}


def crab_banda(e0, e1, gamma=2.1, norm=9.7):
    """Fluxo de energia (erg/cm2/s) do Caranguejo em [e0, e1] keV."""
    a = 2 - gamma
    return norm * 1.602e-9 * (e1 ** a - e0 ** a) / a


F_CRAB = {"2-20": crab_banda(2, 20), "2-4": crab_banda(2, 4), "4-10": crab_banda(4, 10), "10-20": crab_banda(10, 20)}
BANDAS = (("2-4", 3), ("4-10", 5), ("10-20", 7))


sys.path.insert(0, AQUI)
from torque import CRAB_MAXI, ler_maxi  # noqa: E402  (curvas MAXI até MJD_MAX: MJD, 2-20, erro, 2-4, erro, ...)

# taxas medianas do Caranguejo nas sub-bandas, fixadas como CRAB_MAXI em torque.py (arquivos MAXI de 27/10/2026),
# para que um download posterior dê a mesma calibração
CRAB_MAXI_BANDAS = {"2-4": 2.1274465, "4-10": 1.181755, "10-20": 0.282516}
CRAB = ler_maxi("J0534+220")
R_CRAB = {"2-20": CRAB_MAXI, **CRAB_MAXI_BANDAS}
R_CRAB_Q = np.percentile(CRAB[CRAB[:, 1] > 0, 1], [16, 84])
K_CONV = F_CRAB["2-20"] / R_CRAB["2-20"]
CURVAS = {f: ler_maxi(n) for f, n in MAXI.items()}
PAR = {x["fonte"]: x for x in csv.DictReader(open(os.path.join(AQUI, "dados", "parametros_fontes.csv")))}
D_GAIA = {f: float(PAR[f]["d_kpc"]) for f in MAXI}
LMAX = {}
for _f, _k in CHAVE.items():
    _p = list(csv.DictReader(open(os.path.join(RES, "torque", f"pontos_{_k}.csv"))))
    LMAX[_f] = max(float(x["L"]) for x in _p if float(x["taxa_maxi"]) / float(x["sig_taxa"]) >= 3)
LEQ = {x["fonte"]: float(x["L_eq"]) for x in csv.DictReader(open(os.path.join(RES, "torque", "reversao.csv")))
       if float(x["L_eq"]) > 0}


def media(r, e):
    w = 1 / np.maximum(e, 1e-3) ** 2
    return np.sum(w * r) / w.sum(), 1 / np.sqrt(w.sum())


def janela(f, m0, m1, pad):
    """Média ponderada em [m0 - pad, m1 + pad]: fluxo, erro, n de dias, fluxo pela conversão banda a banda."""
    m = CURVAS[f]
    s = (m[:, 0] >= m0 - pad) & (m[:, 0] <= m1 + pad)
    if not s.any():
        return np.nan, np.nan, 0, np.nan
    mu, emu = media(m[s, 1], m[s, 2])
    fb = sum(media(m[s, j], m[s, j + 1])[0] * F_CRAB[b] / R_CRAB[b] for b, j in BANDAS)
    return mu * K_CONV, emu * K_CONV, int(s.sum()), fb


def principal(f, m0, m1):
    """Estimador principal do fluxo MAXI (ver o item 2 do cabeçalho): fluxo, erro, método, fluxo por bandas."""
    m = CURVAS[f]
    if m1 - m0 >= 1:
        F, eF, n, fb = janela(f, m0, m1, 0.0)
        if n:
            return F, eF, "média na observação", fb
    else:
        t = 0.5 * (m0 + m1)
        a = m[(m[:, 0] <= t) & (m[:, 0] > t - 1)]
        b = m[(m[:, 0] > t) & (m[:, 0] < t + 1)]
        if len(a) and len(b):
            a, b = a[-1], b[0]
            w = (t - a[0]) / (b[0] - a[0])
            F = ((1 - w) * a[1] + w * b[1]) * K_CONV
            eF = np.hypot((1 - w) * a[2], w * b[2]) * K_CONV
            fb = sum(((1 - w) * a[j] + w * b[j]) * F_CRAB[bd] / R_CRAB[bd] for bd, j in BANDAS)
            return F, eF, "interpolação", fb
    F, eF, n, fb = janela(f, m0, m1, 1.0)
    return F, eF, ("média +-1 d" if n else "sem MAXI"), fb


def epoca(texto):
    """(m0, m1) da observação. Prefere a MJD entre parênteses; depois 'MJD a-b' ou 'MJD a'."""
    p = re.search(r"\(MJD\s*~?(\d{5}(?:\.\d+)?)\)", texto)
    if p:
        v = float(p.group(1))
        return v, v
    mm = re.findall(r"MJD\s*~?(\d{5}(?:\.\d+)?)(?:\s*-\s*(\d{5}(?:\.\d+)?))?", texto)
    if not mm:
        return None
    a, b = mm[0]
    return float(a), float(b) if b else float(a)


def entradas():
    vistos = set()
    for x in csv.DictReader(open(os.path.join(AQUI, "dados", "literatura", "linhas_ciclotronicas.csv"))):
        f = x["fonte"]
        if f not in MAXI or not x["L_na_medida_erg_s"].strip():
            continue
        ep = epoca(x["epoca"])
        if ep is None:
            continue
        try:
            L = float(x["L_na_medida_erg_s"].replace("~", ""))
            du = float(x["d_usada_kpc"].split()[0])
        except ValueError:
            continue
        chave = (f, x["ref"], round(ep[0], 1))
        if chave in vistos:
            continue
        vistos.add(chave)
        yield dict(fonte=f, ref=x["ref"], instrumento=x["instrumento"], banda=x["banda_L"], m0=ep[0], m1=ep[1],
                   L_lit=L, d_lit=du, antes="após" not in x["epoca"])
    # Swift J0243: as duas medidas de banda larga datadas que reversao.kbol() acrescenta à mão
    for ref, ins, banda, L, du, m0, m1 in (("Wilson-Hodge+2018", "NuSTAR (escalado ao GBM)", "3-70 keV", 2.8e38, 7.0, 58098, 58105),
                                           ("Jaisawal+2018", "NuSTAR", "3-70 keV", 5.1e37, 7.0, 58031, 58031)):
        yield dict(fonte="Swift J0243.6+6124", ref=ref, instrumento=ins, banda=banda, m0=m0, m1=m1, L_lit=L,
                   d_lit=du, antes=True)


def regime(f, L):
    if not np.isfinite(L) or L <= 0:
        return ""
    if L >= 0.3 * LMAX[f]:
        return "pico"
    if f in LEQ and L <= 3 * LEQ[f]:
        return "baixa"
    return "intermediario"


def auditar():
    out = []
    for x in entradas():
        f = x["fonte"]
        F_lit = x["L_lit"] / (4 * np.pi * (x["d_lit"] * KPC) ** 2)
        F, eF, metodo, fb = principal(f, x["m0"], x["m1"])
        j05, j1, j2 = (janela(f, x["m0"], x["m1"], p) for p in (0.5, 1.0, 2.0))
        m = CURVAS[f]
        s1 = (m[:, 0] >= x["m0"] - 1) & (m[:, 0] <= x["m1"] + 1)
        F_simples = float(np.mean(m[s1, 1])) * K_CONV if s1.any() else np.nan
        snr = F / eF if np.isfinite(F) else np.nan
        q = "sem_maxi" if not np.isfinite(F) else ("snr_baixo" if snr < SNR_MIN else "ok")
        L_nom = 4 * np.pi * (D_GAIA[f] * KPC) ** 2 * 2 * F

        def k(Fm):
            return F_lit / Fm if np.isfinite(Fm) and Fm != 0 else np.nan

        out.append(dict(fonte=f, ref=x["ref"], instrumento=x["instrumento"], banda=x["banda"],
                        mjd=round(0.5 * (x["m0"] + x["m1"]), 3),
                        na_versao_submetida=bool(x["antes"] and np.isfinite(F_simples) and F_simples > 0),
                        F_lit=F_lit, L_lit_gaia=F_lit * 4 * np.pi * (D_GAIA[f] * KPC) ** 2,
                        metodo_maxi=metodo, F_maxi=F, eF_maxi=eF, snr_maxi=snr, n_dias_1d=j1[2],
                        K=k(F), eK=k(F) * eF / F if np.isfinite(F) else np.nan,
                        K_submetido=k(F_simples), K_media_0p5d=k(j05[0]), K_media_1d=k(j1[0]), K_media_2d=k(j2[0]),
                        K_conv_bandas=k(fb), fator_conv=fb / F if np.isfinite(F) else np.nan,
                        L_nominal=L_nom, L_sobre_Lmax=L_nom / LMAX[f],
                        L_sobre_Leq=L_nom / LEQ[f] if f in LEQ else np.nan,
                        regime=regime(f, L_nom), qualidade=q))
    out.sort(key=lambda r: (list(MAXI).index(r["fonte"]), r["mjd"]))
    return out


def faixa(medidas, n=400000, semente=1):
    """Intervalo central de 68% da mistura das medidas, cada uma log-normal com erro estatístico (+) SIS_K."""
    r = np.random.default_rng(semente)
    k = np.array([m["K"] for m in medidas])
    s = np.hypot(np.array([m["eK"] for m in medidas]) / k, SIS_K)
    i = r.integers(0, k.size, n)
    v = k[i] * np.exp(r.normal(0, s[i]))
    return tuple(float(x) for x in np.percentile(v, [16, 84]))


def main():
    out = auditar()
    with open(os.path.join(RES, "torque", "kbol_auditado.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    ok = [r for r in out if r["qualidade"] == "ok"]
    # calibração cruzada: pares de referências diferentes no mesmo dia
    pares = []
    for i, r in enumerate(ok):
        for s in ok[i + 1:]:
            if r["fonte"] == s["fonte"] and r["ref"] != s["ref"] and abs(r["mjd"] - s["mjd"]) < 1.5:
                pares.append((r, s, np.log(s["K"] / r["K"])))
    lr = np.array([p[2] for p in pares])
    faixas = {}
    for f in MAXI:
        for reg in ("pico", "baixa"):
            s = [r for r in ok if r["fonte"] == f and r["regime"] == reg]
            if s:
                faixas.setdefault(f, {})[reg] = dict(faixa=[round(v, 2) for v in faixa(s)], n=len(s),
                                                     medidas=[f"{m['ref']} {m['mjd']}" for m in s])
    json.dump(dict(regra=f"68% central da mistura das medidas 'ok' do regime; erro de cada uma = estatístico (+) {SIS_K}",
                   sis_k=SIS_K, faixas=faixas), open(os.path.join(RES, "torque", "kbol_faixas.json"), "w"),
              indent=1, ensure_ascii=False)

    L = [f"Caranguejo: taxa 2-20 keV mediana {R_CRAB['2-20']:.3f} (16-84%: {R_CRAB_Q[0]:.3f}-{R_CRAB_Q[1]:.3f}, "
         f"+-{50 * (R_CRAB_Q[1] - R_CRAB_Q[0]) / R_CRAB['2-20']:.1f}%); F(2-20) = {F_CRAB['2-20']:.3e}",
         "L_max nominal: " + ", ".join(f"{f} {LMAX[f]:.2e}" for f in MAXI),
         "L_eq nominal: " + ", ".join(f"{f} {LEQ[f]:.2e}" for f in LEQ), "",
         "fonte       ref               MJD      sub método           S/N    K     erro  | submet ±0.5d ±1d   ±2d   "
         "| bandas fconv | L/Lmax L/Leq regime qualidade"]
    for r in out:
        L.append(f"{r['fonte'][:11]:11s} {r['ref'][:17]:17s} {r['mjd']:9.2f} {' s ' if r['na_versao_submetida'] else ' N '}"
                 f"{r['metodo_maxi'][:16]:16s} {r['snr_maxi']:6.1f} {r['K']:5.2f} {r['eK']:5.2f} | {r['K_submetido']:5.2f}"
                 f" {r['K_media_0p5d']:5.2f} {r['K_media_1d']:5.2f} {r['K_media_2d']:5.2f} | {r['K_conv_bandas']:5.2f}"
                 f" {r['fator_conv']:5.2f} | {r['L_sobre_Lmax']:5.2f} {r['L_sobre_Leq']:6.2f} {r['regime']:13s}"
                 f" {r['qualidade']}")
    L.append(f"\nPares no mesmo dia (|dMJD| < 1,5 d), só 'ok':")
    for r, s, x in pares:
        L.append(f"  {r['fonte']} {r['ref']} {r['mjd']:.2f} K={r['K']:.2f} | {s['ref']} {s['mjd']:.2f} K={s['K']:.2f}"
                 f"  razão {np.exp(x):.2f}")
    if lr.size > 1:
        L.append(f"  ln(razão): média {lr.mean():+.3f}, desvio {lr.std(ddof=1):.3f} -> por medida "
                 f"{lr.std(ddof=1) / np.sqrt(2):.3f} (adotado SIS_K = {SIS_K})")
    L.append("\nPor fonte e regime (só 'ok'): n, mín-máx, mediana; fator de conversão (bandas/única) mín-máx; "
             "faixa nova; faixa da versão submetida")
    for f in MAXI:
        for reg in ("pico", "baixa", "intermediario"):
            s = [r for r in ok if r["fonte"] == f and r["regime"] == reg]
            if not s:
                continue
            k = np.array([r["K"] for r in s])
            fc = np.array([r["fator_conv"] for r in s])
            nova = faixas.get(f, {}).get(reg, {}).get("faixa")
            L.append(f"  {f:19s} {reg:13s} n={k.size:2d} K {k.min():.2f}-{k.max():.2f} med {np.median(k):.2f} "
                     f"| conv {fc.min():.2f}-{fc.max():.2f} | nova {nova} | submetida {K_SUBMETIDO.get((f, reg))}")
    fc = np.array([r["fator_conv"] for r in ok])
    kb = np.array([r["K_conv_bandas"] for r in ok])
    L.append(f"\nFator de conversão F(bandas)/F(única), todas as medidas 'ok': {fc.min():.2f}-{fc.max():.2f} "
             f"(mediana {np.median(fc):.2f}). K com conversão por bandas: {kb.min():.2f}-{kb.max():.2f}; "
             f"abaixo de 1: {sum(kb < 1)}")
    neg = [r for r in out if r["qualidade"] != "ok"]
    L.append("Fora ('sem_maxi' ou 'snr_baixo'): " + "; ".join(f"{r['fonte']} {r['ref']} {r['mjd']:.2f} "
                                                              f"({r['qualidade']}, K={r['K']:.2f})" for r in neg
                                                              if r["mjd"] > 55050))
    txt = "\n".join(L)
    open(os.path.join(RES, "torque", "kbol_auditoria.txt"), "w").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
