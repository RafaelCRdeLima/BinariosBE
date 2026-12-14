"""Revisão 1 do paper (item 9 do referee): resolução numérica dos ajustes de torque,
intervalos de perfil, regiões conjuntas e variação com as hipóteses externas, separados. Uso:

    python torque_refino.py <resultados> [--fontes=a0535,swiftj0243] [--passo=0.002] [--sem-externos]

Lê os perfis grossos de torque_ajuste.py (perfil_A_*.npz, perfil_B_*.npz) só para achar as duas soluções e
escreve em <resultados>/torque/refino/:
  perfil_fino_A_<fonte>_<torque>_<ramo>.npz   lmu, c (-2 ln L), c_grade (com (s, s0) na grade antiga)
  perfil_fino_B_<fonte>_<torque>_<ramo>.npz   lmu, llam, c (2D), c_grade
  refino.csv      por fonte, torque, ajuste e solução: mínimo, Delta para a outra solução, intervalos de perfil
                  1D (Delta = 1 e 3,84) em log mu e log lam, extensão das regiões conjuntas (Delta = 2,30 e
                  6,18, 68 e 95% para dois parâmetros) e os valores da grade antiga
  externos.csv    ajuste B refeito no mínimo de cada solução com uma hipótese externa trocada de cada vez
                  (xi = 1; I = 1,43e45; M = 1,1 e 2,0; R = 11 e 13 km)
  resumo.txt

Diferenças em relação a torque_ajuste.py:
  - em cada nó, (s, s0) são minimizados de forma contínua (L-BFGS-B com gradiente analítico, partindo do
    melhor ponto da grade antiga de 37 x 15 valores, com os mesmos limites), e não só na grade;
  - grade de (log mu, log lam) com passo de 0,002 dex (antes 0,01 e 0,02) numa janela em torno de cada
    solução, ampliada até a região Delta <= 12 não tocar a borda;
  - intervalos pela interpolação linear do cruzamento do perfil com o nível, e não pelo último nó aceito.
"""
import csv
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
from torque import GBM, MSOL, I, M, R, XI  # noqa: E402
from torque_ajuste import PRESCR, S0_FRAC, S_GRADE, dados, lmu_pico, modelo  # noqa: E402

RES = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else os.path.join(AQUI, "resultados")
SAIDA = os.path.join(RES, "torque", "refino")
os.makedirs(SAIDA, exist_ok=True)
FONTES = next((a.split("=")[1].split(",") for a in sys.argv if a.startswith("--fontes=")),
              ["4u0115", "v0332", "a0535", "swiftj0243"])
# ajuste B: só onde lam é restrito pelos dados (na 4U 0115+63 e na V 0332+53 o lam de melhor ajuste fica na
# borda da grade grossa, +-0,8 dex, e o texto não usa o ajuste B dessas fontes)
FONTES_B = ["a0535", "swiftj0243"]
PASSO = float(next((a.split("=")[1] for a in sys.argv if a.startswith("--passo=")), 0.002))
NOME = {v[0]: k for k, v in GBM.items()}
NIVEIS = {"1d_68": 1.0, "1d_95": 3.84, "2d_68": 2.30, "2d_95": 6.18}
LMU_GROSSO = np.arange(26.0, 33.5, 0.01)


class Perfil:
    """-2 ln L minimizado em (s, s0) para um conjunto de dados e uma prescrição; par = (m_, r_, i_, xi_)."""

    def __init__(self, d, n, **par):
        self.d, self.n, self.par = d, n, par
        self.s0ref = np.median(np.abs(d["nd"]))
        ls = np.log(np.maximum(S_GRADE, 1e-4) ** 2)
        ls0 = np.log(np.maximum(S0_FRAC, 1e-5) ** 2 * self.s0ref ** 2)
        self.grade = np.array([(a, b) for a in ls for b in ls0])
        self.lim = [(ls.min(), ls.max()), (ls0.min(), ls0.max())]

    def termos(self, lmu, lam):
        d = self.d
        m = modelo(lmu, d["L"], d["nu"], self.n, lam, **self.par)
        dm = (modelo(lmu, d["L"] * 1.01, d["nu"], self.n, lam, **self.par) - m) / np.log(1.01)
        return m ** 2, d["sig"] ** 2 + (dm * d["sL"]) ** 2, (d["nd"] - m) ** 2

    @staticmethod
    def f(x, m2, base, r2):
        a, b = np.exp(x)
        v = base + a * m2 + b
        g = 1 / v - r2 / v ** 2
        return np.sum(r2 / v + np.log(v)), np.array([a * np.sum(g * m2), b * np.sum(g)])

    def __call__(self, lmu, lam):
        """(valor contínuo, valor na grade antiga)."""
        m2, base, r2 = self.termos(lmu, lam)
        a, b = np.exp(self.grade[:, 0])[:, None], np.exp(self.grade[:, 1])[:, None]
        v = base[None, :] + a * m2[None, :] + b
        fg = np.sum(r2[None, :] / v + np.log(v), axis=1)
        k = int(np.argmin(fg))
        r = minimize(self.f, self.grade[k], args=(m2, base, r2), jac=True, method="L-BFGS-B", bounds=self.lim)
        return min(float(r.fun), float(fg[k])), float(fg[k])


def cruzamentos(x, y, nivel):
    """Extremos do conjunto y <= nivel em x, com interpolação linear nas bordas; None se toca a borda."""
    ok = np.where(y <= nivel)[0]
    if ok.size == 0:
        return np.nan, np.nan, True
    i0, i1 = ok.min(), ok.max()
    borda = i0 == 0 or i1 == x.size - 1

    def interp(i, j):
        if not (np.isfinite(y[i]) and np.isfinite(y[j])) or y[j] == y[i]:
            return x[i]
        return x[i] + (nivel - y[i]) * (x[j] - x[i]) / (y[j] - y[i])

    lo = x[i0] if i0 == 0 else interp(i0, i0 - 1)
    hi = x[i1] if i1 == x.size - 1 else interp(i1, i1 + 1)
    return lo, hi, borda


def lado_do_corte(lmu, cortes_lam, ramo):
    return lmu < cortes_lam if ramo == "baixo-mu" else lmu >= cortes_lam


def ajuste_a(fonte_k, nome_n):
    """Ajuste A (lam = 1), perfil 1D fino em log mu em torno de cada solução."""
    f = NOME[fonte_k]
    par = {x["fonte"]: x for x in csv.DictReader(open(os.path.join(AQUI, "dados", "parametros_fontes.csv")))}
    d = dados(f, float(par[f]["d_kpc"]), 0.3, 0.0)
    P = Perfil(d, PRESCR[nome_n])
    z = np.load(os.path.join(RES, "torque", f"perfil_A_{fonte_k}_{nome_n}.npz"))
    lmu, c, corte = z["lmu"], z["c"], float(z["corte"])
    out = {}
    for ramo in ("baixo-mu", "alto-mu"):
        mask = lado_do_corte(lmu, corte, ramo)
        if mask.sum() < 3 or not np.isfinite(np.where(mask, c, np.inf)).any():
            continue
        cc = np.where(mask, c, np.inf)
        i = int(np.argmin(cc))
        if i in (np.where(mask)[0].min(), np.where(mask)[0].max()):
            out[ramo] = dict(na_borda_grossa=True, lmu_grosso=float(lmu[i]))
            continue
        ok = np.where(cc <= cc[i] + 20)[0]
        a, b = lmu[max(ok.min() - 2, 0)], lmu[min(ok.max() + 2, lmu.size - 1)]
        if ramo == "baixo-mu":
            b = min(b, corte - 1e-6)
        else:
            a = max(a, corte)
        xs = np.arange(a, b + 1e-9, PASSO / 4)
        v = np.array([P(x, 1.0) for x in xs])
        np.savez(os.path.join(SAIDA, f"perfil_fino_A_{fonte_k}_{nome_n}_{ramo}.npz"), lmu=xs, c=v[:, 0], c_grade=v[:, 1])
        k = int(np.argmin(v[:, 0]))
        no_corte = (ramo == "baixo-mu" and k == xs.size - 1) or (ramo == "alto-mu" and k == 0)
        out[ramo] = dict(lmu=xs, c=v[:, 0], c_grade=v[:, 1], lmu_grosso=float(lmu[i]), m_grosso=float(cc[i]),
                         no_corte=bool(no_corte),
                         lo_grosso=float(lmu[cc <= cc[i] + 1].min()), hi_grosso=float(lmu[cc <= cc[i] + 1].max()))
    return out


def ajuste_b(fonte_k, nome_n):
    """Ajuste B (lam livre), perfil 2D fino em (log mu, log lam) em torno de cada solução."""
    f = NOME[fonte_k]
    par = {x["fonte"]: x for x in csv.DictReader(open(os.path.join(AQUI, "dados", "parametros_fontes.csv")))}
    d = dados(f, float(par[f]["d_kpc"]), 0.0, 3.0)
    n = PRESCR[nome_n]
    P = Perfil(d, n)
    z = np.load(os.path.join(RES, "torque", f"perfil_B_{fonte_k}_{nome_n}.npz"))
    lmu, llam, c, cortes = z["lmu"], z["llam"], z["c"], z["cortes"]
    out = {}
    for ramo in ("baixo-mu", "alto-mu"):
        mask = lado_do_corte(lmu[None, :], cortes[:, None], ramo)
        cc = np.where(mask, c, np.inf)
        if not np.isfinite(cc).any():
            continue
        j, i = np.unravel_index(np.argmin(cc), cc.shape)
        info = dict(lmu_grosso=float(lmu[i]), llam_grosso=float(llam[j]), m_grosso=float(cc[j, i]))
        # na grade grossa, o mínimo do ramo encosta no corte entre os ramos? Então não é um mínimo local, e
        # só se refina uma janela pequena em torno dele (o valor no corte); a janela não é ampliada
        viz = cc[max(j - 1, 0):j + 2, max(i - 1, 0):i + 2]
        no_corte_grosso = bool(np.isinf(viz).any())
        if no_corte_grosso:
            win = [llam[j] - 0.03, llam[j] + 0.03, lmu[i] - 0.04, lmu[i] + 0.04]
        else:
            jj, ii = np.where(cc <= cc[j, i] + 20)
            win = [llam[jj.min()] - 0.03, llam[jj.max()] + 0.03, lmu[ii.min()] - 0.04, lmu[ii.max()] + 0.04]
        for tentativa in range(1 if no_corte_grosso else 4):
            L1 = np.arange(win[0], win[1] + 1e-9, PASSO)
            M1 = np.arange(win[2], win[3] + 1e-9, PASSO)
            cut = np.array([lmu_pico(d, n, LMU_GROSSO, 10 ** ll) for ll in L1])
            C = np.full((L1.size, M1.size), np.inf)
            Cg = np.full_like(C, np.inf)
            t0 = time.time()
            for a, ll in enumerate(L1):
                for b, lm in enumerate(M1):
                    if lado_do_corte(lm, cut[a], ramo):
                        C[a, b], Cg[a, b] = P(lm, 10 ** ll)
            m0 = C.min()
            reg = C <= m0 + 12
            toca = [reg[0, :].any(), reg[-1, :].any(), reg[:, 0].any(), reg[:, -1].any()]
            print(f"  {fonte_k} {nome_n} B {ramo}: janela llam {win[0]:+.3f}..{win[1]:+.3f} lmu {win[2]:.3f}..{win[3]:.3f}"
                  f" ({C.size} nós, {time.time() - t0:.0f} s); toca a borda {toca}", flush=True)
            if not any(toca):
                break
            dl, dm = (win[1] - win[0]) * 0.5, (win[3] - win[2]) * 0.5
            novo = [win[0] - dl * toca[0], win[1] + dl * toca[1], win[2] - dm * toca[2], win[3] + dm * toca[3]]
            novo[0], novo[1] = max(novo[0], llam.min()), min(novo[1], llam.max())
            novo[2], novo[3] = max(novo[2], lmu.min()), min(novo[3], lmu.max())
            if novo == win:
                break
            win = novo
        # mínimo encostado no corte entre os ramos: algum vizinho do nó de mínimo está do outro lado do corte
        a0, b0 = np.unravel_index(np.argmin(C), C.shape)
        viz = C[max(a0 - 1, 0):a0 + 2, max(b0 - 1, 0):b0 + 2]
        no_corte = bool(np.isinf(viz).any()) or no_corte_grosso
        info.update(lmu=M1, llam=L1, c=C, c_grade=Cg, janela=win, toca_borda=bool(any(toca)), no_corte=no_corte)
        np.savez(os.path.join(SAIDA, f"perfil_fino_B_{fonte_k}_{nome_n}_{ramo}.npz"), lmu=M1, llam=L1, c=C, c_grade=Cg)
        out[ramo] = info
    return out


def externos(fonte_k, nome_n, ramo, lmu0, llam0):
    """Ajuste B refeito no mínimo de uma solução, trocando uma hipótese externa de cada vez."""
    f = NOME[fonte_k]
    par = {x["fonte"]: x for x in csv.DictReader(open(os.path.join(AQUI, "dados", "parametros_fontes.csv")))}
    d = dados(f, float(par[f]["d_kpc"]), 0.0, 3.0)
    n = PRESCR[nome_n]
    variantes = [("fiducial", {}), ("xi = 1", {"xi_": 1.0}), ("I = 1.43e45", {"i_": 1.43e45}),
                 ("M = 1.1", {"m_": 1.1 * MSOL}), ("M = 2.0", {"m_": 2.0 * MSOL}), ("R = 11 km", {"r_": 1.1e6}),
                 ("R = 13 km", {"r_": 1.3e6})]
    out = []
    for rot, kw in variantes:
        P = Perfil(d, n, **kw)
        # ponto de partida: no regime de mu alto, r_m (e portanto xi mu^(4/7)) fica perto do mesmo valor
        x0 = np.array([lmu0 - 1.75 * np.log10(kw.get("xi_", XI) / XI), llam0])
        p = dict(m_=kw.get("m_", M), r_=kw.get("r_", R), i_=kw.get("i_", I), xi_=kw.get("xi_", XI))

        def alvo(x):
            cut = lmu_pico(d, n, LMU_GROSSO, 10 ** x[1], **p)
            if not lado_do_corte(x[0], cut, ramo):
                return 1e12
            return P(x[0], 10 ** x[1])[0]

        r = minimize(alvo, x0, method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-3, maxiter=2000))
        r = minimize(alvo, r.x, method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-4, maxiter=2000))
        rr = kw.get("r_", R)
        out.append(dict(fonte=NOME[fonte_k], torque=nome_n, ramo=ramo, variante=rot, log_mu=float(r.x[0]),
                        log_lam=float(r.x[1]), B_dip_G=2 * 10 ** r.x[0] / rr ** 3, m2lnL=float(r.fun)))
        print(f"    externo {fonte_k} {nome_n} {ramo} {rot:12s} log mu {r.x[0]:.3f} log lam {r.x[1]:+.3f} "
              f"B {2 * 10 ** r.x[0] / rr ** 3:.3e} -2lnL {r.fun:.2f}", flush=True)
    return out


def com_prior(fonte_k, nome_n, ramo, lmu0, llam0, cmin):
    """Ajuste B com a calibração de K_bol como prior gaussiano em log lam: centro e meia largura da união das
    faixas de pico e de baixa L (indice.py), como em reversao.ajuste_b_com_prior, mas contínuo."""
    from indice import K_ALTO, K_BAIXO
    f = NOME[fonte_k]
    par = {x["fonte"]: x for x in csv.DictReader(open(os.path.join(AQUI, "dados", "parametros_fontes.csv")))}
    d = dados(f, float(par[f]["d_kpc"]), 0.0, 3.0)
    n = PRESCR[nome_n]
    P = Perfil(d, n)
    k = list(K_ALTO[f]) + list(K_BAIXO.get(f, ()))
    lo, hi = np.log10(min(k) / 2), np.log10(max(k) / 2)
    c, h = 0.5 * (lo + hi), 0.5 * (hi - lo)

    def dados_(x):
        cut = lmu_pico(d, n, LMU_GROSSO, 10 ** x[1])
        return P(x[0], 10 ** x[1])[0] if lado_do_corte(x[0], cut, ramo) else 1e12

    def alvo(x):
        return dados_(x) + ((x[1] - c) / h) ** 2

    melhor = None
    for x0 in ([lmu0, llam0], [lmu0 + 3 * (c - llam0) / 7, 0.5 * (llam0 + c)]):
        r = minimize(alvo, x0, method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-4, maxiter=4000))
        if melhor is None or r.fun < melhor.fun:
            melhor = r
    x = melhor.x
    dd = dados_(x)
    return dict(fonte=f, torque=nome_n, ramo=ramo, lam_prior=f"{10 ** lo:.3f}-{10 ** hi:.3f}", log_mu=float(x[0]),
                log_lam=float(x[1]), lam=float(10 ** x[1]), B_dip_G=2 * 10 ** x[0] / R ** 3, m2lnL_dados=float(dd),
                termo_prior=float(melhor.fun - dd), delta_dados=float(dd - cmin), delta_total=float(melhor.fun - cmin),
                tensao_sigma=float(np.sqrt(max(melhor.fun - cmin, 0))))


def resumir_1d(x, c, cmin):
    o = {}
    for k in ("1d_68", "1d_95"):
        lo, hi, b = cruzamentos(x, c - cmin, NIVEIS[k])
        o[k] = (lo, hi, b)
    return o


def main():
    linhas, ext, txt, pri = [], [], [], []
    for fk in FONTES:
        for nn in PRESCR:
            t0 = time.time()
            # ---------- A ----------
            A = ajuste_a(fk, nn)
            mins = {r: float(np.min(v["c"])) for r, v in A.items() if "c" in v}
            for ramo, v in A.items():
                if "c" not in v:
                    linhas.append(dict(fonte=NOME[fk], torque=nn, ajuste="A", ramo=ramo, nota="mínimo na borda da grade"))
                    continue
                cmin = mins[ramo]
                k = int(np.argmin(v["c"]))
                s1 = resumir_1d(v["lmu"], v["c"], cmin)
                linhas.append(dict(fonte=NOME[fk], torque=nn, ajuste="A", ramo=ramo, m2lnL=cmin,
                                   delta_outra=cmin - min(mins.values()), log_mu=v["lmu"][k], log_lam=0.0,
                                   mu_1d68_lo=s1["1d_68"][0], mu_1d68_hi=s1["1d_68"][1],
                                   mu_1d95_lo=s1["1d_95"][0], mu_1d95_hi=s1["1d_95"][1],
                                   borda=s1["1d_95"][2], sem_minimo_interior=v["no_corte"],
                                   m2lnL_grade=float(np.min(v["c_grade"])),
                                   log_mu_grosso=v["lmu_grosso"], mu_lo_grosso=v["lo_grosso"],
                                   mu_hi_grosso=v["hi_grosso"], m2lnL_grosso=v["m_grosso"]))
            # ---------- B ----------
            B = ajuste_b(fk, nn) if fk in FONTES_B else {}
            mins = {r: float(np.min(v["c"])) for r, v in B.items()}
            for ramo, v in B.items():
                C, cmin = v["c"], mins[ramo]
                a, b = np.unravel_index(np.argmin(C), C.shape)
                pm, pl = C.min(axis=0), C.min(axis=1)     # perfis 1D em log mu e em log lam
                sm, sl = resumir_1d(v["lmu"], pm, cmin), resumir_1d(v["llam"], pl, cmin)
                row = dict(fonte=NOME[fk], torque=nn, ajuste="B", ramo=ramo, m2lnL=cmin,
                           delta_outra=cmin - min(mins.values()), log_mu=v["lmu"][b], log_lam=v["llam"][a],
                           mu_1d68_lo=sm["1d_68"][0], mu_1d68_hi=sm["1d_68"][1], mu_1d95_lo=sm["1d_95"][0],
                           mu_1d95_hi=sm["1d_95"][1], lam_1d68_lo=sl["1d_68"][0], lam_1d68_hi=sl["1d_68"][1],
                           lam_1d95_lo=sl["1d_95"][0], lam_1d95_hi=sl["1d_95"][1])
                for k in ("2d_68", "2d_95"):
                    reg = C <= cmin + NIVEIS[k]
                    jj, ii = np.where(reg)
                    row.update({f"mu_{k}_lo": v["lmu"][ii.min()], f"mu_{k}_hi": v["lmu"][ii.max()],
                                f"lam_{k}_lo": v["llam"][jj.min()], f"lam_{k}_hi": v["llam"][jj.max()],
                                f"n_nos_{k}": int(reg.sum())})
                row.update(borda=v["toca_borda"], sem_minimo_interior=v["no_corte"], m2lnL_grade=float(np.min(v["c_grade"])),
                           log_mu_grosso=v["lmu_grosso"], log_lam_grosso=v["llam_grosso"], m2lnL_grosso=v["m_grosso"])
                linhas.append(row)
                if "--sem-externos" not in sys.argv and not v["no_corte"]:
                    ext += externos(fk, nn, ramo, v["lmu"][b], v["llam"][a])
                if not v["no_corte"]:
                    pri.append(com_prior(fk, nn, ramo, v["lmu"][b], v["llam"][a], cmin))
                    print("    prior", pri[-1], flush=True)
            print(f"{fk} {nn} feito em {time.time() - t0:.0f} s", flush=True)
    chaves = []
    for x in linhas:
        for k in x:
            if k not in chaves:
                chaves.append(k)
    with open(os.path.join(SAIDA, "refino.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, chaves)
        w.writeheader()
        w.writerows(linhas)
    if ext:
        with open(os.path.join(SAIDA, "externos.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, list(ext[0].keys()))
            w.writeheader()
            w.writerows(ext)
    if pri:
        with open(os.path.join(SAIDA, "prior_kbol.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, list(pri[0].keys()))
            w.writeheader()
            w.writerows(pri)
        for x in pri:
            txt.append(f"PRIOR {x['fonte']:19s} {x['torque']:4s} lam~{x['lam_prior']}: lam {x['lam']:.3f} log mu {x['log_mu']:.3f}"
                       f" B {x['B_dip_G']:.3e} delta_dados {x['delta_dados']:.2f} termo_prior {x['termo_prior']:.2f}"
                       f" delta_total {x['delta_total']:.2f} (~{x['tensao_sigma']:.1f} sigma)")
    for x in linhas:
        if "m2lnL" not in x:
            txt.append(f"{x['fonte']:19s} {x['torque']:4s} {x['ajuste']} {x['ramo']:8s} {x['nota']}")
            continue
        s = (f"{x['fonte']:19s} {x['torque']:4s} {x['ajuste']} {x['ramo']:8s} d={x['delta_outra']:6.1f} "
             f"log mu {x['log_mu']:.3f} [1D68 {x['mu_1d68_lo']:.3f}, {x['mu_1d68_hi']:.3f}; 1D95 {x['mu_1d95_lo']:.3f}, "
             f"{x['mu_1d95_hi']:.3f}]")
        if x["ajuste"] == "B":
            s += (f" [2D68 {x['mu_2d_68_lo']:.3f}, {x['mu_2d_68_hi']:.3f}; 2D95 {x['mu_2d_95_lo']:.3f}, {x['mu_2d_95_hi']:.3f}]"
                  f" log lam {x['log_lam']:+.3f} [1D68 {x['lam_1d68_lo']:+.3f}, {x['lam_1d68_hi']:+.3f}; 2D95 "
                  f"{x['lam_2d_95_lo']:+.3f}, {x['lam_2d_95_hi']:+.3f}]")
        s += (f" | contínuo-grade {x['m2lnL'] - x['m2lnL_grade']:+.2f}; grosso log mu {x['log_mu_grosso']:.2f}, "
              f"-2lnL {x['m2lnL_grosso']:.2f} | borda {x['borda']}"
              + (" | SEM MÍNIMO INTERIOR (encosta no corte entre os ramos)" if x["sem_minimo_interior"] else ""))
        txt.append(s)
    open(os.path.join(SAIDA, "resumo.txt"), "w").write("\n".join(txt) + "\n")
    print("\n".join(txt))


if __name__ == "__main__":
    main()
