"""Etapa 3: compara as estruturas do modelo (seção 6 do plano) com XGBoost sem otimização.

Validação em 5 dobras espaciais do desenvolvimento. Treino: até 200 mil registros por dobra, equilibrados
por bloco e mês. Avaliação: 20% dos registros da dobra de fora, os mesmos para todos os métodos.

    python scripts/07_estrutura.py            # retomável; grava dados/estrutura_blocos.csv
    python scripts/07_estrutura.py --resumo   # tabela com intervalos de 95% (reamostragem de blocos)
"""
import sys
import time

import numpy as np
import pandas as pd
from agrometeorologiapy import en as ag
from xgboost import XGBRegressor

from comum import RAIZ, eto_pm, ler

SAIDA, N_TREINO, SEMENTE = RAIZ / "estrutura_blocos.csv", 200_000, 2026
CONJUNTOS = {"T": [], "T+RH": ["RH"], "T+Rs": ["Rs"], "T+RH+u2": ["RH", "u2"], "T+RH+Rs": ["RH", "Rs"],
             "T+RH+u2+Rs": ["RH", "u2", "Rs"]}
KS = (4, 6, 8, 10)
# estrutura -> (coluna de região, modo)
ESTRUTURAS = {"N0": (None, "nacional"), "N1 Köppen": ("koppen", "entrada"), "N2 bioma": ("bioma", "entrada"),
              **{f"N3 k-means {k}": (f"kmeans{k}", "entrada") for k in KS},
              "N4 normais": (None, "normais"), "N5 normais + correção do PM": (None, "residuo"),
              "S1 Köppen": ("clima", "separado"), "S2 bioma": ("bioma", "separado"),
              **{f"S3 k-means {k}": (f"kmeans{k}", "separado") for k in KS}}
REFERENCIA = "PM com normais"
NORMAIS = [f"{v}_{s}" for v in ("Tmed", "pr", "Rs", "RH", "u2") for s in ("media", "ampl")]


def entradas(d, e, conj):
    """Entradas medidas e derivadas do conjunto (seção 5 do plano)."""
    x = {"Tmax": d.Tmax, "Tmin": d.Tmin, "amplitude": d.Tmax - d.Tmin, "Ra": d.Ra, "alt": e.alt.to_numpy()[d.est]}
    v = CONJUNTOS[conj]
    x.update({c: d[c] for c in v})
    if "RH" in v:
        es = (ag.saturation_vapour_pressure(d.Tmax) + ag.saturation_vapour_pressure(d.Tmin)) / 2
        x["DPV"] = es * (1 - d.RH / 100)
    if "Rs" in v:
        x["Rs_Ra"] = d.Rs / d.Ra
    return pd.DataFrame({k: np.asarray(a, "float32") for k, a in x.items()})


def u2_normal(d, e):
    return e[[f"u2_m{m:02d}" for m in range(1, 13)]].to_numpy()[d.est, d.data.dt.month - 1]


def krs_por_clima(d, e):
    """Coeficiente de Hargreaves para Rs em cada clima, com os registros de `d`."""
    g = e.clima.to_numpy()[d.est]
    r = (np.sqrt(d.Tmax - d.Tmin) * d.Ra).astype("float64")
    return (d.Rs * r).groupby(g).sum() / (r * r).groupby(g).sum()


def pm_com_normais(d, e, conj, krs):
    """PM FAO-56 com as variáveis ausentes estimadas: Rs por Hargreaves, ea por Tmin e u2 normal do mês."""
    v = CONJUNTOS[conj]
    x = d[["Tmax", "Tmin", "Rs", "RH", "u2", "Rso"]].astype("float64")
    if "Rs" not in v:
        x["Rs"] = np.sqrt(d.Tmax - d.Tmin) * d.Ra * pd.Series(e.clima.to_numpy()[d.est], d.index).map(krs)
    if "RH" not in v:
        en = ag.saturation_vapour_pressure(x.Tmin)
        x["RH"] = np.minimum(200 * en / (ag.saturation_vapour_pressure(x.Tmax) + en), 100)
    if "u2" not in v:
        x["u2"] = u2_normal(d, e)
    return eto_pm(x.Tmax, x.Tmin, x.Rs, x.RH, x.u2, e.alt.to_numpy()[d.est], x.Rso).to_numpy("float32")


def amostra(d, e, n, rng):
    """Até n registros, com cotas iguais por bloco e mês; células pequenas entram inteiras."""
    cel = e.bloco.to_numpy()[d.est].astype("int64") * 100 + d.data.dt.month.to_numpy()
    _, ic, tam = np.unique(cel, return_inverse=True, return_counts=True)
    ordem = rng.permutation(len(d))
    pos = pd.Series(ic[ordem]).groupby(ic[ordem]).cumcount().to_numpy()
    totais = np.array([np.minimum(tam, q).sum() for q in range(tam.max() + 1)])
    cota = np.searchsorted(totais, n, side="right") - 1
    return np.sort(ordem[pos < cota])


def modelo(**k):
    p = dict(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85,
             min_child_weight=1, gamma=0, reg_alpha=0, reg_lambda=1, tree_method="hist", n_jobs=4, random_state=SEMENTE)
    return XGBRegressor(**{**p, **k})


def ajustar_prever(estr, tr, te, e, conj, pm_tr, pm_te):
    col, modo = ESTRUTURAS[estr]
    Xa, Xb, y = entradas(tr, e, conj), entradas(te, e, conj), tr.ETo.to_numpy()
    if modo in ("normais", "residuo"):
        for X, d in ((Xa, tr), (Xb, te)):
            X[NORMAIS] = e[NORMAIS].to_numpy("float32")[d.est]
            X["u2_normal_mes"] = u2_normal(d, e).astype("float32")
    if modo == "residuo":
        return pm_te + modelo().fit(Xa.assign(PM=pm_tr), y - pm_tr).predict(Xb.assign(PM=pm_te))
    if modo == "entrada":
        r = pd.get_dummies(e[col].astype(str)).astype("float32")
        for X, d in ((Xa, tr), (Xb, te)):
            X[[f"r_{c}" for c in r.columns]] = r.to_numpy()[d.est]
    if modo != "separado":
        return modelo().fit(Xa, y).predict(Xb)
    ga, gb = e[col].astype(str).to_numpy()[tr.est], e[col].astype(str).to_numpy()[te.est]
    p = np.empty(len(te), "float32")
    for g in np.unique(gb):
        m = ga == g
        if m.sum() < 500:  # região sem dados de treino nesta dobra: modelo nacional
            m[:] = True
        p[gb == g] = modelo().fit(Xa[m], y[m]).predict(Xb[gb == g])
    return p


def main():
    d, e = ler("desenvolvimento")
    dobra, feitos = e.dobra5.to_numpy()[d.est], set()
    if SAIDA.exists():
        r = pd.read_csv(SAIDA)[["conjunto", "estrutura", "dobra"]].drop_duplicates()
        feitos = set(zip(r.conjunto, r.estrutura, r.dobra))
    for k in range(5):
        rng = np.random.default_rng(SEMENTE + k)
        treino, fora = d[dobra != k], d[dobra == k]
        krs = krs_por_clima(treino, e)
        tr = treino.iloc[amostra(treino, e, N_TREINO, rng)].reset_index(drop=True)
        te = fora.iloc[np.sort(rng.choice(len(fora), len(fora) // 5, replace=False))].reset_index(drop=True)
        del treino, fora
        bloco, y = e.bloco.to_numpy()[te.est], te.ETo.to_numpy("float64")
        print(f"dobra {k}: {len(tr)} de treino, {len(te)} de avaliação", flush=True)
        for conj in CONJUNTOS:
            pm_tr, pm_te = pm_com_normais(tr, e, conj, krs), pm_com_normais(te, e, conj, krs)
            for estr in [REFERENCIA, *ESTRUTURAS]:
                if (conj, estr, k) in feitos:
                    continue
                t = time.time()
                p = pm_te if estr == REFERENCIA else ajustar_prever(estr, tr, te, e, conj, pm_tr, pm_te)
                r = pd.DataFrame({"bloco": bloco, "n": 1, "sse": (p - y) ** 2}).groupby("bloco", as_index=False).sum()
                r = r.assign(conjunto=conj, estrutura=estr, dobra=k)[["conjunto", "estrutura", "dobra", "bloco", "n", "sse"]]
                r.to_csv(SAIDA, mode="a", header=not SAIDA.exists(), index=False)
                print(k, conj, estr, f"{np.sqrt(np.mean((p - y) ** 2)):.3f}", f"{time.time() - t:.1f} s", flush=True)


def resumo():
    r = pd.read_csv(SAIDA)
    rng = np.random.default_rng(SEMENTE)
    linhas = []
    for conj, g in r.groupby("conjunto", sort=False):
        s, n = g.pivot(index="bloco", columns="estrutura", values="sse"), g.groupby("bloco").n.first()
        s = s[[REFERENCIA, *[c for c in ESTRUTURAS if c in s]]]
        w = rng.multinomial(len(n), np.ones(len(n)) / len(n), 2000)
        b = np.sqrt(w @ s.to_numpy() / (w @ n.to_numpy())[:, None])
        rm = np.sqrt(s.sum() / n.sum())
        for i, c in enumerate(s.columns):
            for base in (REFERENCIA, "N0"):
                q = np.quantile(b[:, i] - b[:, s.columns.get_loc(base)], [.025, .975])
                linhas.append(dict(conjunto=conj, estrutura=c, RMSE=rm[c], base=base, dif=rm[c] - rm[base],
                                   ic_inf=q[0], ic_sup=q[1]))
    t = pd.DataFrame(linhas).round(4)
    t.to_csv(RAIZ / "estrutura.csv", index=False)
    p = t[t.base == REFERENCIA]
    print(p.pivot(index="estrutura", columns="conjunto", values="RMSE")
          .reindex([REFERENCIA, *ESTRUTURAS])[list(CONJUNTOS)].round(3).to_string())
    print(p[p.estrutura.str.match("N0|N4|N5")].to_string(index=False))


if __name__ == "__main__":
    resumo() if "--resumo" in sys.argv else main()
