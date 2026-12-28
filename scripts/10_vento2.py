"""Etapa 4b: vento constante de 2 m/s nos conjuntos sem vento (T e T+RH).

Mesmos registros da etapa 3; modelos com a estrutura N4 e a memória dos dias anteriores.
Dois alvos: a ETo real (vento medido) e a ETo com u2 = 2 m/s, que é outra grandeza.

    python scripts/10_vento2.py
"""
import importlib

import numpy as np
import pandas as pd

from comum import RAIZ, eto_pm, ler

es, mem = importlib.import_module("07_estrutura"), importlib.import_module("09_memoria")
SAIDA = RAIZ / "vento2_blocos.csv"
es.CONJUNTOS["T+u2"] = ["u2"]


def main():
    d, e = ler("desenvolvimento")
    d["amplitude"], d["Tmed"] = d.Tmax - d.Tmin, (d.Tmax + d.Tmin) / 2
    d["dia"] = (d.data - d.data.min()).dt.days
    dobra = e.dobra5.to_numpy()[d.est]
    g, _ = mem.grades(d, ["Tmed", "amplitude", "RH"])
    linhas = []
    for k in range(5):
        rng = np.random.default_rng(es.SEMENTE + k)
        treino, fora = d[dobra != k], d[dobra == k]
        krs = es.krs_por_clima(treino, e)
        tr = treino.iloc[es.amostra(treino, e, es.N_TREINO, rng)].reset_index(drop=True)
        te = fora.iloc[np.sort(rng.choice(len(fora), len(fora) // 5, replace=False))].reset_index(drop=True)
        del treino, fora
        eto2 = [eto_pm(q.Tmax, q.Tmin, q.Rs, q.RH, 2.0, e.alt.to_numpy()[q.est], q.Rso).to_numpy("float64") for q in (tr, te)]
        real = [q.ETo.to_numpy("float64") for q in (tr, te)]
        bloco = e.bloco.to_numpy()[te.est]

        def anota(conj, nome, alvo, y, p):
            r = pd.DataFrame({"bloco": bloco, "n": 1, "sse": (p - y) ** 2, "dif": p - y, "sy": y, "syy": y * y})
            linhas.append(r.groupby("bloco", as_index=False).sum().assign(conjunto=conj, modelo=nome, alvo=alvo, dobra=k))
            print(k, conj, nome, alvo, f"{np.sqrt(np.mean((p - y) ** 2)):.4f}", flush=True)

        anota("todas", "PM com Rs e RH medidas e u2 = 2", "ETo real", real[1], eto2[1])
        for conj in ("T", "T+RH"):
            X, pm = [], []
            for q in (tr, te):
                x = es.entradas(q, e, conj)
                x[es.NORMAIS] = e[es.NORMAIS].to_numpy("float32")[q.est]
                x["u2_normal_mes"] = es.u2_normal(q, e).astype("float32")
                usa = {c: g[c] for c in ("Tmed", "amplitude", *es.CONJUNTOS[conj])}
                X.append(x.join(mem.memoria(usa, q.est.to_numpy(), q.dia.to_numpy(), False)))
                pm.append(es.pm_com_normais(q.assign(u2=2.0), e, conj + "+u2", krs).astype("float64"))
            anota(conj, "PM com normais", "ETo real", real[1], es.pm_com_normais(te, e, conj, krs).astype("float64"))
            anota(conj, "PM com u2 = 2", "ETo real", real[1], pm[1])
            anota(conj, "PM com u2 = 2", "ETo com u2 = 2", eto2[1], pm[1])
            anota(conj, "XGBoost com vento normal", "ETo real", real[1], es.modelo().fit(X[0], real[0]).predict(X[1]))
            c = es.modelo().fit(X[0].assign(PM=pm[0]), real[0] - pm[0]).predict(X[1].assign(PM=pm[1]))
            anota(conj, "XGBoost corrige PM com u2 = 2", "ETo real", real[1], pm[1] + c)
            p = es.modelo().fit(X[0], eto2[0]).predict(X[1]).astype("float64")
            anota(conj, "XGBoost treinado com u2 = 2", "ETo com u2 = 2", eto2[1], p)
            anota(conj, "XGBoost treinado com u2 = 2", "ETo real", real[1], p)
    r = pd.concat(linhas)
    r.to_csv(SAIDA, index=False)
    s = r.groupby(["conjunto", "modelo", "alvo"], sort=False)[["n", "sse", "dif", "sy", "syy"]].sum()
    s["RMSE"], s["vies"] = np.sqrt(s.sse / s.n), s["dif"] / s.n
    s["R2"] = 1 - s.sse / (s.syy - s.sy ** 2 / s.n)
    print(s[["RMSE", "vies", "R2"]].round(3).to_string())


if __name__ == "__main__":
    main()
