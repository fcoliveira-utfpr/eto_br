"""Etapa 4b, estratégia 2: dias vizinhos como entradas adicionais da estrutura N4 (seção 8.5 do plano).

Usa os mesmos registros de treino e de avaliação da etapa 3, então o RMSE sem memória repete o de lá.
"passado" usa só dias anteriores (serve em tempo real); "passado e futuro" serve a séries históricas.

    python scripts/09_memoria.py
"""
import importlib
import time

import numpy as np
import pandas as pd

from comum import RAIZ, ler

es = importlib.import_module("07_estrutura")
SAIDA = RAIZ / "memoria_blocos.csv"
JANELAS = (3, 7, 30)


def grades(d, colunas):
    """Matriz estação x dia de cada variável; NaN nos dias sem registro completo."""
    dia = (d.data - d.data.min()).dt.days.to_numpy()
    g = {}
    for c in colunas:
        g[c] = np.full((d.est.max() + 1, dia.max() + 1), np.nan, "float32")
        g[c][d.est.to_numpy(), dia] = d[c].to_numpy()
    return g, dia


def memoria(g, est, dia, futuro):
    """Valores dos 2 dias vizinhos e médias móveis em cada registro (est, dia)."""
    x = {}
    for c, m in g.items():
        nd = m.shape[1]
        ok = np.isfinite(m)
        soma = np.pad(np.cumsum(np.where(ok, m, 0), 1, dtype="float64"), ((0, 0), (1, 0)))
        cont = np.pad(np.cumsum(ok, 1, dtype="int32"), ((0, 0), (1, 0)))
        for k in (1, 2) + ((-1, -2) if futuro else ()):
            j = dia - k
            v = m[est, np.clip(j, 0, nd - 1)].copy()
            v[(j < 0) | (j >= nd)] = np.nan
            x[f"{c}_{'ant' if k > 0 else 'seg'}{abs(k)}"] = v
        for w in JANELAS:
            a = np.clip(dia - w, 0, nd)
            b = np.clip(dia + 1 + (w if futuro else 0), 0, nd)
            n = cont[est, b] - cont[est, a]
            x[f"{c}_media{w}"] = ((soma[est, b] - soma[est, a]) / n).astype("float32")
    return pd.DataFrame(x)


def main():
    d, e = ler("desenvolvimento")
    d["amplitude"] = d.Tmax - d.Tmin
    d["Tmed"] = (d.Tmax + d.Tmin) / 2
    d["dia"] = (d.data - d.data.min()).dt.days
    dobra = e.dobra5.to_numpy()[d.est]
    for k in range(5):
        rng = np.random.default_rng(es.SEMENTE + k)
        treino, fora = d[dobra != k], d[dobra == k]
        tr = treino.iloc[es.amostra(treino, e, es.N_TREINO, rng)].reset_index(drop=True)
        te = fora.iloc[np.sort(rng.choice(len(fora), len(fora) // 5, replace=False))].reset_index(drop=True)
        del treino, fora
        for conj in ("T", "T+RH", "T+RH+u2"):
            g, _ = grades(d, ["Tmed", "amplitude", *es.CONJUNTOS[conj]])
            for nome in ("sem memória", "passado", "passado e futuro"):
                t, X = time.time(), []
                for q in (tr, te):
                    x = es.entradas(q, e, conj)
                    x[es.NORMAIS] = e[es.NORMAIS].to_numpy("float32")[q.est]
                    x["u2_normal_mes"] = es.u2_normal(q, e).astype("float32")
                    if nome != "sem memória":
                        x = x.join(memoria(g, q.est.to_numpy(), q.dia.to_numpy(), nome == "passado e futuro"))
                    X.append(x)
                p = es.modelo().fit(X[0], tr.ETo.to_numpy()).predict(X[1])
                r = pd.DataFrame({"bloco": e.bloco.to_numpy()[te.est], "n": 1, "sse": (p - te.ETo.to_numpy("float64")) ** 2})
                r = r.groupby("bloco", as_index=False).sum().assign(conjunto=conj, entrada=nome, dobra=k)
                r.to_csv(SAIDA, mode="a", header=not SAIDA.exists(), index=False)
                print(k, conj, nome, f"{np.sqrt(r.sse.sum() / r.n.sum()):.4f}", f"{time.time() - t:.0f} s", flush=True)
    r = pd.read_csv(SAIDA).groupby(["conjunto", "entrada"])[["n", "sse"]].sum()
    r["RMSE"], r["R2"] = np.sqrt(r.sse / r.n), 1 - r.sse / r.n / float(np.var(d.ETo.astype("float64")))
    print(r[["RMSE", "R2"]].round(3).to_string())


if __name__ == "__main__":
    main()
