"""Um modelo por clima, já otimizado, alcança o modelo nacional em locais novos?

Reavalia os hiperparâmetros da busca por clima (estrutura S1) na validação espacial de 5 partes, com os mesmos
registros de treino e de avaliação de scripts/13_transferencia.py, e compara com o modelo nacional sem ajuste e
com o ajustado por WOA-CSO. Só desenvolvimento.

    python scripts/14_clima_otimizado.py            # retomável
    python scripts/14_clima_otimizado.py --resumo
"""
import importlib
import sys
import time

import numpy as np
import pandas as pd
import xgboost as xgb

from comum import RAIZ, ler

es = importlib.import_module("07_estrutura")
SAIDA = RAIZ / "clima_otimizado_blocos.csv"
PADRAO = (400, 6, .05, .85, .85)


def treinar(X, y, p):
    par = dict(max_depth=p[1], learning_rate=p[2], subsample=p[3], colsample_bytree=p[4], min_child_weight=1, gamma=0, reg_alpha=0,
               reg_lambda=1, tree_method="hist", objective="reg:squarederror", seed=es.SEMENTE, verbosity=0, nthread=4)
    return xgb.train(par, xgb.QuantileDMatrix(X, y), p[0])


def main():
    d, e = ler("desenvolvimento")
    t = pd.read_csv(RAIZ / "otimizacao_finais.csv").query("busca == 'clima'")
    assert set(t.clima) == set(e.clima[d.est.unique()])
    parte, clima = e.dobra5.to_numpy()[d.est], e.clima.to_numpy()
    av = np.zeros(len(d), bool)
    av[np.random.default_rng(es.SEMENTE).choice(len(d), len(d) // 5, replace=False)] = True
    te, pa_te = d[av].reset_index(drop=True), parte[av]
    feitos = set()
    if SAIDA.exists():
        feitos = set(pd.read_csv(SAIDA, usecols=["rodada", "conjunto", "clima"]).itertuples(index=False, name=None))
    for k in range(5):
        treino = d[parte != k]
        tr = treino.iloc[es.amostra(treino, e, es.N_TREINO, np.random.default_rng(es.SEMENTE + k))].reset_index(drop=True)
        q = te[pa_te == k].reset_index(drop=True)
        for conj in t.conjunto.unique():
            for c in np.unique(clima[q.est]):
                if (k, conj, c) in feitos:
                    continue
                t0, m, v = time.time(), clima[tr.est] == c, clima[q.est] == c
                sem_dados = m.sum() < 500  # clima ausente no treino desta parte: usa todos os climas, como na etapa 3
                a = tr if sem_dados else tr[m]
                X, V = es.entradas(a, e, conj), xgb.DMatrix(es.entradas(q[v], e, conj))
                y, obs, bloco = a.ETo.to_numpy(), q.ETo.to_numpy("float64")[v], e.bloco.to_numpy()[q.est[v]]
                conf = {("padrão", 0): PADRAO, **{(r.metodo, r.semente): (int(r.arvores), int(r.profundidade), r.taxa, r.linhas, r.colunas)
                                                   for r in t[(t.conjunto == conj) & (t.clima == c)].itertuples()}}
                L = []
                for (metodo, s), p in conf.items():
                    er = (treinar(X, y, p).predict(V) - obs) ** 2
                    L.append(pd.Series(er).groupby(bloco).agg(n="size", sse="sum").rename_axis("bloco").reset_index().assign(metodo=metodo, semente=s))
                r = pd.concat(L).assign(rodada=k, conjunto=conj, clima=c, treino=len(a))
                r[["rodada", "conjunto", "clima", "treino", "metodo", "semente", "bloco", "n", "sse"]].round({"sse": 5}).to_csv(
                    SAIDA, mode="a", header=not SAIDA.exists(), index=False)
                print(k, conj, c, len(a), "(todos os climas)" if sem_dados else "", f"{time.time() - t0:.0f} s", flush=True)
    resumo()


def resumo():
    s1 = pd.read_csv(SAIDA)
    nac = pd.read_csv(RAIZ / "transferencia_blocos.csv").query("esquema == 'espacial' and busca == 'v1' and metodo in ['padrão', 'WOA-CSO']")
    rng, L = np.random.default_rng(es.SEMENTE), []
    for conj, q in s1.groupby("conjunto", sort=False):
        a = q.groupby(["bloco", "metodo", "semente"])[["n", "sse"]].sum().unstack([1, 2])
        b = nac[nac.conjunto == conj].groupby(["bloco", "metodo", "semente"])[["n", "sse"]].sum().unstack([1, 2]).loc[a.index]
        n = a.n.iloc[:, 0].to_numpy()
        assert (a.n.to_numpy() == n[:, None]).all() and (b.n.to_numpy() == n[:, None]).all()  # mesmos registros
        s = {("por clima", m): a.sse[m].to_numpy() for m in a.sse.columns.levels[0]} | {("nacional", m): b.sse[m].to_numpy() for m in ("padrão", "WOA-CSO")}
        w, um = rng.multinomial(len(n), np.ones(len(n)) / len(n), 2000), np.ones((1, len(n)))

        def rmse(p, x):
            return np.sqrt(p @ x / (p @ n)[:, None]).mean(-1)

        for (modelo, m), x in s.items():
            r = dict(conjunto=conj, modelo=modelo, metodo=m, RMSE=rmse(um, x)[0])
            for nome, ref in (("ajuste", (modelo, "padrão")), ("nacional", ("nacional", m if m in ("padrão", "WOA-CSO") else "WOA-CSO"))):
                g = (1 - rmse(w, x) / rmse(w, s[ref])) * 100
                r |= {f"ganho_{nome}": (1 - r["RMSE"] / rmse(um, s[ref])[0]) * 100, f"{nome}_inf": np.quantile(g, .025), f"{nome}_sup": np.quantile(g, .975)}
            L.append(r)
    t = pd.DataFrame(L).round(4)
    t.to_csv(RAIZ / "clima_otimizado.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    resumo() if "--resumo" in sys.argv else main()
