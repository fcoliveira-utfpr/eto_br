"""O ganho da otimização se mantém em locais e anos novos?

Reavalia, na validação espacial (5 rodadas), temporal (5) e espaço-temporal (5 pares parte-período, um de cada), os
hiperparâmetros finais de cada otimizador e semente, contra o XGBoost sem ajuste, nos mesmos registros da etapa 11.
Conjuntos T e T+RH+Rs, com as entradas da busca (sem dias anteriores). Só desenvolvimento.

    python scripts/13_transferencia.py            # retomável
    python scripts/13_transferencia.py --resumo
"""
import importlib
import sys
import time

import numpy as np
import pandas as pd
import xgboost as xgb

from comum import RAIZ, ler

es, vc = importlib.import_module("07_estrutura"), importlib.import_module("11_validacao_cruzada")
SAIDA = RAIZ / "transferencia_blocos.csv"
CONJ = ["T", "T+RH+Rs"]
RODADAS = {"espacial": [(k, None) for k in range(5)], "temporal": [(None, j) for j in range(5)], "espaço-temporal": [(k, k) for k in range(5)]}
PADRAO = (400, 6, .05, .85, .85)


def configuracoes(conj):
    t = pd.read_csv(RAIZ / "otimizacao.csv").query("conjunto == @conj")
    t = t[t.avaliacoes == t.groupby(["metodo", "semente"]).avaliacoes.transform("max")]
    c = {("padrão", 0): PADRAO}
    c.update({(r.metodo, r.semente): (int(r.arvores), int(r.profundidade), r.taxa, r.linhas, r.colunas) for r in t.itertuples()})
    return c


def main():
    d, e = ler("desenvolvimento")
    ano = d.data.dt.year.to_numpy()
    parte, per = e.dobra5.to_numpy()[d.est], vc.periodos(ano)
    av = np.zeros(len(d), bool)
    av[np.random.default_rng(es.SEMENTE).choice(len(d), len(d) // 5, replace=False)] = True
    te, pa_te, pe_te = d[av].reset_index(drop=True), parte[av], per[av]
    feitos = set()
    if SAIDA.exists():
        feitos = set(pd.read_csv(SAIDA, usecols=["esquema", "rodada", "conjunto"]).drop_duplicates().itertuples(index=False, name=None))
    for esq, rodadas in RODADAS.items():
        for i, (k, j) in enumerate(rodadas):
            falta = [c for c in CONJ if (esq, i, c) not in feitos]
            if not falta:
                continue
            fora = (parte == k if k is not None else False) | (per == j if j is not None else False)
            alvo = (pa_te == k if k is not None else True) & (pe_te == j if j is not None else True)
            treino = d[~fora]
            krs = es.krs_por_clima(treino, e)
            tr = treino.iloc[es.amostra(treino, e, es.N_TREINO, np.random.default_rng(es.SEMENTE + i))].reset_index(drop=True)
            del treino
            q = te[alvo].reset_index(drop=True)
            bloco, obs = e.bloco.to_numpy()[q.est], q.ETo.to_numpy("float64")
            for conj in falta:
                t0, memoria = time.time(), vc.MEMORIA
                vc.MEMORIA = set()
                a, b = vc.montar(tr, e, conj, None), vc.montar(q, e, conj, None)
                vc.MEMORIA = memoria
                y, base = tr.ETo.to_numpy(), 0
                if conj in vc.CORRIGE_PM:
                    a["PM"], b["PM"] = es.pm_com_normais(tr, e, conj, krs), es.pm_com_normais(q, e, conj, krs)
                    y, base = y - a.PM.to_numpy(), b.PM.to_numpy()
                D, V, L, cache = xgb.QuantileDMatrix(a, y), xgb.DMatrix(b), [], {}
                for (m, s), p in configuracoes(conj).items():
                    if p not in cache:
                        par = dict(max_depth=p[1], learning_rate=p[2], subsample=p[3], colsample_bytree=p[4], min_child_weight=1, gamma=0,
                                   reg_alpha=0, reg_lambda=1, tree_method="hist", objective="reg:squarederror", seed=es.SEMENTE, verbosity=0, nthread=4)
                        er = (xgb.train(par, D, p[0]).predict(V) + base - obs) ** 2
                        cache[p] = pd.Series(er).groupby(bloco).agg(["size", "sum"])
                    L.append(cache[p].rename(columns={"size": "n", "sum": "sse"}).rename_axis("bloco").reset_index().assign(metodo=m, semente=s))
                r = pd.concat(L).assign(esquema=esq, rodada=i, conjunto=conj)[["esquema", "rodada", "conjunto", "metodo", "semente", "bloco", "n", "sse"]]
                r.round(4).to_csv(SAIDA, mode="a", header=not SAIDA.exists(), index=False)
                print(esq, i, conj, len(cache), f"{time.time() - t0:.0f} s", flush=True)
    resumo()


def resumo():
    r = pd.read_csv(SAIDA)
    rng, L = np.random.default_rng(es.SEMENTE), []
    for (esq, conj), q in r.groupby(["esquema", "conjunto"], sort=False):
        t = q.groupby(["bloco", "metodo", "semente"])[["n", "sse"]].sum()
        n, sse = t.n.unstack([1, 2]).iloc[:, 0].to_numpy(), t.sse.unstack([1, 2])
        w = rng.multinomial(len(n), np.ones(len(n)) / len(n), 2000)

        def rmse(p, m):  # média entre sementes
            return np.sqrt((p @ sse[m].to_numpy()) / (p @ n)[..., None]).mean(-1)

        um = np.ones((1, len(n)))
        for m in sse.columns.get_level_values(0).unique():
            g = (1 - rmse(um, m) / rmse(um, "padrão")) * 100
            am = (1 - rmse(w, m) / rmse(w, "padrão")) * 100
            por_semente = np.sqrt(sse[m].sum() / n.sum())
            L.append(dict(esquema=esq, conjunto=conj, metodo=m, sementes=sse[m].shape[1], RMSE=por_semente.mean(), dp=por_semente.std(),
                          ganho_pct=g[0], ic_inf=np.quantile(am, .025), ic_sup=np.quantile(am, .975)))
    t = pd.DataFrame(L).round(4)
    t.to_csv(RAIZ / "transferencia.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    resumo() if "--resumo" in sys.argv else main()
