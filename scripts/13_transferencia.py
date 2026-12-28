"""O ganho da otimização se mantém em locais e anos novos?

Reavalia, na validação espacial (5 rodadas), temporal (5) e espaço-temporal (5 pares parte-período, um de cada), os
hiperparâmetros finais de cada otimizador e semente, contra o XGBoost sem ajuste, nos mesmos registros da etapa 11.
Buscas: v1 (só o dia), v2 (com dias anteriores) e temporal (objetivo com anos novos). Cada configuração usa as
mesmas entradas da sua busca. Só desenvolvimento.

    python scripts/13_transferencia.py            # retomável; calcula só as configurações que faltam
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
mem = importlib.import_module("09_memoria")
SAIDA = RAIZ / "transferencia_blocos.csv"
RODADAS = {"espacial": [(k, None) for k in range(5)], "temporal": [(None, j) for j in range(5)], "espaço-temporal": [(k, k) for k in range(5)]}
CHAVE = ["esquema", "rodada", "conjunto", "busca", "metodo", "semente"]
PADRAO = (400, 6, .05, .85, .85)


def configuracoes():
    """(memória, conjunto) -> {(busca, método, semente): hiperparâmetros}. A v2 substitui a v1 em T+RH e T+RH+u2."""
    t = pd.read_csv(RAIZ / "otimizacao_finais.csv").query("busca != 'clima'")
    t = t[(t.busca != "v1") | ~t.conjunto.isin(["T+RH", "T+RH+u2"])]
    c = {}
    for r in t.itertuples():
        g = c.setdefault((r.busca == "v2", r.conjunto), {("v2" if r.busca == "v2" else "v1", "padrão", 0): PADRAO})
        g[r.busca, r.metodo, r.semente] = (int(r.arvores), int(r.profundidade), r.taxa, r.linhas, r.colunas)
    return c


def main():
    d, e = ler("desenvolvimento")
    d["amplitude"], d["Tmed"] = d.Tmax - d.Tmin, (d.Tmax + d.Tmin) / 2
    d["dia"] = (d.data - d.data.min()).dt.days
    grades, _ = mem.grades(d, ["Tmed", "amplitude", "RH", "u2"])
    ano, config = d.data.dt.year.to_numpy(), configuracoes()
    parte, per = e.dobra5.to_numpy()[d.est], vc.periodos(ano)
    av = np.zeros(len(d), bool)
    av[np.random.default_rng(es.SEMENTE).choice(len(d), len(d) // 5, replace=False)] = True
    te, pa_te, pe_te = d[av].reset_index(drop=True), parte[av], per[av]
    feitos = set()
    if SAIDA.exists():
        feitos = set(pd.read_csv(SAIDA, usecols=CHAVE).drop_duplicates().itertuples(index=False, name=None))
    for esq, rodadas in RODADAS.items():
        for i, (k, j) in enumerate(rodadas):
            falta = {g: {m: p for m, p in c.items() if (esq, i, g[1], *m) not in feitos} for g, c in config.items()}
            falta = {g: c for g, c in falta.items() if c}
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
            for (memoria, conj), novas in falta.items():
                t0 = time.time()
                vc.MEMORIA = {conj} if memoria else set()
                a, b = vc.montar(tr, e, conj, grades), vc.montar(q, e, conj, grades)
                y, base = tr.ETo.to_numpy(), 0
                if conj in vc.CORRIGE_PM:
                    a["PM"], b["PM"] = es.pm_com_normais(tr, e, conj, krs), es.pm_com_normais(q, e, conj, krs)
                    y, base = y - a.PM.to_numpy(), b.PM.to_numpy()
                D, V, L, cache = xgb.QuantileDMatrix(a, y), xgb.DMatrix(b), [], {}
                for (busca, m, s), p in novas.items():
                    if p not in cache:
                        par = dict(max_depth=p[1], learning_rate=p[2], subsample=p[3], colsample_bytree=p[4], min_child_weight=1, gamma=0,
                                   reg_alpha=0, reg_lambda=1, tree_method="hist", objective="reg:squarederror", seed=es.SEMENTE, verbosity=0, nthread=4)
                        er = (xgb.train(par, D, p[0]).predict(V) + base - obs) ** 2
                        cache[p] = pd.Series(er).groupby(bloco).agg(["size", "sum"])
                    L.append(cache[p].rename(columns={"size": "n", "sum": "sse"}).rename_axis("bloco").reset_index().assign(busca=busca, metodo=m, semente=s))
                r = pd.concat(L).assign(esquema=esq, rodada=i, conjunto=conj)[[*CHAVE, "bloco", "n", "sse"]]
                r.round({"sse": 5}).to_csv(SAIDA, mode="a", header=not SAIDA.exists(), index=False)
                print(esq, i, conj, "com dias anteriores" if memoria else "", len(cache), f"{time.time() - t0:.0f} s", flush=True)
    resumo()


def resumo():
    r = pd.read_csv(SAIDA)
    r["memoria"] = r.busca == "v2"
    r["metodo"] = r.metodo + np.where(r.busca == "temporal", " (temporal)", "")
    rng, L = np.random.default_rng(es.SEMENTE), []
    for (esq, conj, memoria), q in r.groupby(["esquema", "conjunto", "memoria"], sort=False):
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
            L.append(dict(esquema=esq, conjunto=conj, memoria=memoria, metodo=m, sementes=sse[m].shape[1], RMSE=por_semente.mean(), dp=por_semente.std(),
                          ganho_pct=g[0], ic_inf=np.quantile(am, .025), ic_sup=np.quantile(am, .975)))
    t = pd.DataFrame(L).round(4)
    t.to_csv(RAIZ / "transferencia.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    resumo() if "--resumo" in sys.argv else main()
