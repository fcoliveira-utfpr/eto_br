"""Previsões fora do treino (5 partes espaciais) usadas nas figuras. Não abre os conjuntos de teste.

Configuração de cada cenário: estrutura escolhida na etapa 3, XGBoost com os hiperparâmetros finais e, nos
cenários sem radiação, memória dos dias anteriores. Grava em dados/treino/ (só local) previsoes, shap e series .parquet, e os resumos
publicados: dados/erros_estacao.csv, dados/erros_grupo.csv, dados/importancia.csv e dados/shap_medio.csv.

    python code/prever_desenvolvimento.py
"""
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from comum import RAIZ, finais, ler, metricas  # noqa: E402

es, mem = importlib.import_module("07_estrutura"), importlib.import_module("09_memoria")
SERIE, ANOS, N_SHAP = "T+RH", (2012, 2014), 400
CLIMAS_SERIE = ["Am", "Aw", "As", "BSh", "Cfa", "Cfb"]
MEMORIA, CORRIGE_PM = {"T", "T+RH", "T+RH+u2"}, {"T+RH+Rs"}


def main():
    d, e = ler("desenvolvimento")
    d["amplitude"], d["Tmed"] = d.Tmax - d.Tmin, (d.Tmax + d.Tmin) / 2
    d["dia"] = (d.data - d.data.min()).dt.days
    dobra = e.dobra5.to_numpy()[d.est]
    g, _ = mem.grades(d, ["Tmed", "amplitude", "RH", "u2"])
    saida, imp, shap, series = [], [], [], []
    no_periodo = d.data.dt.year.between(*ANOS)
    dias = d[no_periodo].groupby("est").size()
    escolhidas = [dias[e.clima.to_numpy()[dias.index] == c].idxmax() for c in CLIMAS_SERIE]  # mais dias com registro
    for k in range(5):
        rng = np.random.default_rng(es.SEMENTE + k)
        treino, fora = d[dobra != k], d[dobra == k]
        krs = es.krs_por_clima(treino, e)
        tr = treino.iloc[es.amostra(treino, e, es.N_TREINO, rng)].reset_index(drop=True)
        te = fora.iloc[np.sort(rng.choice(len(fora), len(fora) // 5, replace=False))].reset_index(drop=True)
        se = fora[fora.est.isin(escolhidas) & no_periodo[fora.index]].reset_index(drop=True)
        del treino, fora
        for conj in es.CONJUNTOS:
            partes = (tr, te, se) if conj == SERIE and len(se) else (tr, te)
            X, pm = [], [es.pm_com_normais(q, e, conj, krs) for q in partes]
            for q in partes:
                x = es.entradas(q, e, conj)
                x[es.NORMAIS] = e[es.NORMAIS].to_numpy("float32")[q.est]
                x["u2_normal_mes"] = es.u2_normal(q, e).astype("float32")
                if conj in MEMORIA:
                    usa = {c: g[c] for c in ("Tmed", "amplitude", *es.CONJUNTOS[conj])}
                    x = x.join(mem.memoria(usa, q.est.to_numpy(), q.dia.to_numpy(), False))
                X.append(x)
            y = tr.ETo.to_numpy()
            if conj in CORRIGE_PM:
                X = [x.assign(PM=p) for x, p in zip(X, pm)]
                m = es.modelo(**finais(conj)).fit(X[0], y - pm[0])
                p = pm[1] + m.predict(X[1])
            else:
                m = es.modelo(**finais(conj)).fit(X[0], y)
                p = m.predict(X[1])
            if len(partes) == 3:
                series.append(pd.DataFrame({"est": se.est, "data": se.data, "obs": se.ETo, "xgb": m.predict(X[2]), "pm": pm[2]}))
            q = X[1].sample(N_SHAP, random_state=k)
            c = m.get_booster().predict(xgb.DMatrix(q), pred_contribs=True)[:, :-1]
            shap.append(pd.DataFrame({"conjunto": conj, "entrada": np.tile(q.columns, len(q)), "shap": c.ravel(),
                                      "valor": q.rank(pct=True).to_numpy("float32").ravel()}))
            ganho = m.get_booster().get_score(importance_type="total_gain")
            imp.append(pd.DataFrame({"conjunto": conj, "dobra": k, "entrada": list(ganho), "ganho": list(ganho.values())}))
            saida.append(pd.DataFrame({"conjunto": conj, "est": te.est, "mes": te.data.dt.month.astype("int8"),
                                       "obs": te.ETo.astype("float32"), "xgb": p.astype("float32"), "pm": pm[1]}))
            print(k, conj, f"{np.sqrt(np.mean((p - te.ETo) ** 2)):.3f}", flush=True)
    r = pd.concat(saida, ignore_index=True)
    r.to_parquet(RAIZ / "treino" / "previsoes.parquet", index=False)
    s = pd.concat(series)
    s["cod_estacao"], s["clima"] = e.cod_estacao.to_numpy()[s.est], e.clima.to_numpy()[s.est]
    s.to_parquet(RAIZ / "treino" / "series.parquet", index=False)
    s = pd.concat(shap)
    s.to_parquet(RAIZ / "treino" / "shap.parquet", index=False)
    s.assign(shap=s["shap"].abs()).groupby(["conjunto", "entrada"], sort=False)["shap"].mean().round(4).to_csv(RAIZ / "shap_medio.csv")

    def resumo(q):
        return pd.Series({"n": len(q), **metricas(q.obs, q.xgb), "RMSE_PM": np.sqrt(np.mean((q.pm - q.obs) ** 2))})

    t = r.groupby(["conjunto", "est"], sort=False).apply(resumo, include_groups=False).reset_index()
    t.insert(1, "cod_estacao", e.cod_estacao.to_numpy()[t.est])
    t.drop(columns="est").round(4).to_csv(RAIZ / "erros_estacao.csv", index=False)
    r["clima"], r["bioma"] = e.clima.to_numpy()[r.est], e.bioma.to_numpy()[r.est]
    linhas = []
    for grupo in ("clima", "bioma", "mes"):
        q = r.groupby(["conjunto", grupo], sort=False).apply(resumo, include_groups=False).reset_index()
        linhas.append(q.rename(columns={grupo: "valor"}).assign(grupo=grupo))
    pd.concat(linhas).round(4).to_csv(RAIZ / "erros_grupo.csv", index=False)
    pd.concat(imp).to_csv(RAIZ / "importancia.csv", index=False)


if __name__ == "__main__":
    main()
